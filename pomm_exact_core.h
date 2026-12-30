/*
 * pomm_exact_core.h -- exact Monte Carlo null for the modified sequence
 * completeness statistic P_b.
 *
 * Header-only core of the C library (libPOMM.c). The same (seed, stream,
 * replicate) triple always gives the same null replicate.
 *
 * Algorithm (one null replicate = nSeq sequences):
 *   - every sequence is simulated by walking the chain from the start state
 *     with a per-row alias table; its random numbers come from a counter-based
 *     generator keyed by (seed, stream, replicate, sequence index), so results
 *     do not depend on how replicates are split over threads or processes;
 *   - the exact probability of the emitted symbol sequence (the sum over all
 *     state paths, not the probability of the simulated path) is accumulated
 *     on the fly with a sparse forward recursion over the states that carry
 *     the emitted symbol;
 *   - distinct sequences are identified by a 64-bit hash of their symbols.
 * P_b is then computed from (probability, count) of the distinct sequences
 * with the same function that scores the observed data, so the observed
 * statistic and the null are on exactly the same footing.
 *
 * Model layout ("prepared" CSR, built by pommExactPrepare in libPOMM.c):
 *   rowPtr[N+1]           row i occupies entries [rowPtr[i], rowPtr[i+1])
 *   col[e], colSym[e]     target state and its symbol; each row is sorted by
 *                         (colSym, col) so the successors that emit a given
 *                         symbol form one contiguous segment
 *   val[e]                transition probability (as given, not renormalized)
 *   alias[e], thresh[e]   row-local alias table; a draw (lo32, hi32) selects
 *                         column k = (lo32 * rowLength) >> 32 and keeps it when
 *                         hi32 < thresh[k], otherwise takes alias[k]
 *   sym[N]                symbol of every state; state 0 is start, state 1 is
 *                         end (its symbol sym[1] marks termination)
 */
#ifndef POMM_EXACT_CORE_H
#define POMM_EXACT_CORE_H

#include <stdint.h>
#include <math.h>

#define POMM_HD static inline

/* Products and sums are written through these macros so that no compiler can
   contract them into fused multiply-adds; all machines then round identically. */
#define POMM_MUL(a, b) ((a) * (b))
#define POMM_ADD(a, b) ((a) + (b))

#define POMM_EXACT_OK 0
#define POMM_EXACT_OVERLONG 1   /* exceeded maxLen symbols; scored as prob 0 */
#define POMM_EXACT_DEAD 2       /* reached a state with no outgoing transition */
#define POMM_EXACT_OVERFLOW 3   /* forward support exceeded the caller's capacity */

#define POMM_EXACT_MAX_SEQ 262143   /* sequences per data set, single precision */

typedef struct {
    int N;
    const int *rowPtr;
    const int *col;
    const int *colSym;
    const double *val;
    const uint32_t *alias;
    const uint32_t *thresh;
    const int *sym;
} PommExactView;

POMM_HD uint64_t pommMix64(uint64_t z)
{
    z ^= z >> 30;
    z *= 0xbf58476d1ce4e5b9ULL;
    z ^= z >> 27;
    z *= 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/* Key of the random stream of one simulated sequence. */
POMM_HD uint64_t pommSequenceKey(uint64_t seed, uint64_t stream,
                                 uint64_t replicate, uint64_t sequence)
{
    uint64_t h = pommMix64(seed + 0x9E3779B97F4A7C15ULL);
    h = pommMix64(h ^ (stream + 0x632BE59BD9B4E019ULL));
    h = pommMix64(h ^ (replicate + 0x8CB92BA72F3D8DD7ULL));
    return pommMix64(h ^ (sequence + 0xD6E8FEB86659FD93ULL));
}

/* splitmix64 step */
POMM_HD uint64_t pommNext(uint64_t *state)
{
    *state += 0x9E3779B97F4A7C15ULL;
    return pommMix64(*state);
}

/* Successors of row i that emit symbol sigma: returns their count and sets
   *first to the first entry. */
POMM_HD int pommSegment(const PommExactView *m, int i, int sigma, int *first)
{
    int a = m->rowPtr[i], b = m->rowPtr[i + 1];
    int end = b;
    while (a < b) {
        int mid = a + ((b - a) >> 1);
        if (m->colSym[mid] < sigma) a = mid + 1; else b = mid;
    }
    *first = a;
    b = a;
    while (b < end && m->colSym[b] == sigma) b++;
    return b - a;
}

/* One forward step restricted to states that emit sigma.  The support is kept
   sorted by state index so that the accumulation order, and therefore the
   rounding, depends only on the symbol sequence.  Returns the new support size
   or -1 when it would exceed capacity. */
POMM_HD int pommForwardStep(const PommExactView *m, const int *ci,
                            const double *cw, int nc, int sigma, int *ni,
                            double *nw, int capacity)
{
    int nn = 0;
    for (int a = 0; a < nc; a++) {
        int first;
        int count = pommSegment(m, ci[a], sigma, &first);
        for (int e = first; e < first + count; e++) {
            int j = m->col[e];
            double v = POMM_MUL(cw[a], m->val[e]);
            int p = 0;
            while (p < nn && ni[p] < j) p++;
            if (p < nn && ni[p] == j) {
                nw[p] = POMM_ADD(nw[p], v);
            } else {
                if (nn >= capacity) return -1;
                for (int q = nn; q > p; q--) {
                    ni[q] = ni[q - 1];
                    nw[q] = nw[q - 1];
                }
                ni[p] = j;
                nw[p] = v;
                nn++;
            }
        }
    }
    return nn;
}

/* Probability of terminating from the current forward support. */
POMM_HD double pommForwardEnd(const PommExactView *m, const int *ci,
                              const double *cw, int nc)
{
    double s = 0.0;
    int endSym = m->sym[1];
    for (int a = 0; a < nc; a++) {
        int first;
        int count = pommSegment(m, ci[a], endSym, &first);
        for (int e = first; e < first + count; e++)
            s = POMM_ADD(s, POMM_MUL(cw[a], m->val[e]));
    }
    return s;
}

POMM_HD uint64_t pommHashSymbol(uint64_t h, int symbol)
{
    h = (h ^ (uint64_t) (uint32_t) symbol) * 0x9E3779B97F4A7C15ULL;
    return h ^ (h >> 32);
}

POMM_HD uint64_t pommHashFinish(uint64_t h, int length, int status)
{
    h ^= (uint64_t) (uint32_t) length;
    h *= 0x100000001b3ULL;
    h = pommMix64(h ^ ((uint64_t) (uint32_t) status << 40));
    return h ? h : 1ULL;   /* 0 marks an empty hash-table slot */
}

#define POMM_HASH_INIT 0xcbf29ce484222325ULL

/* Simulate one sequence and return the exact probability of its symbols.
   Work arrays ci/ni (int) and cw/nw (double) must hold `capacity` entries. */
POMM_HD double pommSimulateSequence(const PommExactView *m, uint64_t key,
                                    int maxLen, int capacity, int *ci,
                                    double *cw, int *ni, double *nw,
                                    uint64_t *hashOut, int *statusOut)
{
    uint64_t rng = key;
    uint64_t h = POMM_HASH_INIT;
    int state = 0, length = 0, nc = 1, status = POMM_EXACT_OK;
    double prob = 0.0;
    ci[0] = 0;
    cw[0] = 1.0;
    for (;;) {
        int a = m->rowPtr[state];
        int L = m->rowPtr[state + 1] - a;
        if (L <= 0) { status = POMM_EXACT_DEAD; prob = 0.0; break; }
        uint64_t u = pommNext(&rng);
        uint32_t lo = (uint32_t) u, hi = (uint32_t) (u >> 32);
        uint32_t k = (uint32_t) (((uint64_t) lo * (uint64_t) (uint32_t) L) >> 32);
        uint32_t pick = hi < m->thresh[a + k] ? k : m->alias[a + k];
        int next = m->col[a + (int) pick];
        if (next == 1) { prob = pommForwardEnd(m, ci, cw, nc); break; }
        if (length >= maxLen) { status = POMM_EXACT_OVERLONG; prob = 0.0; break; }
        int sigma = m->sym[next];
        h = pommHashSymbol(h, sigma);
        length++;
        int nn = pommForwardStep(m, ci, cw, nc, sigma, ni, nw, capacity);
        if (nn < 0) { status = POMM_EXACT_OVERFLOW; prob = 0.0; break; }
        if (nn == 0) { status = POMM_EXACT_DEAD; prob = 0.0; break; }
        int *ti = ci; ci = ni; ni = ti;
        double *tw = cw; cw = nw; nw = tw;
        nc = nn;
        state = next;
    }
    *hashOut = pommHashFinish(h, length, status == POMM_EXACT_OK ? 0 : status);
    *statusOut = status;
    return prob;
}

/* The same draws as pommSimulateSequence, recording the emitted symbols
   instead of running the forward recursion, so that the C sampler can cache
   the probability of each distinct sequence.  Returns the length; the hash
   and status equal those of pommSimulateSequence (which never reports DEAD
   for a state with outgoing transitions). */
POMM_HD int pommSimulateSymbols(const PommExactView *m, uint64_t key,
                                int maxLen, int *symbols, uint64_t *hashOut,
                                int *statusOut)
{
    uint64_t rng = key;
    uint64_t h = POMM_HASH_INIT;
    int state = 0, length = 0, status = POMM_EXACT_OK;
    for (;;) {
        int a = m->rowPtr[state];
        int L = m->rowPtr[state + 1] - a;
        if (L <= 0) { status = POMM_EXACT_DEAD; break; }
        uint64_t u = pommNext(&rng);
        uint32_t lo = (uint32_t) u, hi = (uint32_t) (u >> 32);
        uint32_t k = (uint32_t) (((uint64_t) lo * (uint64_t) (uint32_t) L) >> 32);
        uint32_t pick = hi < m->thresh[a + k] ? k : m->alias[a + k];
        int next = m->col[a + (int) pick];
        if (next == 1) break;
        if (length >= maxLen) { status = POMM_EXACT_OVERLONG; break; }
        int sigma = m->sym[next];
        h = pommHashSymbol(h, sigma);
        symbols[length++] = sigma;
        state = next;
    }
    *hashOut = pommHashFinish(h, length, status == POMM_EXACT_OK ? 0 : status);
    *statusOut = status;
    return length;
}

/* Exact probability of a given symbol sequence (no start/end markers). */
POMM_HD double pommSequenceProbability(const PommExactView *m, const int *seq,
                                       int length, int capacity, int *ci,
                                       double *cw, int *ni, double *nw,
                                       int *statusOut)
{
    int nc = 1;
    ci[0] = 0;
    cw[0] = 1.0;
    *statusOut = POMM_EXACT_OK;
    for (int t = 0; t < length; t++) {
        int nn = pommForwardStep(m, ci, cw, nc, seq[t], ni, nw, capacity);
        if (nn < 0) { *statusOut = POMM_EXACT_OVERFLOW; return 0.0; }
        if (nn == 0) return 0.0;
        int *ti = ci; ci = ni; ni = ti;
        double *tw = cw; cw = nw; nw = tw;
        nc = nn;
    }
    return pommForwardEnd(m, ci, cw, nc);
}

/* P_b from the distinct sequences of a sample: Pc is the summed model
   probability of the distinct sequences, d the total-variation distance
   between their renormalized model probabilities and their empirical
   frequencies.  Pc == 0 gives P_b = 0. */
POMM_HD double pommPbFromTotals(double Pc, double tv, double beta)
{
    if (!(Pc > 0.0)) return 0.0;
    return POMM_ADD(POMM_MUL(1.0 - beta, Pc), POMM_MUL(beta, 1.0 - tv));
}

/* ------------------------------------------------------------------------
 * Single precision (the default).  Results are identical on all
 * hardware: a sequence probability is m * 2^e with a 32-bit m, computed in a
 * fixed order by correctly rounded + and * (no fused operations) and exact
 * rescaling by powers of two; the sums over sequences use 64-bit integers, so
 * their order does not matter.
 * ------------------------------------------------------------------------ */
#define POMM_MULF(a, b) ((a) * (b))
#define POMM_ADDF(a, b) ((a) + (b))
#define POMM_TINYF 7.888609052210118e-31f    /* 2^-100: smaller terms are 0 */
#define POMM_LOWF 9.313225746154785e-10f     /* 2^-30: rescale below this */
#define POMM_UPF 1073741824.0f               /* 2^30 */

/* pommForwardStep with float weights; *exponent takes up the rescaling. */
POMM_HD int pommForwardStepF(const PommExactView *m, const float *val,
                             const int *ci, const float *cw, int nc, int sigma,
                             int *ni, float *nw, int capacity, int *exponent)
{
    int nn = 0;
    for (int a = 0; a < nc; a++) {
        int first;
        int count = pommSegment(m, ci[a], sigma, &first);
        for (int e = first; e < first + count; e++) {
            int j = m->col[e], p = nn;
            float v = POMM_MULF(cw[a], val[e]);
            if (!(v >= POMM_TINYF)) v = 0.0f;
            while (p > 0 && ni[p - 1] > j) p--;
            if (p > 0 && ni[p - 1] == j) {
                nw[p - 1] = POMM_ADDF(nw[p - 1], v);
            } else {
                if (nn >= capacity) return -1;
                for (int q = nn; q > p; q--) {
                    ni[q] = ni[q - 1];
                    nw[q] = nw[q - 1];
                }
                ni[p] = j;
                nw[p] = v;
                nn++;
            }
        }
    }
    float top = 0.0f;
    for (int p = 0; p < nn; p++) if (nw[p] > top) top = nw[p];
    while (top > 0.0f && top < POMM_LOWF) {
        for (int p = 0; p < nn; p++) nw[p] = POMM_MULF(nw[p], POMM_UPF);
        top = POMM_MULF(top, POMM_UPF);
        *exponent -= 30;
    }
    return nn;
}

POMM_HD float pommForwardEndF(const PommExactView *m, const float *val,
                              const int *ci, const float *cw, int nc)
{
    float s = 0.0f;
    int endSym = m->sym[1];
    for (int a = 0; a < nc; a++) {
        int first;
        int count = pommSegment(m, ci[a], endSym, &first);
        for (int e = first; e < first + count; e++) {
            float v = POMM_MULF(cw[a], val[e]);
            if (v >= POMM_TINYF) s = POMM_ADDF(s, v);
        }
    }
    return s;
}

/* m * 2^e as a 24-bit integer *mantissa times 2^(returned exponent). */
POMM_HD int pommSplitF(float m, int e, uint32_t *mantissa)
{
    union { float f; uint32_t u; } bits;
    bits.f = m;
    if (!(m > 0.0f)) { *mantissa = 0u; return -0x40000000; }
    *mantissa = (bits.u & 0x7fffffu) | 0x800000u;
    return (int) (bits.u >> 23) - 150 + e;
}

/* Bits per scaled probability, such that nSeq * (sum over nSeq) < 2^63. */
POMM_HD int pommScaleBits(int nSeq)
{
    int bits = 0;
    while (((unsigned) nSeq >> bits) != 0u) bits++;
    bits = 62 - 2 * bits;
    return bits > 40 ? 40 : bits;
}

/* The probability in units of 2^(top - (bits - 24)), rounded down. */
POMM_HD uint64_t pommScaled(uint32_t mantissa, int exponent, int top, int bits)
{
    int shift = bits - 24 - (top - exponent);
    if (mantissa == 0u || shift <= -24) return 0ULL;
    return shift >= 0 ? (uint64_t) mantissa << shift : (uint64_t) (mantissa >> -shift);
}

/* P_b from the integer sums: Q of the scaled probabilities, and D of
   max(0, count * Q - scaled * nSeq), which is the total-variation distance
   times nSeq * Q. */
static inline double pommPbFromSums(uint64_t Q, uint64_t D, int top, int bits,
                                    int nSeq, double beta)
{
    if (Q == 0ULL) return 0.0;
    double Pc = ldexp((double) Q, top - (bits - 24));
    double tv = ((double) D / (double) Q) / (double) nSeq;
    return (1.0 - beta) * Pc + beta * (1.0 - tv);
}

#endif
