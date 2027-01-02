/*
Implementing libPOMM.h
*/

#include "libPOMM.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <math.h>
#include <float.h> // For DBL_MAX
#include <stddef.h> // For size_t
#include <pthread.h> //multi thread
#include "pomm_exact_core.h"


void logZeros(int n, int m, double *M) { for (int i=0;i<n*m;i++) M[i] = -INFINITY; }

double logsumexp(const double* x, size_t n) {
    double max_val = -INFINITY;
    for (size_t i=0;i<n;i++) if (x[i] > max_val) max_val = x[i];
    if (isinf(max_val) && max_val < 0) return -INFINITY;   // all inputs were log(0)
    double sum = 0.0;
    for (size_t i=0;i<n;i++) sum += exp(x[i] - max_val);
    return max_val + log(sum);
}

int getIndex(int i, int j, int N) {
	return i*N + j;
}

//index of N x M matrix. 
int getIndex2(int i,int j,int N,int M)
{
	return i*M+j;
}


//normalize the transition matrix. The first row is the start state, the second row is the end state. 
void norm(int N, double *P) {
	int i, j;
	double sum;
	P[getIndex(0,1,N)] = 0.0;	//no transition to the end state from the start state. 
	for (i=0; i<N; i++) {
		if (i==1) {	//end state, no transitions
			for (j=0; j<N; j++) {
				P[getIndex(i,j,N)] = 0;
			}
		} else {
			P[getIndex(i,0,N)] = 0.0;	//no transition to the start state. 
			sum = 0.0;
			for (j=0; j<N; j++) {
				sum += P[getIndex(i,j,N)];
			}
			if (sum > 0.0) {
				for (j=0; j<N; j++) {
					P[getIndex(i,j,N)] /= sum;
				}
			}
		}
	}
}

int getMaxSeqLen(int nSeq,int *osIn)
{
	int i, sl, maxSL, lb;
	maxSL = 0;
	sl = 0;
	for (i=0; i<nSeq; i++) {
		lb = osIn[i];
		if (lb == 0) {
			sl = 1;		//start sequence. 
		} else if (lb == -1) {
			sl += 1;	//end sequence. 
			if (sl > maxSL) maxSL = sl;
		} else {
			sl += 1;
		}
	}
	return maxSL;
}

//set all matrix elements to zero. 
void zeros(int n, int m, double *M) 
{
	int i;
	for (i=0; i<n*m; i++) M[i] = 0.0;
}

//print transition matrix. 
void PrintTransitionMatrix(int N, double * P)
{
	int i,j;
	printf("\nTransition Probabilities N=%d\n",N);
	for (i=0; i<N; i++) {
		for (j=0; j<N; j++) {
			printf("%5.2f ",P[getIndex(i,j,N)]);
		}
		printf("\n");
	} 
}

//get unique sequences and the counts. 
void GetUniqueSequences(int nSeq, int *osIn, int *nSeqU, int *osU, int *nUnique, int *osK)
{
	int i,j,k,iU,nU,maxSL,sl,lb,nSU,flag,flag1;
	int *os;

	maxSL = getMaxSeqLen(nSeq,osIn);
	os = (int *) malloc(maxSL * sizeof(int));
	nU = 0;
	nSU = 0;
	for (k=0; k<nSeq; k++) osK[k] = 0;
	for (k=0; k<nSeq; k++) { 
		lb = osIn[k];
		if (lb == 0) {	// start sequence. 
			os[0] = 0;
			sl = 1;
		} else if (lb == -1) {// end sequence
			os[sl++] = -1;
			//check if this sequence has been observed. 
			iU = 0;
			j = 0;
			flag1 = 0;
			while (j<nSU) {
				if (osU[j] == 0) { //this is the start. now compare. 
					flag = 1;
					for (i=0; i<sl; i++) {
						if (osU[j+i] != os[i]) {
							flag = 0;
							break;
						}
					}
					if (flag == 1) {//found match. 
						osK[iU] += 1;
						flag1 = 1;
						break;
					}
					iU++;
				}
				j += i;
			}
			if (flag1 == 0) {//not found any match. Append. 
				nU += 1;
				for (i=0; i<sl; i++) {
					osU[nSU+i] = os[i];
				}
				nSU += sl;
			}	
		} else {
			os[sl++] = lb;
		}
	}
	free(os);
	(*nUnique) = nU;
	(*nSeqU) = nSU;
}

/* 2026-5-09, two-phase sparsity:
   Phase 1: EM with Dirichlet MAP (alpha < 1) prunes edges. Pruning is
            permanent. Phase 1 exits once the support has been stable for
            stableNeeded consecutive iterations and parameter change is
            below pTol.
   Phase 2: pure EM (no Dirichlet, no pruning) on the frozen support, run
            to a tight tolerance to remove the Dirichlet bias from surviving
            edge probabilities.
   Final:   one extra forward-only pass to compute llk under the final P
            (rather than under the second-to-last P).

   Parameters:
     alpha        : Dirichlet hyperparameter for phase 1. alpha < 1 induces
                    sparsity. Pass 1.0 to disable phase 1 pruning.
     burnIn       : phase 1 iterations before any pruning is allowed.
     stableNeeded : consecutive non-pruning iterations required to declare
                    phase 1 converged. Typical: 3.
     pTolPhase2   : tighter tolerance for phase 2. Typical: 1e-7 or 1e-8.
     nUnreachable : output, number of sequences with A0 == 0 under final P. */

static void run_em_iteration(int nSeq, int *osIn, int *osK, int N,
                             int *stateSyms, double *P, int *allowed,
                             int maxSL, double *logA, double *logB,
                             double *PO, double *x, int *os,
                             double *llkOut, double *mmaxOut,
                             int applySparsity, double alpha,
                             int *prunedThisIter, int *nUnreachableOut);

static double compute_llk(int nSeq, int *osIn, int *osK, int N,
                          int *stateSyms, double *P, int *allowed,
                          double *logA, double *x, int *os,
                          int *nUnreachableOut);

double BWPOMMC(int nSeq, int *osIn, int nU, int *osK, int N, int *stateSyms,
               double *P, double pTol, int maxIter, int randSeed,
               int *nUnreachable, int *nIterations)
{
    int i, istep;
    int prunedThisIter;          /* unused output of run_em_iteration */
    int nUnr = 0;
    double mmax;
    double *logA, *logB, *PO, *x;
    int *os;
    int *allowed;
    int maxSL;
    double llk = 0.0;

    if (randSeed != -1) {
        srand((unsigned int)randSeed);
    }

    /* ---- fixed topology / structural mask (not sparsity pruning) ---- */
    allowed = (int *) malloc(N * N * sizeof(int));
    if (allowed == NULL) {
        if (nUnreachable) *nUnreachable = -1;
        if (nIterations) *nIterations = 0;
        return -INFINITY;
    }
    for (i = 0; i < N * N; i++) {
        allowed[i] = (P[i] > 0.0) ? 1 : 0;
    }
    allowed[getIndex(0,1,N)] = 0;
    for (i = 0; i < N; i++) {
        allowed[getIndex(i,0,N)] = 0;
        allowed[getIndex(1,i,N)] = 0;
    }
    for (i = 0; i < N * N; i++) {
        if (!allowed[i]) P[i] = 0.0;
    }
    norm(N, P);
    for (i = 0; i < N * N; i++) {
        if (!allowed[i]) P[i] = 0.0;
    }

    maxSL = getMaxSeqLen(nSeq, osIn);
    logA = (double *) malloc(maxSL * N * sizeof(double));
    logB = (double *) malloc(maxSL * N * sizeof(double));
    PO   = (double *) malloc(N * N * sizeof(double));
    os   = (int *) malloc(maxSL * sizeof(int));
    if (maxSL > N) x = (double *) malloc(maxSL * sizeof(double));
    else           x = (double *) malloc(N * sizeof(double));

    /* ---- pure EM on the fixed support ---- */
    for (istep = 0; istep < maxIter; istep++) {
        run_em_iteration(nSeq, osIn, osK, N, stateSyms, P, allowed,
                         maxSL, logA, logB, PO, x, os,
                         &llk, &mmax,
                         /*applySparsity=*/0, /*alpha=*/1.0,
                         &prunedThisIter, &nUnr);
        if (mmax < pTol) break;
    }

    /* ---- final clean llk pass under the final P (forward only) ---- */
    llk = compute_llk(nSeq, osIn, osK, N, stateSyms, P, allowed,
                      logA, x, os, &nUnr);

    if (nUnreachable) *nUnreachable = nUnr;
    if (nIterations) {
        *nIterations = (istep < maxIter) ? (istep + 1) : maxIter;
    }

    free(logA);
    free(logB);
    free(PO);
    free(os);
    free(x);
    free(allowed);

    return llk;
}

/* ----------------------------------------------------------------
   Baum-Welch on a sparse, fixed set of connections.

   Same EM updates as BWPOMMC and the same convention for sequences the model
   cannot produce (skipped and counted in nUnreachable). The forward and
   backward passes are scaled at every step instead of kept in log space, and
   only visit the existing connections between states whose symbols match.
   The returned log-likelihood belongs to the returned P. On failure
   (out of memory) nUnreachable is set to -1.

   runSparseBW does the work on a list of connections: row by row, targets in
   order, probabilities p, which are updated in place.
   ---------------------------------------------------------------- */
static double runSparseBW(int nSeq, const int *osIn, int nU, const int *osK, int N,
                     const int *stateSyms, int nE, int *from, int *to, double *p, double pTol, int maxIter,
                     int *nUnreachable, int *nIterations)
{
    int i, j, k, e, t, s, istep, nUnr = 0, maxT = 0, converged = 0;
    int smin = 0, smax = 0, nY;
    int *first = NULL, *order = NULL;
    double llk = 0.0;
    int *start = NULL, *len = NULL;
    size_t *touched = NULL;
    double *cnt = NULL, *row = NULL, *A = NULL, *B = NULL, *scale = NULL;

    cnt   = (double *) malloc((nE + 1) * sizeof(double));
    row   = (double *) malloc(N * sizeof(double));
    start = (int *) malloc((nU + 1) * sizeof(int));
    len   = (int *) malloc((nU + 1) * sizeof(int));
    if (!cnt || !row || !start || !len) goto fail;

    for (i = 0; i < N; i++) row[i] = 0.0;
    for (e = 0; e < nE; e++) row[from[e]] += p[e];
    for (e = 0; e < nE; e++) p[e] /= row[from[e]];

    /* Group connections by symbol pair in their original order. */
    for (i = 0; i < N; i++) {
        if (stateSyms[i] < smin) smin = stateSyms[i];
        if (stateSyms[i] > smax) smax = stateSyms[i];
    }
    for (t = 0; t < nSeq; t++) {
        if (osIn[t] < smin) smin = osIn[t];
        if (osIn[t] > smax) smax = osIn[t];
    }
    nY = smax - smin + 1;
    first  = (int *) calloc((size_t) nY * nY + 1, sizeof(int));
    order  = (int *) malloc((nE + 1) * sizeof(int));
    if (!first || !order) goto fail;
#define PAIR(a, b) ((size_t) ((a) - smin) * nY + ((b) - smin))
    for (e = 0; e < nE; e++) first[PAIR(stateSyms[from[e]], stateSyms[to[e]]) + 1]++;
    for (i = 0; i < nY * nY; i++) first[i + 1] += first[i];
    for (e = 0; e < nE; e++) order[first[PAIR(stateSyms[from[e]], stateSyms[to[e]])]++] = e;
    for (i = nY * nY; i > 0; i--) first[i] = first[i - 1];
    first[0] = 0;
    /* each sequence runs from its 0 to its -1 */
    s = 0;
    for (t = 0; t < nSeq && s < nU; t++) {
        if (osIn[t] == 0) start[s] = t;
        if (osIn[t] == -1) {
            len[s] = t - start[s] + 1;
            if (len[s] > maxT) maxT = len[s];
            s++;
        }
    }
    nU = s;

    /* A short observed prefix usually reaches only a few of the states
       bearing its last symbol. Clear and scale just those active cells.
       Each cell is added at most once, even with converging paths. */
    size_t cells = (size_t) maxT * N + 1;
    A = (double *) calloc(cells, sizeof(double));
    B = (double *) calloc(cells, sizeof(double));
    touched = (size_t *) malloc(cells * sizeof(*touched));
    scale = (double *) malloc((maxT + 1) * sizeof(double));
    if (!A || !B || !scale || !touched) goto fail;
    size_t used = 0;

    for (istep = 0; ; istep++) {
        /* the last pass only computes the likelihood under the final P */
        int final = converged || istep >= maxIter;
        double mmax = 0.0;

        llk = 0.0;
        nUnr = 0;
        for (e = 0; e < nE; e++) cnt[e] = 0.0;

        for (s = 0; s < nU; s++) {
            const int *os = osIn + start[s];
            int T = len[s], ok = 1;
            double ll = 0.0;

            for (size_t u = 0; u < used; u++) {
                A[touched[u]] = 0.0;
                B[touched[u]] = 0.0;
            }
            used = 0;
            A[0] = 1.0;
            B[0] = 0.0;
            for (t = 1; t < T && ok; t++) {
                double *prev = A + (t - 1) * N, *cur = A + t * N, sum = 0.0;
                size_t begin = used;
                size_t y = PAIR(os[t - 1], os[t]);
                for (k = first[y]; k < first[y + 1]; k++) {
                    e = order[k];
                    if (prev[from[e]] > 0.0) {
                        double x = prev[from[e]] * p[e];
                        if (x > 0.0 && cur[to[e]] == 0.0)
                            touched[used++] = (size_t) t * N + to[e];
                        cur[to[e]] += x;
                        sum += x;
                    }
                }
                if (sum <= 0.0) { ok = 0; break; }
                for (size_t u = begin; u < used; u++) A[touched[u]] /= sum;
                scale[t] = sum;
                if (final) ll += log(sum);
            }
            if (!ok) { nUnr++; continue; }
            llk += ll * osK[s];
            if (final) continue;

            /* B is written only at forward-active cells and the terminal.
               State 0 is never read as a successor. */
            B[(T - 1) * N + 1] = 1.0;
            for (t = T - 2; t >= 0; t--) {
                double *cur = B + t * N, *next = B + (t + 1) * N, *a = A + t * N;
                size_t y = PAIR(os[t], os[t + 1]);
                for (k = first[y]; k < first[y + 1]; k++) {
                    e = order[k];
                    if (a[from[e]] > 0.0 && next[to[e]] > 0.0) {
                        double x = p[e] * next[to[e]] / scale[t + 1];
                        cur[from[e]] += x;
                        cnt[e] += osK[s] * a[from[e]] * x;
                    }
                }
            }
            B[(T - 1) * N + 1] = 0.0;
        }
        if (final) break;

        /* M step. A state without expected visits keeps its row. */
        for (i = 0; i < N; i++) row[i] = 0.0;
        for (e = 0; e < nE; e++) row[from[e]] += cnt[e];
        for (e = 0; e < nE; e++) {
            if (row[from[e]] > 0.0) {
                double x = cnt[e] / row[from[e]], d = fabs(x - p[e]);
                if (d > mmax) mmax = d;
                p[e] = x;
            }
        }
        if (mmax < pTol) converged = 1;
    }

    if (nUnreachable) *nUnreachable = nUnr;
    if (nIterations) *nIterations = istep;
    goto done;

fail:
    if (nUnreachable) *nUnreachable = -1;
    if (nIterations) *nIterations = 0;
    llk = -INFINITY;

done:
    free(cnt); free(row); free(start); free(len);
    free(A); free(B); free(scale); free(touched);
    free(first); free(order);
#undef PAIR
    return llk;
}

/* R4/H1: compile the structurally reachable edges once per merged model.
   State indices below are local to one sequence's trellis. The worker owns
   its buffers until thread exit, but no probability, count or plan is reused
   between candidates. If the plan is too large, use the streaming sparse fit. */
typedef struct { int edge, src, dst; } BWArc;
typedef struct { int begin, end, lo, hi; } BWStep;
typedef struct { int begin, end, cells, single; } BWWord;
typedef struct {
    int *ints;
    double *values;
    BWArc *arcs;
    BWStep *steps;
    BWWord *words;
    size_t intCap, valueCap, arcCap, stepCap, wordCap;
} BWWork;

static pthread_once_t bwOnce = PTHREAD_ONCE_INIT;
static pthread_key_t bwKey;
static int bwKeyError;

static void releaseBWWork(void *ptr)
{
    BWWork *w = ptr;
    free(w->ints); free(w->values); free(w->arcs);
    free(w->steps); free(w->words); free(w);
}

static void createBWKey(void) { bwKeyError = pthread_key_create(&bwKey, releaseBWWork); }

static BWWork *getBWWork(void)
{
    if (pthread_once(&bwOnce, createBWKey) || bwKeyError) return NULL;
    BWWork *w = pthread_getspecific(bwKey);
    if (!w) {
        w = calloc(1, sizeof(*w));
        if (!w || pthread_setspecific(bwKey, w)) { free(w); return NULL; }
    }
    return w;
}

#define BW_RESERVE(field, cap, need) do {                                      \
    size_t count_ = (need);                                                    \
    if (count_ > w->cap) {                                                     \
        size_t size_ = count_ + count_ / 4;                                    \
        void *ptr_ = realloc(w->field, size_ * sizeof(*w->field));               \
        if (!ptr_) return 0;                                                   \
        w->field = ptr_; w->cap = size_;                                       \
    }                                                                          \
} while (0)

/* Fail before modifying p so the caller can safely use the streaming fit. */
static int planBW(BWWork *w, int nt, const int *tokens, int nw, int n,
                  const int *sym, int ne, const int *src, const int *dst,
                  int *maxCells)
{
    if (nt <= 0 || nw <= 0 || n < 2 || ne <= 0 || nt > 1000000 ||
        n > 1000000 || ne > 1000000 || nw > nt || sym[0] != 0 || sym[1] != -1)
        return 0;
    for (int i=2; i<n; ++i) if (sym[i]<=0) return 0;
    BW_RESERVE(ints, intCap, 5*n + 1);
    BW_RESERVE(steps, stepCap, nt);
    BW_RESERVE(words, wordCap, nw);
    BW_RESERVE(arcs, arcCap, nt);
    int *row = w->ints, *prev = row+n+1, *next = prev+n, *cell = next+n, *old = cell+n;
    memset(row, 0, (n+1)*sizeof(*row));
    for (int e=0; e<ne; ++e) ++row[src[e]+1];
    for (int i=0; i<n; ++i) row[i+1] += row[i];
    for (int i=0; i<n; ++i) cell[i] = -1;
    int k=0, t=0, pos=0, peak=1;
    for (int s=0; s<nw; ++s) {
        if (pos>=nt || tokens[pos++]!=0) return 0;
        int begin=t, active=1, cells=1, single=1;
        prev[0]=0; old[0]=0;
        for (;;) {
            if (pos>=nt) return 0;
            int y=tokens[pos++], start=k, lo=cells, used=0;
            for (int a=0; a<active; ++a) {
                int i=prev[a];
                for (int e=row[i]; e<row[i+1]; ++e) {
                    int j=dst[e];
                    if (sym[j]!=y) continue;
                    if (k>=1000000) return 0;
                    if ((size_t)k==w->arcCap) {
                        BW_RESERVE(arcs, arcCap, k+1);
                    }
                    if (cell[j]<0) {
                        cell[j]=cells++;
                        next[used++]=j;
                    }
                    w->arcs[k++]=(BWArc){e, old[i], cell[j]};
                }
            }
            if (k-start!=1) single=0;
            w->steps[t++]=(BWStep){start,k,lo,cells};
            /* Preserve the original row-major edge order even when several
               prefix paths converge. Frontiers are usually one or two states. */
            for (int a=0; a<used; ++a) {
                int j=next[a], b=a;
                old[j]=cell[j]; cell[j]=-1;
                while (b && prev[b-1]>j) { prev[b]=prev[b-1]; --b; }
                prev[b]=j;
            }
            active=used;
            if (y==-1) break;
        }
        if (cells>peak) peak=cells;
        w->words[s]=(BWWord){begin,t,cells,single};
    }
    if (pos!=nt) return 0;
    *maxCells=peak;
    BW_RESERVE(values, valueCap, ne+n+2*peak+nt);
    return 1;
}
#undef BW_RESERVE

static double refitSparsePlanned(int nt, const int *tokens, int nw, const int *weights,
                 int n, const int *sym, int ne, int *src, int *dst, double *p,
                 double tol, int limit, int *missing, int *iterations, int *planned)
{
    BWWork *w = getBWWork();
    int peak;
    if (planned) *planned=0;
    if (!w || !planBW(w, nt, tokens, nw, n, sym, ne, src, dst, &peak))
        return runSparseBW(nt,tokens,nw,weights,n,sym,ne,src,dst,p,tol,limit,
                           missing,iterations);
    if (planned) *planned=1;
    const BWStep *steps=w->steps;
    const BWArc *arcs=w->arcs;
    double *cnt=w->values, *row=cnt+ne, *a=row+n, *b=a+peak, *scale=b+peak;
    memset(row,0,n*sizeof(*row));
    for (int e=0; e<ne; ++e) row[src[e]]+=p[e];
    for (int e=0; e<ne; ++e) p[e]/=row[src[e]];

    int converged=0;
    for (int iter=0; ; ++iter) {
        int final=converged || iter>=limit, skipped=0;
        double llk=0.;
        if (!final) memset(cnt,0,ne*sizeof(*cnt));
        for (int s=0; s<nw; ++s) {
            BWWord word=w->words[s];
            int ok=1;
            double ll=0.;
            if (word.single) {
                /* One possible edge at every step: scaled alpha and beta
                   are exactly one for a viable path. Still check zero edges
                   and accumulate in the same order as the general case. */
                int lo=steps[word.begin].begin, hi=steps[word.end-1].end;
                for (int k=lo; k<hi; ++k) {
                    double v=p[arcs[k].edge];
                    if (v<=0.) { ok=0; break; }
                    if (final) ll+=log(v);
                }
                if (!ok) { ++skipped; continue; }
                if (final) llk+=ll*weights[s];
                else for (int k=hi; k>lo; ) cnt[arcs[--k].edge]+=weights[s];
                continue;
            }

            memset(a,0,word.cells*sizeof(*a));
            a[0]=1.;
            for (int t=word.begin; t<word.end; ++t) {
                BWStep step=steps[t];
                double sum=0.;
                for (int k=step.begin; k<step.end; ++k) {
                    BWArc arc=arcs[k];
                    double x=a[arc.src]*p[arc.edge];
                    a[arc.dst]+=x;
                    sum+=x;
                }
                if (sum<=0.) { ok=0; break; }
                for (int j=step.lo; j<step.hi; ++j) a[j]/=sum;
                scale[t-word.begin]=sum;
                if (final) ll+=log(sum);
            }
            if (!ok) { ++skipped; continue; }
            if (final) { llk+=ll*weights[s]; continue; }
            memset(b,0,word.cells*sizeof(*b));
            b[word.cells-1]=1.;
            for (int t=word.end-1; t>=word.begin; --t) {
                BWStep step=steps[t];
                for (int k=step.begin; k<step.end; ++k) {
                    BWArc arc=arcs[k];
                    if (a[arc.src]>0. && b[arc.dst]>0.) {
                        double x=p[arc.edge]*b[arc.dst]/scale[t-word.begin];
                        b[arc.src]+=x;
                        cnt[arc.edge]+=weights[s]*a[arc.src]*x;
                    }
                }
            }
        }
        if (final) {
            if (missing) *missing=skipped;
            if (iterations) *iterations=iter;
            return llk;
        }
        memset(row,0,n*sizeof(*row));
        for (int e=0; e<ne; ++e) row[src[e]]+=cnt[e];
        double change=0.;
        for (int e=0; e<ne; ++e) {
            if (row[src[e]]>0.) {
                double x=cnt[e]/row[src[e]], delta=fabs(x-p[e]);
                if (delta>change) change=delta;
                p[e]=x;
            }
        }
        converged=change<tol;
    }
}

double BWPOMMCSparse(int nSeq, const int *osIn, int nU, const int *osK, int N,
                     const int *stateSyms, double *P, double pTol, int maxIter,
                     int *nUnreachable, int *nIterations)
{
    int i, j, e = 0, nE = 0;
    int *from, *to;
    double *p, llk = -INFINITY;

    /* structural constraints, as in BWPOMMC */
    P[0 * N + 1] = 0.0;
    for (i = 0; i < N; i++) {
        P[i * N + 0] = 0.0;
        P[1 * N + i] = 0.0;
    }
    for (i = 0; i < N * N; i++) {
        if (P[i] > 0.0) nE++;
        else P[i] = 0.0;
    }
    from = (int *) malloc((nE + 1) * sizeof(int));
    to   = (int *) malloc((nE + 1) * sizeof(int));
    p    = (double *) malloc((nE + 1) * sizeof(double));
    if (from && to && p) {
        for (i = 0; i < N; i++) {
            for (j = 0; j < N; j++) {
                if (P[i * N + j] > 0.0) {
                    from[e] = i;
                    to[e] = j;
                    p[e] = P[i * N + j];
                    e++;
                }
            }
        }
        llk = runSparseBW(nSeq, osIn, nU, osK, N, stateSyms, nE, from, to, p,
                          pTol, maxIter, nUnreachable, nIterations);
        for (e = 0; e < nE; e++) P[from[e] * N + to[e]] = p[e];
    } else {
        if (nUnreachable) *nUnreachable = -1;
        if (nIterations) *nIterations = 0;
    }
    free(from); free(to); free(p);
    return llk;
}

/* ----------------------------------------------------------------
   Merge state jj into ii for either refitter, without building an N x N matrix.

   The model is given by its connections in CSR form (rowPtr, colInd, val). ai
   and aj are the weights of the two states. from, to and p need room for
   rowPtr[N] + N + 1 connections. On return the first *nFitted are those of the
   model to fit; the rest, up to the returned number, belong to states that
   cannot be reached after the merge and are left out of the fit. reachable
   marks the states that were used. Returns -1 when out of memory, and -2 when
   the end state cannot be reached, so that no fit is possible.
   ---------------------------------------------------------------- */
int POMMPrepareMergedPair(int N, const int *rowPtr, const int *colInd,
                          const double *val, int ii, int jj, double ai, double aj,
                          int *from, int *to, double *p, unsigned char *reachable,
                          int *nFitted)
{
    int i, k, n, e = 0, top = 0, status = -1, first, pass;
    double *w = (double *) calloc(N, sizeof(double));
    int *stack = (int *) malloc(N * sizeof(int));
    int *start = (int *) malloc((N + 1) * sizeof(int));
    int *from2 = (int *) malloc((rowPtr[N] + N + 1) * sizeof(int));
    int *to2 = (int *) malloc((rowPtr[N] + N + 1) * sizeof(int));
    double *p2 = (double *) malloc((rowPtr[N] + N + 1) * sizeof(double));
    if (!w || !stack || !start || !from2 || !to2 || !p2) goto done;

    for (i = 0; i < N; i++) {
        start[i] = first = e;
        if (i == 1) continue;                   /* the end state */
        if (i == jj) {                          /* now an orphan */
            from2[e] = jj; to2[e] = 1; p2[e++] = 1.0;
            continue;
        }
        if (i == ii) {                          /* weighted mean of both rows */
            for (k = rowPtr[ii]; k < rowPtr[ii + 1]; k++)
                w[colInd[k] == jj ? ii : colInd[k]] += ai * val[k];
            for (k = rowPtr[jj]; k < rowPtr[jj + 1]; k++)
                w[colInd[k] == jj ? ii : colInd[k]] += aj * val[k];
            for (k = 0; k < N; k++) {
                if (w[k] > 0.0) { from2[e] = i; to2[e] = k; p2[e++] = w[k]; }
            }
        } else {                                /* column jj goes to column ii */
            double x = 0.0;
            int placed;
            for (k = rowPtr[i]; k < rowPtr[i + 1]; k++)
                if (colInd[k] == ii || colInd[k] == jj) x += val[k];
            placed = !(x > 0.0);
            for (k = rowPtr[i]; k < rowPtr[i + 1]; k++) {
                int c = colInd[k];
                if (!placed && c >= ii) {
                    from2[e] = i; to2[e] = ii; p2[e++] = x;
                    placed = 1;
                }
                if (c == ii || c == jj || !(val[k] > 0.0)) continue;
                from2[e] = i; to2[e] = c; p2[e++] = val[k];
            }
            if (!placed) { from2[e] = i; to2[e] = ii; p2[e++] = x; }
        }
        /* no connection into the start state, or from the start to the end */
        for (n = k = first; k < e; k++) {
            if (to2[k] == 0 || (i == 0 && to2[k] == 1)) continue;
            from2[n] = i; to2[n] = to2[k]; p2[n++] = p2[k];
        }
        e = n;
        for (pass = 0; pass < 2; pass++) {      /* as normP does */
            double sum = 0.0;
            for (k = first; k < e; k++) sum += p2[k];
            if (sum > 0.0) for (k = first; k < e; k++) p2[k] /= sum;
        }
    }
    start[N] = e;

    memset(reachable, 0, N);
    reachable[0] = 1;
    stack[top++] = 0;
    while (top > 0) {
        i = stack[--top];
        for (k = start[i]; k < start[i + 1]; k++) {
            if (p2[k] > 1e-10 && !reachable[to2[k]]) {
                reachable[to2[k]] = 1;
                stack[top++] = to2[k];
            }
        }
    }
    if (!reachable[1]) { status = -2; goto done; }

    n = 0;
    for (pass = 0; pass < 2; pass++) {
        for (k = 0; k < e; k++) {
            int used = reachable[from2[k]] && reachable[to2[k]];
            if (used == (pass == 0)) {
                from[n] = from2[k]; to[n] = to2[k]; p[n++] = p2[k];
            }
        }
        if (pass == 0) *nFitted = n;
    }
    status = n;

done:
    free(w); free(stack); free(start); free(from2); free(to2); free(p2);
    return status;
}

int BWPOMMCMergedPair(int nSeq, const int *osIn, int nU, const int *osK, int N,
                      const int *stateSyms, const int *rowPtr, const int *colInd,
                      const double *val, int ii, int jj, double ai, double aj,
                      double pTol, int maxIter, int *from, int *to, double *p,
                      unsigned char *reachable, int *nFitted, double *ml,
                      int *nUnreachable, int *nIterations)
{
    int n = POMMPrepareMergedPair(N, rowPtr, colInd, val, ii, jj, ai, aj,
                                  from, to, p, reachable, nFitted);
    if (n < 0) return n;
    if (ii < 0)
        *ml = runSparseBW(nSeq, osIn, nU, osK, N, stateSyms, *nFitted, from, to, p,
                          pTol, maxIter, nUnreachable, nIterations);
    else
        *ml = refitSparsePlanned(nSeq, osIn, nU, osK, N, stateSyms, *nFitted, from, to, p,
                                 pTol, maxIter, nUnreachable, nIterations, NULL);
    return *nUnreachable < 0 ? -1 : n;
}

/* The Python group collapse has already merged every requested row/column.
   Prepare the same reachable graph as the streaming (-1,-1) reference. */
int BWPOMMCPlannedGroup(int nSeq, const int *osIn, int nU, const int *osK, int N,
                        const int *stateSyms, const int *rowPtr, const int *colInd,
                        const double *val, double pTol, int maxIter,
                        int *from, int *to, double *p, unsigned char *reachable,
                        int *nFitted, double *ml, int *nUnreachable, int *nIterations,
                        int *planned)
{
    *planned = 0;
    int n = POMMPrepareMergedPair(N, rowPtr, colInd, val, -1, -1, 0., 0.,
                                  from, to, p, reachable, nFitted);
    if (n < 0) return n;
    *ml = refitSparsePlanned(nSeq, osIn, nU, osK, N, stateSyms, *nFitted, from, to, p,
                             pTol, maxIter, nUnreachable, nIterations, planned);
    return *nUnreachable < 0 ? -1 : n;
}

static void normalize_PO_preserve_empty_rows(
    int N,
    double *PO,
    double *Pold,
    int *allowed
) {
    for (int i = 0; i < N; i++) {

        /* End state: no outgoing transitions */
        if (i == 1) {
            for (int j = 0; j < N; j++) {
                PO[getIndex(i, j, N)] = 0.0;
            }
            continue;
        }

        /* Structural constraints */
        PO[getIndex(i, 0, N)] = 0.0;   /* no transition to start */
        if (i == 0) {
            PO[getIndex(0, 1, N)] = 0.0;  /* no start -> end */
        }

        double sum = 0.0;

        for (int j = 0; j < N; j++) {
            int iid = getIndex(i, j, N);

            if (!allowed[iid]) {
                PO[iid] = 0.0;
            }

            sum += PO[iid];
        }

        if (sum > 0.0) {
            for (int j = 0; j < N; j++) {
                int iid = getIndex(i, j, N);
                PO[iid] /= sum;
            }
        } else {
            /*
               No expected outgoing counts from this state.
               Preserve the previous row on the allowed support.
            */
            double oldsum = 0.0;

            for (int j = 0; j < N; j++) {
                int iid = getIndex(i, j, N);

                if (allowed[iid]) {
                    PO[iid] = Pold[iid];
                    oldsum += PO[iid];
                } else {
                    PO[iid] = 0.0;
                }
            }

            if (oldsum > 0.0) {
                for (int j = 0; j < N; j++) {
                    int iid = getIndex(i, j, N);
                    PO[iid] /= oldsum;
                }
            }
        }
    }
}

/* ----------------------------------------------------------------
   One full EM iteration (E-step + optional sparsity + M-step).
   ---------------------------------------------------------------- */
static void run_em_iteration(int nSeq, int *osIn, int *osK, int N,
                             int *stateSyms, double *P, int *allowed,
                             int maxSL, double *logA, double *logB,
                             double *PO, double *x, int *os,
                             double *llkOut, double *mmaxOut,
                             int applySparsity, double alpha,
                             int *prunedThisIter, int *nUnreachableOut)
{
    int i, j, iid, lb, kk, ik, T, t, iU;
    int prunedFlag = 0;
    int nUnr = 0;
    double A0, mmax;
    double llk = 0.0;

    zeros(N, N, PO);
    kk = 0;
    T = 0;
    iU = 0;

    while (kk < nSeq) {
        for (ik = kk; ik < nSeq; ik++) {
            lb = osIn[ik];
            if (lb == 0) {
                os[0] = 0;
                T = 1;
            } else if (lb == -1) {
                os[T++] = -1;
                break;
            } else {
                os[T++] = lb;
            }
        }
        if (lb != -1) break;
        kk += T;

        /* Forward */
        logZeros(N, T, logA);
        logA[0] = 0.0;

        for (t = 1; t < T; t++) {
            for (i = 0; i < N; i++) {
                if (stateSyms[i] == os[t]) {
                    for (j = 0; j < N; j++) {
                        iid = getIndex(j, i, N);
                        if (allowed[iid] && P[iid] > 0.0) {
                            x[j] = logA[getIndex2(j, t - 1, N, T)] + log(P[iid]);
                        } else {
                            x[j] = -INFINITY;
                        }
                    }
                    logA[getIndex2(i, t, N, T)] = logsumexp(x, N);
                }
            }
        }

        /* Backward */
        logZeros(N, T, logB);
        logB[getIndex2(1, T - 1, N, T)] = 0.0;

        for (t = T - 2; t > -1; t--) {
            for (i = 0; i < N; i++) {
                if (stateSyms[i] == os[t]) {
                    for (j = 0; j < N; j++) {
                        iid = getIndex(i, j, N);
                        if (allowed[iid] && P[iid] > 0.0) {
                            x[j] = log(P[iid]) + logB[getIndex2(j, t + 1, N, T)];
                        } else {
                            x[j] = -INFINITY;
                        }
                    }
                    logB[getIndex2(i, t, N, T)] = logsumexp(x, N);
                }
            }
        }

        A0 = exp(logA[getIndex2(1, T - 1, N, T)]);
        if (A0 == 0.0) {
            nUnr++;
            iU++;
            continue;
        }
        
        double logA_end = logA[getIndex2(1, T - 1, N, T)];

        if (isinf(logA_end) && logA_end < 0) {
            nUnr++;
            iU++;
            continue;
        }        

        for (i = 0; i < N; i++) {
            for (j = 0; j < N; j++) {
                iid = getIndex(i, j, N);
                if (!allowed[iid] || P[iid] <= 0.0) continue;

                for (t = 0; t < T - 1; t++) {
                    if (stateSyms[i] == os[t] && stateSyms[j] == os[t + 1]) {
                        x[t] = logA[getIndex2(i, t, N, T)]
                             + log(P[iid])
                             + logB[getIndex2(j, t + 1, N, T)];
                    } else {
                        x[t] = -INFINITY;
                    }
                }                
                
                PO[iid] += osK[iU] * exp(logsumexp(x, T - 1) - logA_end);   // log-space ratio
            }
        }

        llk += logA[getIndex2(1, T - 1, N, T)] * osK[iU];
        iU++;
    }

    for (i = 0; i < N * N; i++) {
        if (!allowed[i]) PO[i] = 0.0;
    }

    if (applySparsity) {
        for (i = 0; i < N * N; i++) {
            if (!allowed[i]) continue;
            PO[i] = PO[i] + alpha - 1.0;
            if (PO[i] <= 0.0) {
                PO[i] = 0.0;
                allowed[i] = 0;
                prunedFlag = 1;
            }
        }
    }
    
    normalize_PO_preserve_empty_rows(N, PO, P, allowed);

    mmax = 0.0;
    for (i = 0; i < N * N; i++) {
        double d = fabs(PO[i] - P[i]);
        if (d > mmax) mmax = d;
    }
    for (i = 0; i < N * N; i++) {
        P[i] = PO[i];
    }

    *llkOut = llk;
    *mmaxOut = mmax;
    *prunedThisIter = prunedFlag;
    *nUnreachableOut = nUnr;
}

/* ----------------------------------------------------------------
   Forward-only pass: compute data log-likelihood under given P.
   No M-step, no parameter updates. Used for the final clean llk
   so it corresponds exactly to the returned P.
   ---------------------------------------------------------------- */
static double compute_llk(int nSeq, int *osIn, int *osK, int N,
                          int *stateSyms, double *P, int *allowed,
                          double *logA, double *x, int *os,
                          int *nUnreachableOut)
{
    int i, j, iid, lb, kk, ik, T, t, iU;
    int nUnr = 0;
    double llk = 0.0;
    double logA_end;

    kk = 0;
    T = 0;
    iU = 0;

    while (kk < nSeq) {
        for (ik = kk; ik < nSeq; ik++) {
            lb = osIn[ik];
            if (lb == 0) {
                os[0] = 0;
                T = 1;
            } else if (lb == -1) {
                os[T++] = -1;
                break;
            } else {
                os[T++] = lb;
            }
        }
        if (lb != -1) break;
        kk += T;

        logZeros(N, T, logA);
        logA[0] = 0.0;

        for (t = 1; t < T; t++) {
            for (i = 0; i < N; i++) {
                if (stateSyms[i] == os[t]) {
                    for (j = 0; j < N; j++) {
                        iid = getIndex(j, i, N);
                        if (allowed[iid] && P[iid] > 0.0) {
                            x[j] = logA[getIndex2(j, t - 1, N, T)] + log(P[iid]);
                        } else {
                            x[j] = -INFINITY;
                        }
                    }
                    logA[getIndex2(i, t, N, T)] = logsumexp(x, N);
                }
            }
        }

        logA_end = logA[getIndex2(1, T - 1, N, T)];
        if (isinf(logA_end) && logA_end < 0) {
            nUnr++;
        } else {
            llk += logA_end * osK[iU];
        }        
        
        iU++;
    }

    *nUnreachableOut = nUnr;
    return llk;
}


void* computePOLogLikehood(void *arg)
{
	
	BWData *data = (BWData *)arg;
	
	int N = data->N;
	int T = data->T;
	int	*osK;
	double *logA; 
	double *logB;
	double *x;
	osK = data->osK; 
	logA = data->logA;
	logB = data->logB;
	x = data->x;
	
	double *P;
	int *stateSyms, *os, *osIn;
	stateSyms = data->stateSyms;
	os = data->os;
	osIn = data->osIn;
	P = data->P;	
	
	//initialize. 	
	int t, i, j, ik, lb;
	for (i=0; i<N*N; i++) (data->PO)[i] = 0.0;
	data->llk = 0.0;

	int kk = data->kkStart;
	int iU = data->iUStart;
	
	while (kk < data->kkEnd) {
		for (ik=kk; ik<data->kkEnd; ik++) { // unpack the unique seqeunces in osIn
			lb = osIn[ik];
			if (lb == 0) {	// start sequence. 
				os[0] = 0;
				T = 1;
			} else if (lb == -1) {// end sequence
				os[T++] = -1;
				kk += T;	
				break;			
			} else {
				os[T++] = lb;
			}
		}
		if (lb != -1) break;	// sequence did not end with -1.
		 
		//compute alphas
		logZeros(N,T,logA);
		logA[0] = 0.0;
		double minP = 1e-10;
		for (t=1; t<T; t++) {
			for (i=0; i<N; i++) { //log sum 
				if (stateSyms[i] == os[t]) {//allowed transition, destination.  
					for (j=0; j < N; j++) {
						x[j] = logA[getIndex2(j,t-1,N,T)] + log(P[getIndex(j,i,N)] + minP);
					}
					logA[getIndex2(i,t,N,T)] = logsumexp(x, N);	
				}
			}
		}
		
		// compute betas
		logZeros(N,T,logB);
		logB[getIndex2(1,T-1,N,T)] = 0.0; 
		for (t=T-2; t>-1; t--) {
			for (i=0; i<N; i++) {
				if (stateSyms[i] == os[t]) {//allowed from transition, source.  
					for (j=0; j < N; j++) {
						x[j] = log(P[getIndex(i,j,N)] + minP) + logB[getIndex2(j,t+1,N,T)];
					}
					logB[getIndex2(i,t,N,T)] = logsumexp(x, N);	
				}
			}
		}
				
		// update transition probabilities. 
		double A0 = exp(logA[getIndex2(1,T-1,N,T)]); 
		if ( A0 == 0) {//no update due to the denominator being zero. 
		} else {
			for (i=0; i<N; i++) {
				for (j=0; j<N; j++) {					
					for (t=0; t<T-1; t++) {
						x[t] = logA[getIndex2(i,t,N,T)] + logB[getIndex2(j,t+1,N,T)] +  log(P[getIndex(i,j,N)] + minP);
					}
					(data->PO)[getIndex(i,j,N)] += data->osK[iU] * exp(logsumexp(x,T-1))/A0;
				}
			}
		}	
		//log-likelihood
		data->llk += logA[getIndex2(1,T-1,N,T)] * data->osK[iU] ;	

		++iU;
	}
	
	return NULL;
}

//single linked list of nodes
LinkedList* GetLastInList(LinkedList *list)
{
	LinkedList *p;
	p = list;
	while (p->next != NULL) {
		p = p->next;
	}
	return p;
}

void AppendNodeToList(LinkedList **list, Node *node)
{
	LinkedList *new,*last;
	new = (LinkedList *) malloc(sizeof(LinkedList));
	new->node = node;
	new->next = NULL;
	if (*list == NULL) {
		*list = new;
	} else {
		last = GetLastInList(*list);
		last->next = new;
	}
}

void AddNodeToHead(LinkedList **list, Node *node)
{
	LinkedList *new,*last;
	new = (LinkedList *) malloc(sizeof(LinkedList));
	new->node = node;
	new->next = NULL;
	if (*list == NULL) {
		*list = new;
	} else {
		new->next = *list;
		*list = new;
	}
}

void DeleteList(LinkedList **list)
{
	LinkedList *p, *next;
	p = *list;
	while (p != NULL) {
		next = p->next;
		free(p);
		p = next;
	}
	*list = NULL;
}

void AddNodeToHeadD(DLinkedList **list, Node *node)
{
	DLinkedList *new;
	new = (DLinkedList *) malloc(sizeof(DLinkedList));
	new->node = node;
	new->next = NULL;
	new->pre = NULL;
	if (*list == NULL) {
		*list = new;
	} else {
		new->next = *list;
		(*list)->pre = new;
		*list = new;
	}
}

void DeleteListD(DLinkedList **list)
{
	DLinkedList *p, *next;
	p = *list;
	while (p != NULL) {
		next = p->next;
		free(p);
		p = next;
	}
	*list = NULL;
}

void FreeSequenceList(LinkedList *ss) {
    LinkedList *p = ss;
    while (p != NULL) {
        LinkedList *next = p->next;
        if (p->node != NULL) free(p->node);
        free(p);
        p = next;
    }
}		

void FindUniqueStateSequencesC_CSR(
    CSRMatrix *A,
    LinkedList **ends,
    LinkedList **allNodes,
    double PSsmall
)
{
    double Pcut = 0.0;       // safer than 0.001 for sparse model
    int maxSteps = 1000;
    double Pterminal = 0.001;

    int ii, j, istep;
    double p0, p2, Pa;

    DLinkedList *pp, *pp0;
    Node *nNode, *nodeOld;
    int flag, flagNoNext;
    DLinkedList *activeEnds;
    LinkedList *pp3;

    int N = A->N;

    activeEnds = (DLinkedList *) malloc(sizeof(DLinkedList));
    if (activeEnds == NULL) return;

    activeEnds->pre = NULL;
    activeEnds->next = NULL;

    nNode = (Node *) malloc(sizeof(Node));
    if (nNode == NULL) {
        free(activeEnds);
        return;
    }

    nNode->parent = NULL;
    nNode->ii = 0;
    nNode->P = 1.0;
    activeEnds->node = nNode;

    /* allNodes begins with a sentinel and is only used to free the nodes, so
       its order does not matter. Insert right after the sentinel: appending
       would walk the whole list for every node. */
    AddNodeToHead(&(*allNodes)->next, nNode);

    for (istep = 0; istep < maxSteps; istep++) {
        pp = activeEnds;
        if (pp == NULL) break;

        while (pp != NULL) {
            ii = pp->node->ii;
            flag = 0;
            flagNoNext = 0;
            nodeOld = pp->node;
            p0 = pp->node->P;

            for (int kk = A->rowPtr[ii]; kk < A->rowPtr[ii + 1]; kk++) {
                j = A->colInd[kk];
                double pij = A->val[kk];

                if (pij > Pcut) {
                    p2 = p0 * pij;

                    nNode = (Node *) malloc(sizeof(Node));
                    if (nNode == NULL) {
                        DeleteListD(&activeEnds);
                        return;
                    }

                    nNode->parent = nodeOld;
                    nNode->P = p2;
                    nNode->ii = j;

                    if (j == 1 || p2 < PSsmall) {
                        nNode->ii = 1;
                    }

                    AddNodeToHead(&(*allNodes)->next, nNode);

                    if (flag == 0) {
                        if (nNode->ii == 1) {
                            AddNodeToHead(ends, nNode);

                            if (pp->pre == NULL) {
                                pp0 = pp->next;

                                DLinkedList *old = pp;

                                pp = pp0;
                                if (pp != NULL) {
                                    pp->pre = NULL;
                                }

                                activeEnds = pp;
                                free(old);

                                flagNoNext = 1;
                            } else {
                                pp0 = pp->pre;
                                pp0->next = pp->next;

                                if (pp->next != NULL) {
                                    pp->next->pre = pp0;
                                }

                                DLinkedList *old = pp;
                                pp = pp0;
                                free(old);
                            }
                        } else {
                            pp->node = nNode;
                        }

                        flag = 1;
                    } else {
                        if (nNode->ii == 1) {
                            AddNodeToHead(ends, nNode);
                        } else {
                            AddNodeToHeadD(&activeEnds, nNode);
                        }
                    }
                }
            }

            if (flagNoNext == 0) {
                pp = pp->next;
            }
        }

        Pa = 0.0;
        pp3 = *ends;
        while (pp3 != NULL) {
            Pa += pp3->node->P;
            pp3 = pp3->next;
        }

        if (Pa > 1.0 - Pterminal) {
            break;
        }
    }

    DeleteListD(&activeEnds);
}

void FreeLinkedSequence(LinkedList *ss)
{
    LinkedList *p = ss;

    while (p != NULL) {
        LinkedList *next = p->next;

        if (p->node != NULL) {
            free(p->node);
        }

        free(p);
        p = next;
    }
}

void FindUniqueSequencesC_CSR(
    int N,
    int *S,
    CSRMatrix *A,
    int *Ns,
    double **Ps,
    LinkedList ***Seqs,
    double PSsmall
)
{
    LinkedList *ends, *pp, *pp2, *pp3, *pp0, *allNodes, *ss;
    int ii, kk, ns, flag;
    Node *node, *node2;
    double PP;

    ends = NULL;

    allNodes = (LinkedList *) malloc(sizeof(LinkedList));
    if (allNodes == NULL) {
        *Ns = 0;
        *Ps = NULL;
        *Seqs = NULL;
        return;
    }

    allNodes->node = NULL;
    allNodes->next = NULL;

    FindUniqueStateSequencesC_CSR(A, &ends, &allNodes, PSsmall);

    if (ends == NULL) {
        *Ns = 0;
        *Ps = NULL;
        *Seqs = NULL;

        /* allNodes owns both its list entries and their Node objects.
           DeleteList frees only the entries, so use the owning cleanup here. */
        FreeSequenceList(allNodes);
        return;
    }

    ns = 0;
    pp = ends;
    while (pp != NULL) {
        ns += 1;
        pp = pp->next;
    }

    *Seqs = (LinkedList **) malloc(ns * sizeof(LinkedList *));
    *Ps = (double *) malloc(ns * sizeof(double));

    if (*Seqs == NULL || *Ps == NULL) {
        if (*Seqs != NULL) free(*Seqs);
        if (*Ps != NULL) free(*Ps);

        *Seqs = NULL;
        *Ps = NULL;
        *Ns = 0;

        pp = allNodes->next;
        while (pp != NULL) {
            LinkedList *next = pp->next;
            if (pp->node != NULL) free(pp->node);
            free(pp);
            pp = next;
        }

        DeleteList(&ends);
        free(allNodes);

        return;
    }

    for (ii = 0; ii < ns; ii++) {
        (*Seqs)[ii] = NULL;
        (*Ps)[ii] = 0.0;
    }

    *Ns = 0;

    /* Hash table of the unique sequences found so far (index + 1, 0 = empty),
       so a sequence is only compared with those of the same hash value. */
    size_t nHash = 16;
    while (nHash < 2 * (size_t) ns) nHash *= 2;
    int *table = (int *) calloc(nHash, sizeof(int));
    unsigned long long *hashes =
        (unsigned long long *) malloc(ns * sizeof(unsigned long long));
    if (table == NULL || hashes == NULL) {
        free(table);
        free(hashes);
        free(*Seqs);
        free(*Ps);
        *Seqs = NULL;
        *Ps = NULL;
        FreeSequenceList(allNodes);
        DeleteList(&ends);
        return;
    }

    pp0 = ends;
    while (pp0 != NULL) {
        node = pp0->node;
        PP = node->P;

        if (node->ii == 1) {
            node = node->parent;
        }

        if (node == NULL) {
            pp0 = pp0->next;
            continue;
        }

        ss = (LinkedList *) malloc(sizeof(LinkedList));
        if (ss == NULL) {
            pp0 = pp0->next;
            continue;
        }

        ss->next = NULL;
        ss->node = NULL;

        kk = 0;

        while (node != NULL) {
            node2 = (Node *) malloc(sizeof(Node));
            if (node2 == NULL) {
                FreeLinkedSequence(ss);
                ss = NULL;
                break;
            }

            node2->ii = S[node->ii];
            node2->P = PP;
            node2->parent = NULL;

            if (kk == 0) {
                ss->node = node2;
                ss->node->P = PP;
                ss->next = NULL;
                kk = 1;
            } else {
                AddNodeToHead(&ss, node2);
            }

            node = node->parent;

            if (node == NULL) break;
            if (node->ii == 0) break;
        }

        if (ss == NULL) {
            pp0 = pp0->next;
            continue;
        }

        /*
           Check whether this emitted symbolic sequence already exists.
           flag == 0 means found matching old sequence.
           flag == 1 means new sequence.
        */
        flag = 1;

        unsigned long long hash = 1469598103934665603ULL;   /* FNV-1a */
        for (pp3 = ss; pp3 != NULL; pp3 = pp3->next) {
            hash ^= (unsigned long long) (unsigned int) pp3->node->ii;
            hash *= 1099511628211ULL;
        }
        hash ^= hash >> 32;

        size_t slot = (size_t) hash & (nHash - 1);
        for (; table[slot] != 0; slot = (slot + 1) & (nHash - 1)) {
            ii = table[slot] - 1;
            if (hashes[ii] != hash) continue;

            pp2 = (*Seqs)[ii];
            pp3 = ss;

            flag = 0;

            while (1) {
                if (pp2->node->ii != pp3->node->ii) {
                    flag = 1;
                    break;
                }

                pp2 = pp2->next;
                pp3 = pp3->next;

                if ((pp2 != NULL && pp3 == NULL) ||
                    (pp2 == NULL && pp3 != NULL)) {
                    flag = 1;
                    break;
                }

                if (pp2 == NULL && pp3 == NULL) {
                    break;
                }
            }

            if (flag == 0) {
                break;
            }
        }

        if (flag == 0) {
            /*
               Old emitted sequence. Add probability and free temporary ss.
            */
            (*Ps)[ii] += ss->node->P;
            FreeLinkedSequence(ss);
        } else {
            /*
               New emitted sequence.
            */
            table[slot] = *Ns + 1;
            hashes[*Ns] = hash;
            (*Seqs)[*Ns] = ss;
            (*Ps)[*Ns] = ss->node->P;
            *Ns += 1;
        }

        pp0 = pp0->next;
    }

    free(table);
    free(hashes);

    /*
       Free state-path nodes stored in allNodes.
       allNodes is a sentinel. Its first real node is allNodes->next.
    */
    pp = allNodes->next;
    while (pp != NULL) {
        LinkedList *next = pp->next;

        if (pp->node != NULL) {
            free(pp->node);
        }

        free(pp);
        pp = next;
    }

    DeleteList(&ends);
    free(allNodes);
}

double *getUniqueSeqProbsPOMM_CSR(int N, int *S, CSRMatrix *A)
{
    const double PSsmall = 1e-5;

    int Ns = 0;
    double *Ps = NULL;
    LinkedList **Seqs = NULL;

    FindUniqueSequencesC_CSR(N, S, A, &Ns, &Ps, &Seqs, PSsmall);

    if (Ns <= 0 || Ps == NULL) {
        if (Ps != NULL) {
            free(Ps);
        }

        if (Seqs != NULL) {
            free(Seqs);
        }

        double *seqP = (double *) malloc(sizeof(double));
        if (seqP != NULL) {
            seqP[0] = 0.0;
        }

        return seqP;
    }

    double *seqP = (double *) malloc((Ns + 1) * sizeof(double));

    if (seqP == NULL) {
        if (Ps != NULL) {
            free(Ps);
        }

        if (Seqs != NULL) {
            for (int i = 0; i < Ns; i++) {
                if (Seqs[i] != NULL) {
                    FreeLinkedSequence(Seqs[i]);
                }
            }
            free(Seqs);
        }

        return NULL;
    }

    seqP[0] = (double) Ns;

    double ssum = 0.0;

    for (int i = 0; i < Ns; i++) {
        seqP[i + 1] = Ps[i];
        ssum += Ps[i];
    }

    if (ssum > 0.0) {
        for (int i = 0; i < Ns; i++) {
            seqP[i + 1] /= ssum;
        }
    }

    free(Ps);

    if (Seqs != NULL) {
        for (int i = 0; i < Ns; i++) {
            if (Seqs[i] != NULL) {
                FreeLinkedSequence(Seqs[i]);
            }
        }
        free(Seqs);
    }

    return seqP;
}

typedef struct {
    int alias;
    double prob;
} AliasTableEntry;

void initializeAliasTable(double *probs, int N, AliasTableEntry *aliasTable);
static int sampleAliasMethod(AliasTableEntry *aliasTable, int N);

void getModifiedSequenceCompletenessSamplingModelCSR_C(
    int nSeqs,
    int N,
    int *S,
    int nnz,
    int *rowPtr,
    int *colInd,
    double *val,
    int nSample,
    double *PBs,
    double beta,
    int randSeed
)
{
    if (randSeed != -1) {
        srand((unsigned int) randSeed);
    } else {
        srand((unsigned int) time(NULL));
    }

    if (nSeqs <= 0 || nSample <= 0) {
        return;
    }

    CSRMatrix A;
    A.N = N;
    A.nnz = nnz;
    A.rowPtr = rowPtr;
    A.colInd = colInd;
    A.val = val;

    double *seqP = getUniqueSeqProbsPOMM_CSR(N, S, &A);

    if (!seqP) return;

    int nU = (int) seqP[0];

    if (nU <= 0) {
        free(seqP);
        return;
    }

    double *pU = (double *) malloc(nU * sizeof(double));
    int *counts = (int *) malloc(nU * sizeof(int));
    AliasTableEntry *aliasTable =
        (AliasTableEntry *) malloc(nU * sizeof(AliasTableEntry));

    if (!pU || !counts || !aliasTable) {
        free(seqP);
        free(pU);
        free(counts);
        free(aliasTable);
        return;
    }

    for (int i = 0; i < nU; i++) {
        pU[i] = seqP[i + 1];
    }

    free(seqP);

    initializeAliasTable(pU, nU, aliasTable);

    for (int isam = 0; isam < nSample; isam++) {
        for (int i = 0; i < nU; i++) {
            counts[i] = 0;
        }

        for (int iseq = 0; iseq < nSeqs; iseq++) {
            int k = sampleAliasMethod(aliasTable, nU);

            if (k >= 0 && k < nU) {
                counts[k] += 1;
            }
        }

        double Pc = 0.0;

        for (int i = 0; i < nU; i++) {
            if (counts[i] > 0) {
                Pc += pU[i];
            }
        }

        double dd = 0.0;

        if (Pc > 0.0) {
            for (int i = 0; i < nU; i++) {
                if (counts[i] > 0) {
                    double ps = (double) counts[i] / (double) nSeqs;
                    double pm = pU[i] / Pc;
                    dd += 0.5 * fabs(ps - pm);
                }
            }
        }

        PBs[isam] = (1.0 - beta) * Pc + beta * (1.0 - dd);
    }

    free(pU);
    free(counts);
    free(aliasTable);
}

// compute the sequence probability using CSR transition matrix P.
// start state is 0 and end state is 1.
// seq[0] should correspond to start symbol/state condition,
// seq[ns-1] should correspond to end condition.
double computeSeqProbPOMM_CSR(
    int N,
    int *S,
    int *row_ptr,
    int *col_ind,
    double *Pval,
    int ns,
    int *seq
) {
    double *A_prev = (double *) malloc(N * sizeof(double));
    double *A_curr = (double *) malloc(N * sizeof(double));

    if (A_prev == NULL || A_curr == NULL) {
        if (A_prev) free(A_prev);
        if (A_curr) free(A_curr);
        return 0.0;
    }

    int i, j, k, t;

    for (i = 0; i < N; i++) {
        A_prev[i] = 0.0;
        A_curr[i] = 0.0;
    }

    // Start state
    A_prev[0] = 1.0;

    for (t = 1; t < ns; t++) {

        // reset current alpha
        for (j = 0; j < N; j++) {
            A_curr[j] = 0.0;
        }

        // propagate probability mass through sparse outgoing transitions
        for (i = 0; i < N; i++) {
            double ai = A_prev[i];

            if (ai == 0.0) continue;

            for (k = row_ptr[i]; k < row_ptr[i + 1]; k++) {
                j = col_ind[k];

                if (S[j] == seq[t]) {
                    A_curr[j] += Pval[k] * ai;
                }
            }
        }

        // swap A_prev and A_curr
        double *tmp = A_prev;
        A_prev = A_curr;
        A_curr = tmp;
    }

    double pseq = A_prev[1];

    free(A_prev);
    free(A_curr);

    return pseq;
}

void freeArray(double *pt)
{
	free(pt);
}

void freeArrayInt(int *pt)
{
	free(pt);
}


int selectSeq(double* pU, int nU) 
{
    // Generate a random number between 0 and 1
    double randProb = (double)rand() / RAND_MAX;
    // Accumulate probabilities until randProb is less than the accumulated
    double accumulatedProb = 0.0;
    for (int i = 0; i < nU; ++i) {
        accumulatedProb += pU[i];
        if (randProb <= accumulatedProb) {
            return i; // Return the index of the selected item
        }
    }
    return -1; //something wrong. 
}


// START 
// Alias method of sampling. Sample M times from N items using probabilities p_i. 
			
void initializeAliasTable(double *probs, int N, AliasTableEntry *aliasTable) {
    double *prob = (double *)malloc(N * sizeof(double));
    int *small = (int *)malloc(N * sizeof(int));
    int *large = (int *)malloc(N * sizeof(int));

    if (!prob || !small || !large) {
        free(prob);
        free(small);
        free(large);
        return;
    }

    int smallCount = 0, largeCount = 0;

    for (int i = 0; i < N; ++i) {
        aliasTable[i].alias = i;
        aliasTable[i].prob = 1.0;

        prob[i] = probs[i] * N;
        if (prob[i] < 1.0)
            small[smallCount++] = i;
        else
            large[largeCount++] = i;
    }

    while (smallCount > 0 && largeCount > 0) {
        int less = small[--smallCount];
        int more = large[--largeCount];

        aliasTable[less].prob = prob[less];
        aliasTable[less].alias = more;

        prob[more] = (prob[more] + prob[less]) - 1.0;
        if (prob[more] < 1.0)
            small[smallCount++] = more;
        else
            large[largeCount++] = more;
    }

    while (largeCount > 0) {
        int idx = large[--largeCount];
        aliasTable[idx].prob = 1.0;
        aliasTable[idx].alias = idx;
    }

    while (smallCount > 0) {
        int idx = small[--smallCount];
        aliasTable[idx].prob = 1.0;
        aliasTable[idx].alias = idx;
    }

    free(small);
    free(large);
    free(prob);
}

int sampleAliasMethod(AliasTableEntry *aliasTable, int N) {
    double u = ((double)rand()) / ((double)RAND_MAX + 1.0);
    double r = u * N;

    int idx = (int)r;
    if (idx < 0) idx = 0;
    if (idx >= N) idx = N - 1;

    double prob = r - idx;

    if (prob < aliasTable[idx].prob)
        return idx;
    else
        return aliasTable[idx].alias;
}

// Reentrant PRNG (xorshift32): thread-safe alternative to global rand()/srand().
// State is carried in *s, so concurrent threads never share RNG state.
static inline unsigned int xorshift32R(unsigned int *s) {
    unsigned int x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

// Reentrant alias sampler: same logic as sampleAliasMethod but draws its
// uniform from a per-call RNG state instead of global rand().
static int sampleAliasMethodR(AliasTableEntry *aliasTable, int N, unsigned int *s) {
    double u = (double) xorshift32R(s) / 4294967296.0;   // [0, 1)
    double r = u * N;

    int idx = (int) r;
    if (idx < 0) idx = 0;
    if (idx >= N) idx = N - 1;

    double prob = r - idx;

    if (prob < aliasTable[idx].prob)
        return idx;
    else
        return aliasTable[idx].alias;
}

// Enumeration-free, reentrant modified-sequence-completeness sampler.
// Mirrors getModifiedSequenceCompletenessSamplingModelCSR_C's inner loop
// exactly (same alias table, same Pc/dd/Pb formula) but takes the already
// enumerated probabilities pU, so enumeration is done once by the caller, and
// uses a per-call RNG state so many calls can run concurrently on threads.
void sampleModifiedCompletenessFromProbs_C(
    double *pU,
    int nU,
    int nSeqs,
    int nSample,
    double beta,
    unsigned int seed,
    double *PBs
)
{
    if (nU <= 0 || nSeqs <= 0 || nSample <= 0) {
        return;
    }

    int *counts = (int *) malloc(nU * sizeof(int));
    AliasTableEntry *aliasTable =
        (AliasTableEntry *) malloc(nU * sizeof(AliasTableEntry));

    if (!counts || !aliasTable) {
        free(counts);
        free(aliasTable);
        return;
    }

    initializeAliasTable(pU, nU, aliasTable);

    // xorshift32 must not be seeded with 0; substitute a fixed nonzero constant.
    unsigned int st = seed ? seed : 0x9E3779B9u;

    for (int isam = 0; isam < nSample; isam++) {
        for (int i = 0; i < nU; i++) {
            counts[i] = 0;
        }

        for (int iseq = 0; iseq < nSeqs; iseq++) {
            int k = sampleAliasMethodR(aliasTable, nU, &st);

            if (k >= 0 && k < nU) {
                counts[k] += 1;
            }
        }

        double Pc = 0.0;

        for (int i = 0; i < nU; i++) {
            if (counts[i] > 0) {
                Pc += pU[i];
            }
        }

        double dd = 0.0;

        if (Pc > 0.0) {
            for (int i = 0; i < nU; i++) {
                if (counts[i] > 0) {
                    double ps = (double) counts[i] / (double) nSeqs;
                    double pm = pU[i] / Pc;
                    dd += 0.5 * fabs(ps - pm);
                }
            }
        }

        PBs[isam] = (1.0 - beta) * Pc + beta * (1.0 - dd);
    }

    free(counts);
    free(aliasTable);
}

// Build the alias table into two parallel arrays (alias index + prob) instead
// of an array of structs, so the caller can build it ONCE and share the two
// read-only arrays across sampling threads.  Identical construction to
// initializeAliasTable, so it yields the same table values.
void buildAliasTableArrays_C(double *pU, int nU, int *aliasOut, double *probOut) {
    if (nU <= 0) return;

    double *prob = (double *) malloc(nU * sizeof(double));
    int *small = (int *) malloc(nU * sizeof(int));
    int *large = (int *) malloc(nU * sizeof(int));

    if (!prob || !small || !large) {
        free(prob);
        free(small);
        free(large);
        return;
    }

    int smallCount = 0, largeCount = 0;

    for (int i = 0; i < nU; ++i) {
        aliasOut[i] = i;
        probOut[i] = 1.0;

        prob[i] = pU[i] * nU;
        if (prob[i] < 1.0)
            small[smallCount++] = i;
        else
            large[largeCount++] = i;
    }

    while (smallCount > 0 && largeCount > 0) {
        int less = small[--smallCount];
        int more = large[--largeCount];

        probOut[less] = prob[less];
        aliasOut[less] = more;

        prob[more] = (prob[more] + prob[less]) - 1.0;
        if (prob[more] < 1.0)
            small[smallCount++] = more;
        else
            large[largeCount++] = more;
    }

    while (largeCount > 0) {
        int idx = large[--largeCount];
        probOut[idx] = 1.0;
        aliasOut[idx] = idx;
    }

    while (smallCount > 0) {
        int idx = small[--smallCount];
        probOut[idx] = 1.0;
        aliasOut[idx] = idx;
    }

    free(small);
    free(large);
    free(prob);
}

// Reentrant alias draw over parallel arrays (shared, read-only across threads).
static int sampleAliasArraysR(const int *alias, const double *prob,
                              int N, unsigned int *s) {
    double u = (double) xorshift32R(s) / 4294967296.0;   // [0, 1)
    double r = u * N;

    int idx = (int) r;
    if (idx < 0) idx = 0;
    if (idx >= N) idx = N - 1;

    double p = r - idx;

    if (p < prob[idx])
        return idx;
    else
        return alias[idx];
}

// Sample the modified-sequence-completeness null from a PREBUILT alias table
// (parallel arrays) shared read-only across threads.  Only the small per-call
// counts buffer is thread-local; alias/prob/pU are shared.  Same Pc/dd/Pb
// formula as sampleModifiedCompletenessFromProbs_C.
void sampleFromAliasArrays_C(
    const int *alias,
    const double *prob,
    double *pU,
    int nU,
    int nSeqs,
    int nSample,
    double beta,
    unsigned int seed,
    double *PBs
)
{
    if (nU <= 0 || nSeqs <= 0 || nSample <= 0) {
        return;
    }

    int *counts = (int *) malloc(nU * sizeof(int));
    if (!counts) {
        return;
    }

    unsigned int st = seed ? seed : 0x9E3779B9u;

    for (int isam = 0; isam < nSample; isam++) {
        for (int i = 0; i < nU; i++) {
            counts[i] = 0;
        }

        for (int iseq = 0; iseq < nSeqs; iseq++) {
            int k = sampleAliasArraysR(alias, prob, nU, &st);

            if (k >= 0 && k < nU) {
                counts[k] += 1;
            }
        }

        double Pc = 0.0;

        for (int i = 0; i < nU; i++) {
            if (counts[i] > 0) {
                Pc += pU[i];
            }
        }

        double dd = 0.0;

        if (Pc > 0.0) {
            for (int i = 0; i < nU; i++) {
                if (counts[i] > 0) {
                    double ps = (double) counts[i] / (double) nSeqs;
                    double pm = pU[i] / Pc;
                    dd += 0.5 * fabs(ps - pm);
                }
            }
        }

        PBs[isam] = (1.0 - beta) * Pc + beta * (1.0 - dd);
    }

    free(counts);
}

//END Alias method.


// useful data structures and functionns used in constructNGramPOMMC
typedef struct {
    int* items; // Pointer to the array of integers
    int size;   // Number of integers in the list
	int numVis;	// numbe of the times the list appears	
} IntList;

typedef struct {
    IntList* lists; // Pointer to the array of IntList
    int size;       // Number of IntList in the lists
} ListOfIntLists;

bool are_lists_equal(IntList a, IntList b) {
    if (a.size != b.size) return false;
    for (int i = 0; i < a.size; i++) {
        if (a.items[i] != b.items[i]) return false;
    }
    return true;
}

// get index of newList. If new, add to lol and return the new index. 
int StoreInList(ListOfIntLists* Vecs, IntList newList) {
    // Check if newList is already in Vecs
    for (int i = 0; i < Vecs->size; i++) {
        if (are_lists_equal(Vecs->lists[i], newList)) {
            // increate the number of times it is visited.           
            Vecs->lists[i].numVis += 1;
            return i;
        }
    }
    // newList is not in Vecs, so add it
    Vecs->size++;
    if (Vecs->size == 1) {
		Vecs->lists  = (IntList*) malloc(sizeof(IntList));
	} else {
		Vecs->lists = (IntList*) realloc(Vecs->lists, Vecs->size * sizeof(IntList));
	}
    if (Vecs->lists == NULL) {
        exit(1); // Handle realloc failure, for simplicity just exit here
    }
    int newInd = Vecs->size - 1;
    Vecs->lists[newInd].size = newList.size;
    Vecs->lists[newInd].items = (int *) malloc(newList.size * sizeof(int));
    for (int i=0; i<newList.size; i++) Vecs->lists[newInd].items[i] = newList.items[i];  
    Vecs->lists[newInd].numVis = 1;
    
    return newInd;
}

//free memory.
void freeStoredLists(ListOfIntLists *Vecs)
{
    // Clean up: Remember to free the memory allocated for each list and the ListOfIntLists itself
    for (int i = 0; i < Vecs->size; i++) {
        free(Vecs->lists[i].items); // Assuming the items were dynamically allocated
    }
    free(Vecs->lists);
 }
 
//free memory of ThreeArrays
void freeThreeArrays(ThreeArrays *pt)
{
	free(pt->S);
	free(pt->P);
	free(pt->StateNumVis);
	free(pt);
} 

//note pointers in the three arrays must be freed after calling this function. 
ThreeArrays* constructNGramPOMMC(int nSeq, int *osIn, int ng)
{
	
	int N=0, iState;
	
    int *nGram;	//list of integers in the ngram
    nGram = (int *) malloc(ng * sizeof(int));
		
    ListOfIntLists Vecs; // empty ListOfIntLists for maintaining n-gram seqs associated with the states. 
    IntList vec;
    Vecs.size = 0;
    Vecs.lists = NULL;
    //set up the start state
    nGram[0] = 0;
	vec.size = 1;
	vec.items = nGram;
	vec.numVis = 0;
	iState = StoreInList(&Vecs, vec); 
	//set up the end state
    nGram[0] = -1;
	vec.size = 1;
	vec.items = nGram;
	vec.numVis = 0;
	iState = StoreInList(&Vecs, vec); 
		 
    ListOfIntLists StatePairs; // empty ListOfIntLists for storing state pairs. 
    StatePairs.size = 0;
    StatePairs.lists = NULL;
    IntList statePair;	
    int sp[2];
     
    int *stateSeq;	//state sequence
    stateSeq = (int *) malloc(nSeq * sizeof(int));
    int nStateSeq=0; 
	    
	int k = 0;
	int iS = 0;
	int ipair;
	
	int nZ = 0;
	
	for (int i=0; i < nSeq; i++) {
				
		if (osIn[i] == -1)	{//hit the end state. 
			nGram[0] = -1;
			vec.size = 1;
			vec.items = nGram;
			iState = StoreInList(&Vecs, vec); 
			stateSeq[nStateSeq] = iState;
			nStateSeq += 1;
			
			sp[0] = iS;
			sp[1] = 1;
			statePair.items = sp;
			statePair.size = 2;
			ipair = StoreInList(&StatePairs, statePair); //count the transition frequency. 
			
			continue;
		}
		
		if (osIn[i] == 0) {//start of a new sequence. 
			k=0;
		}

		if (k < ng) {			
			nGram[k] = osIn[i];
			k += 1;
		} else {
			for (int j=1; j < ng; j++) nGram[j-1] = nGram[j];
			nGram[ng-1]= osIn[i];				
		}

		if (k==1 && osIn[i] == 0) nZ +=1;

		vec.size = k;
		vec.items = nGram;		
		iState = StoreInList(&Vecs, vec); 
		stateSeq[nStateSeq] = iState;
		nStateSeq += 1;

		if (iState ==0) {
			iS = 0;
		} else {
			sp[0] = iS;
			sp[1] = iState;
			statePair.items = sp;
			statePair.size = 2;
			ipair = StoreInList(&StatePairs, statePair); //count the transition frequency.
			iS = iState; 
		}
	}	
	

	N = Vecs.size;
	printf("In constructNGramPOMMC: Nums states = %d\n",N);	
	printf("	Number of state transition pairs = %d\n",StatePairs.size);
		
	//get the state vector and transition probabilities.
	ThreeArrays *A;
	A = (ThreeArrays *) malloc(sizeof(ThreeArrays));
	A->S = (int *) malloc(N*sizeof(int));
	A->P = (double *) malloc(N*N*sizeof(double)); zeros(N,N,A->P);	
	A->StateNumVis = (int *) malloc(N*sizeof(int));
	A->N = N;
	
	for (int i=0; i < Vecs.size; i++) {
		int sym = Vecs.lists[i].items[Vecs.lists[i].size - 1];
		A->S[i] = sym;
		A->StateNumVis[i] = Vecs.lists[i].numVis;
	}	
	
	//the start and the end states have one too many numVis, delete by 1. This is because we inserted them in the begining to anchor their positions in S. 
	A->StateNumVis[0] -= 1;
	A->StateNumVis[1] -= 1;

	for (int i=0; i < StatePairs.size; i++) {
		int ii = StatePairs.lists[i].items[0];
		int jj = StatePairs.lists[i].items[1];				
		A->P[getIndex(ii,jj,N)] = (double) StatePairs.lists[i].numVis;
	}
	norm(N, A->P);
	
	//print information. 
	//PrintTransitionMatrix(N, A->P);	
	//for (int i=0; i < Vecs.size; i++) {
	//	printf("	state: %d numVis: %d\n",A->S[i],A->StateNumVis[i]);
	//}
		
	freeStoredLists(&Vecs);
	freeStoredLists(&StatePairs);
	free(stateSeq);
	free(nGram);
	
	return A; 
}


/* ------------------------------------------------------------------------
 * Exact Monte Carlo null for P_b (see pomm_exact_core.h).
 *
 * The legacy sampler above (getUniqueSeqProbsPOMM_CSR followed by
 * getModifiedSequenceCompletenessSamplingModelCSR_C) draws from a truncated,
 * renormalized enumeration in which paths below 1e-5 are recorded as if they
 * had ended.  That makes the null differ from the observed statistic, which
 * uses exact sequence probabilities.  The functions below simulate sequences
 * directly and score each distinct sequence by its exact probability.
 * ------------------------------------------------------------------------ */

static uint32_t pommThreshold(double p)
{
    if (!(p < 1.0)) return 0xffffffffu;
    if (!(p > 0.0)) return 0u;
    double scaled = floor(p * 4294967296.0);
    if (scaled >= 4294967295.0) return 0xffffffffu;
    return (uint32_t) scaled;
}

/* Reorder every CSR row by (symbol of target, target) and build its alias
   table.  Inputs are a CSR matrix (any column order, no explicit zeros).
   Returns the forward-support capacity (the largest number of states that
   share one symbol) or a negative error code. */
int pommExactPrepare(int N, const int *S, const int *rowPtr,
    const int *colInd, const double *val, int *outCol, int *outSym,
    double *outVal, uint32_t *outAlias, uint32_t *outThresh)
{
    if (N < 2 || !S || !rowPtr || !colInd || !val) return -1;
    int nnz = rowPtr[N];
    if (rowPtr[0] != 0 || nnz < 0) return -1;
    int maxRow = 0;
    for (int i = 0; i < N; i++) {
        int L = rowPtr[i + 1] - rowPtr[i];
        if (L < 0) return -1;
        if (L > maxRow) maxRow = L;
    }
    for (int e = 0; e < nnz; e++) {
        if (colInd[e] < 0 || colInd[e] >= N) return -1;
        if (!(val[e] >= 0.0) || !isfinite(val[e])) return -2;
    }

    int *order = (int *) malloc((size_t) (maxRow > 0 ? maxRow : 1) * sizeof(int));
    double *scaled = (double *) malloc((size_t) (maxRow > 0 ? maxRow : 1) * sizeof(double));
    int *small = (int *) malloc((size_t) (maxRow > 0 ? maxRow : 1) * sizeof(int));
    int *large = (int *) malloc((size_t) (maxRow > 0 ? maxRow : 1) * sizeof(int));
    if (!order || !scaled || !small || !large) {
        free(order); free(scaled); free(small); free(large);
        return -3;
    }

    for (int i = 0; i < N; i++) {
        int a = rowPtr[i], L = rowPtr[i + 1] - a;
        if (L == 0) continue;
        /* insertion sort of the row by (symbol, column): rows are short */
        for (int k = 0; k < L; k++) {
            int e = a + k, p = k;
            while (p > 0) {
                int prev = a + order[p - 1];
                int ps = S[colInd[prev]], es = S[colInd[e]];
                if (ps < es || (ps == es && colInd[prev] <= colInd[e])) break;
                order[p] = order[p - 1];
                p--;
            }
            order[p] = k;
        }
        double total = 0.0;
        for (int k = 0; k < L; k++) {
            int e = a + order[k];
            outCol[a + k] = colInd[e];
            outSym[a + k] = S[colInd[e]];
            outVal[a + k] = val[e];
            total += val[e];
        }
        /* Vose alias table over the reordered row */
        int nSmall = 0, nLarge = 0;
        for (int k = 0; k < L; k++) {
            scaled[k] = total > 0.0 ? outVal[a + k] / total * (double) L : 1.0;
            outAlias[a + k] = (uint32_t) k;
            outThresh[a + k] = 0xffffffffu;
            if (scaled[k] < 1.0) small[nSmall++] = k; else large[nLarge++] = k;
        }
        while (nSmall > 0 && nLarge > 0) {
            int less = small[--nSmall];
            int more = large[--nLarge];
            outThresh[a + less] = pommThreshold(scaled[less]);
            outAlias[a + less] = (uint32_t) more;
            scaled[more] = (scaled[more] + scaled[less]) - 1.0;
            if (scaled[more] < 1.0) small[nSmall++] = more; else large[nLarge++] = more;
        }
        while (nLarge > 0) {
            int k = large[--nLarge];
            outThresh[a + k] = 0xffffffffu;
            outAlias[a + k] = (uint32_t) k;
        }
        while (nSmall > 0) {   /* rounding leftovers */
            int k = small[--nSmall];
            outThresh[a + k] = 0xffffffffu;
            outAlias[a + k] = (uint32_t) k;
        }
    }
    free(order); free(scaled); free(small); free(large);

    /* capacity: the largest number of states that share one symbol */
    int capacity = 1;
    int *sorted = (int *) malloc((size_t) N * sizeof(int));
    if (!sorted) return -3;
    for (int i = 0; i < N; i++) sorted[i] = S[i];
    for (int i = 1; i < N; i++) {          /* insertion sort; N is moderate */
        int v = sorted[i], p = i;
        while (p > 0 && sorted[p - 1] > v) { sorted[p] = sorted[p - 1]; p--; }
        sorted[p] = v;
    }
    for (int i = 0, run = 0; i < N; i++) {
        run = (i > 0 && sorted[i] == sorted[i - 1]) ? run + 1 : 1;
        if (run > capacity) capacity = run;
    }
    free(sorted);
    return capacity;
}

typedef struct {
    size_t size;
    uint64_t *keys;
    int *counts;
    double *probs;
    int *ci, *ni;
    double *cw, *nw;
    int *symbols;
    /* probabilities of distinct sequences seen so far (key: sequence hash) */
    size_t cacheSize, cacheCount;
    uint64_t *cacheKeys;
    double *cacheProbs;
} PommExactWorkspace;

#define POMM_EXACT_CACHE_MAX ((size_t) 1 << 20)

static void pommExactFreeWorkspace(PommExactWorkspace *w)
{
    free(w->keys); free(w->counts); free(w->probs);
    free(w->ci); free(w->ni); free(w->cw); free(w->nw);
    free(w->symbols); free(w->cacheKeys); free(w->cacheProbs);
}

static int pommExactAllocWorkspace(PommExactWorkspace *w, int nSeq, int capacity,
                                   int maxLen)
{
    memset(w, 0, sizeof(*w));
    size_t size = 16;
    while (size < (size_t) nSeq * 2) size <<= 1;
    w->size = size;
    w->keys = (uint64_t *) malloc(size * sizeof(uint64_t));
    w->counts = (int *) malloc(size * sizeof(int));
    w->probs = (double *) malloc(size * sizeof(double));
    w->ci = (int *) malloc((size_t) capacity * sizeof(int));
    w->ni = (int *) malloc((size_t) capacity * sizeof(int));
    w->cw = (double *) malloc((size_t) capacity * sizeof(double));
    w->nw = (double *) malloc((size_t) capacity * sizeof(double));
    w->symbols = (int *) malloc(((size_t) maxLen + 1) * sizeof(int));
    w->cacheSize = 4096;
    w->cacheKeys = (uint64_t *) calloc(w->cacheSize, sizeof(uint64_t));
    w->cacheProbs = (double *) malloc(w->cacheSize * sizeof(double));
    if (!w->keys || !w->counts || !w->probs || !w->ci || !w->ni || !w->cw || !w->nw
        || !w->symbols || !w->cacheKeys || !w->cacheProbs) {
        pommExactFreeWorkspace(w);
        return -3;
    }
    return 0;
}

/* Cached exact probability; *found reports a hit. */
static double pommExactCacheLookup(const PommExactWorkspace *w, uint64_t hash, int *found)
{
    size_t mask = w->cacheSize - 1, slot = (size_t) hash & mask;
    while (w->cacheKeys[slot]) {
        if (w->cacheKeys[slot] == hash) { *found = 1; return w->cacheProbs[slot]; }
        slot = (slot + 1) & mask;
    }
    *found = 0;
    return 0.0;
}

static void pommExactCacheInsert(PommExactWorkspace *w, uint64_t hash, double prob)
{
    if (2 * (w->cacheCount + 1) > w->cacheSize) {
        if (w->cacheSize >= POMM_EXACT_CACHE_MAX) return;   /* full: compute on demand */
        size_t newSize = w->cacheSize * 2, newMask = newSize - 1;
        uint64_t *keys = (uint64_t *) calloc(newSize, sizeof(uint64_t));
        double *probs = (double *) malloc(newSize * sizeof(double));
        if (!keys || !probs) { free(keys); free(probs); return; }
        for (size_t i = 0; i < w->cacheSize; i++) {
            if (!w->cacheKeys[i]) continue;
            size_t slot = (size_t) w->cacheKeys[i] & newMask;
            while (keys[slot]) slot = (slot + 1) & newMask;
            keys[slot] = w->cacheKeys[i];
            probs[slot] = w->cacheProbs[i];
        }
        free(w->cacheKeys); free(w->cacheProbs);
        w->cacheKeys = keys; w->cacheProbs = probs; w->cacheSize = newSize;
    }
    size_t mask = w->cacheSize - 1, slot = (size_t) hash & mask;
    while (w->cacheKeys[slot]) slot = (slot + 1) & mask;
    w->cacheKeys[slot] = hash;
    w->cacheProbs[slot] = prob;
    w->cacheCount++;
}

/* Null replicates replicateStart .. replicateStart+nReplicates-1 for one model.
   outPb receives one P_b per replicate.  events (optional, length 3) counts
   overlong, dead-end and support-overflow sequences.  Reentrant. */
int pommExactNullPb(int N, const int *sym, const int *rowPtr, const int *col,
    const int *colSym, const double *val, const uint32_t *alias,
    const uint32_t *thresh, int capacity, int nSeq, double beta,
    uint64_t seed, uint64_t stream, uint64_t replicateStart, int nReplicates,
    int maxLen, double *outPb, long long *events)
{
    if (N < 2 || nSeq <= 0 || nReplicates < 0 || capacity <= 0 || maxLen <= 0 || !outPb)
        return -1;
    PommExactView m = {N, rowPtr, col, colSym, val, alias, thresh, sym};
    PommExactWorkspace w;
    if (pommExactAllocWorkspace(&w, nSeq, capacity, maxLen) != 0) return -3;
    size_t mask = w.size - 1;
    long long nOverlong = 0, nDead = 0, nOverflow = 0;
    for (int r = 0; r < nReplicates; r++) {
        memset(w.keys, 0, w.size * sizeof(uint64_t));
        memset(w.counts, 0, w.size * sizeof(int));
        uint64_t replicate = replicateStart + (uint64_t) r;
        for (int k = 0; k < nSeq; k++) {
            /* Same draws, hash and probability as pommSimulateSequence (the
               CUDA kernel's routine); the forward recursion runs only once
               per distinct sequence. */
            uint64_t hash;
            int status, found;
            int length = pommSimulateSymbols(&m,
                pommSequenceKey(seed, stream, replicate, (uint64_t) k), maxLen,
                w.symbols, &hash, &status);
            double prob = 0.0;
            if (status == POMM_EXACT_OVERLONG) nOverlong++;
            else if (status == POMM_EXACT_DEAD) nDead++;
            else {
                prob = pommExactCacheLookup(&w, hash, &found);
                if (!found) {
                    int st;
                    prob = pommSequenceProbability(&m, w.symbols, length, capacity,
                                                   w.ci, w.cw, w.ni, w.nw, &st);
                    if (st == POMM_EXACT_OVERFLOW) { nOverflow++; prob = 0.0; }
                    else pommExactCacheInsert(&w, hash, prob);
                }
            }
            size_t slot = (size_t) hash & mask;
            while (w.keys[slot] != 0 && w.keys[slot] != hash) slot = (slot + 1) & mask;
            if (w.keys[slot] == 0) {
                w.keys[slot] = hash;
                w.probs[slot] = prob;
            }
            w.counts[slot] += 1;
        }
        double Pc = 0.0;
        for (size_t s = 0; s < w.size; s++)
            if (w.keys[s]) Pc += w.probs[s];
        double tv = 0.0;
        if (Pc > 0.0)
            for (size_t s = 0; s < w.size; s++)
                if (w.keys[s])
                    tv += 0.5 * fabs((double) w.counts[s] / (double) nSeq - w.probs[s] / Pc);
        outPb[r] = pommPbFromTotals(Pc, tv, beta);
    }
    pommExactFreeWorkspace(&w);
    if (events) { events[0] += nOverlong; events[1] += nDead; events[2] += nOverflow; }
    return nOverflow ? -4 : 0;
}

/* Exact probabilities of U observed sequences (tokens packed with U+1
   offsets, no start/end markers) and their P_b with the given counts. */
double pommExactObservedPb(int N, const int *sym, const int *rowPtr,
    const int *col, const int *colSym, const double *val, int capacity,
    int U, const int *tokens, const int *offsets, const double *counts,
    double beta, double *outProbs, int *status)
{
    *status = 0;
    if (N < 2 || U <= 0 || capacity <= 0) { *status = -1; return 0.0; }
    PommExactView m = {N, rowPtr, col, colSym, val, NULL, NULL, sym};
    int *ci = (int *) malloc((size_t) capacity * sizeof(int));
    int *ni = (int *) malloc((size_t) capacity * sizeof(int));
    double *cw = (double *) malloc((size_t) capacity * sizeof(double));
    double *nw = (double *) malloc((size_t) capacity * sizeof(double));
    double *probs = (double *) malloc((size_t) U * sizeof(double));
    if (!ci || !ni || !cw || !nw || !probs) {
        free(ci); free(ni); free(cw); free(nw); free(probs);
        *status = -3;
        return 0.0;
    }
    double Pc = 0.0, total = 0.0;
    for (int u = 0; u < U; u++) {
        int st;
        probs[u] = pommSequenceProbability(&m, tokens + offsets[u],
            offsets[u + 1] - offsets[u], capacity, ci, cw, ni, nw, &st);
        if (st == POMM_EXACT_OVERFLOW) *status = -4;
        Pc += probs[u];
        total += counts[u];
        if (outProbs) outProbs[u] = probs[u];
    }
    double tv = 0.0;
    if (Pc > 0.0 && total > 0.0)
        for (int u = 0; u < U; u++)
            tv += 0.5 * fabs(counts[u] / total - probs[u] / Pc);
    free(ci); free(ni); free(cw); free(nw); free(probs);
    return pommPbFromTotals(Pc, tv, beta);
}


/* Single-precision versions of the two functions above.  A sequence
   probability is stored as float mantissa and int exponent. */
typedef struct { float m; int e; } PommProbF;

static PommProbF pommSequenceProbabilityF(const PommExactView *m, const float *val,
    const int *seq, int length, int capacity, int *ci, float *cw, int *ni,
    float *nw, int *status)
{
    PommProbF out = {0.0f, 0};
    int nc = 1, exponent = 0;
    ci[0] = 0;
    cw[0] = 1.0f;
    *status = POMM_EXACT_OK;
    for (int t = 0; t < length; t++) {
        int nn = pommForwardStepF(m, val, ci, cw, nc, seq[t], ni, nw, capacity, &exponent);
        if (nn < 0) { *status = POMM_EXACT_OVERFLOW; return out; }
        if (nn == 0) return out;
        int *ti = ci; ci = ni; ni = ti;
        float *tw = cw; cw = nw; nw = tw;
        nc = nn;
    }
    out.m = pommForwardEndF(m, val, ci, cw, nc);
    out.e = exponent;
    return out;
}

/* P_b of U distinct sequences with the given counts (sum nSeq). */
static double pommPbSingle(const PommProbF *probs, const int *counts, int U,
                           int nSeq, double beta)
{
    int bits = pommScaleBits(nSeq), top = -0x40000000;
    uint64_t Q = 0, D = 0;
    uint32_t mantissa;
    for (int u = 0; u < U; u++) {
        int e = pommSplitF(probs[u].m, probs[u].e, &mantissa);
        if (e > top) top = e;
    }
    for (int u = 0; u < U; u++) {
        int e = pommSplitF(probs[u].m, probs[u].e, &mantissa);
        Q += pommScaled(mantissa, e, top, bits);
    }
    for (int u = 0; u < U; u++) {
        int e = pommSplitF(probs[u].m, probs[u].e, &mantissa);
        uint64_t have = (uint64_t) counts[u] * Q;
        uint64_t want = pommScaled(mantissa, e, top, bits) * (uint64_t) nSeq;
        if (have > want) D += have - want;
    }
    return pommPbFromSums(Q, D, top, bits, nSeq, beta);
}

int pommExactNullPbSingle(int N, const int *sym, const int *rowPtr, const int *col,
    const int *colSym, const float *val, const uint32_t *alias,
    const uint32_t *thresh, int capacity, int nSeq, double beta,
    uint64_t seed, uint64_t stream, uint64_t replicateStart, int nReplicates,
    int maxLen, double *outPb, long long *events)
{
    if (N < 2 || nSeq <= 0 || nSeq > POMM_EXACT_MAX_SEQ || nReplicates < 0
        || capacity <= 0 || maxLen <= 0 || !outPb)
        return -1;
    PommExactView m = {N, rowPtr, col, colSym, NULL, alias, thresh, sym};
    int result = -3;
    size_t size = 16, cacheSize = 4096, cacheCount = 0;
    while (size < (size_t) nSeq * 2) size <<= 1;
    uint32_t *slots = (uint32_t *) malloc(size * sizeof(uint32_t));   /* index + 1 */
    uint64_t *keys = (uint64_t *) malloc((size_t) nSeq * sizeof(uint64_t));
    PommProbF *probs = (PommProbF *) malloc((size_t) nSeq * sizeof(PommProbF));
    int *counts = (int *) malloc((size_t) nSeq * sizeof(int));
    int *symbols = (int *) malloc(((size_t) maxLen + 1) * sizeof(int));
    int *ci = (int *) malloc(2 * (size_t) capacity * sizeof(int));
    float *cw = (float *) malloc(2 * (size_t) capacity * sizeof(float));
    uint64_t *cacheKeys = (uint64_t *) calloc(cacheSize, sizeof(uint64_t));
    PommProbF *cacheProbs = (PommProbF *) malloc(cacheSize * sizeof(PommProbF));
    long long nOverlong = 0, nDead = 0, nOverflow = 0;
    if (!slots || !keys || !probs || !counts || !symbols || !ci || !cw
        || !cacheKeys || !cacheProbs) goto done;
    for (int r = 0; r < nReplicates; r++) {
        int U = 0;
        memset(slots, 0, size * sizeof(uint32_t));
        for (int k = 0; k < nSeq; k++) {
            uint64_t hash;
            int status;
            int length = pommSimulateSymbols(&m, pommSequenceKey(seed, stream,
                replicateStart + (uint64_t) r, (uint64_t) k), maxLen, symbols, &hash, &status);
            if (status == POMM_EXACT_OVERLONG) nOverlong++;
            else if (status == POMM_EXACT_DEAD) nDead++;
            size_t slot = (size_t) hash & (size - 1);
            while (slots[slot] && keys[slots[slot] - 1] != hash) slot = (slot + 1) & (size - 1);
            if (slots[slot]) { counts[slots[slot] - 1]++; continue; }
            /* new in this replicate; its probability may be known already */
            PommProbF prob = {0.0f, 0};
            if (status == POMM_EXACT_OK) {
                size_t at = (size_t) hash & (cacheSize - 1);
                while (cacheKeys[at] && cacheKeys[at] != hash) at = (at + 1) & (cacheSize - 1);
                if (cacheKeys[at]) {
                    prob = cacheProbs[at];
                } else {
                    int st;
                    prob = pommSequenceProbabilityF(&m, val, symbols, length, capacity,
                        ci, cw, ci + capacity, cw + capacity, &st);
                    if (st == POMM_EXACT_OVERFLOW) nOverflow++;
                    if (2 * (cacheCount + 1) <= cacheSize) {
                        cacheKeys[at] = hash;
                        cacheProbs[at] = prob;
                        cacheCount++;
                    } else if (cacheSize < POMM_EXACT_CACHE_MAX) {
                        size_t newSize = 2 * cacheSize;
                        uint64_t *nk = (uint64_t *) calloc(newSize, sizeof(uint64_t));
                        PommProbF *np = (PommProbF *) malloc(newSize * sizeof(PommProbF));
                        if (!nk || !np) { free(nk); free(np); goto done; }
                        for (size_t i = 0; i < cacheSize; i++) {
                            if (!cacheKeys[i]) continue;
                            size_t s = (size_t) cacheKeys[i] & (newSize - 1);
                            while (nk[s]) s = (s + 1) & (newSize - 1);
                            nk[s] = cacheKeys[i];
                            np[s] = cacheProbs[i];
                        }
                        free(cacheKeys); free(cacheProbs);
                        cacheKeys = nk; cacheProbs = np; cacheSize = newSize;
                    }
                }
            }
            keys[U] = hash;
            probs[U] = prob;
            counts[U] = 1;
            slots[slot] = (uint32_t) ++U;
        }
        outPb[r] = pommPbSingle(probs, counts, U, nSeq, beta);
    }
    result = nOverflow ? -4 : 0;
done:
    free(slots); free(keys); free(probs); free(counts); free(symbols);
    free(ci); free(cw); free(cacheKeys); free(cacheProbs);
    if (events) { events[0] += nOverlong; events[1] += nDead; events[2] += nOverflow; }
    return result;
}

double pommExactObservedPbSingle(int N, const int *sym, const int *rowPtr,
    const int *col, const int *colSym, const float *val, int capacity,
    int U, const int *tokens, const int *offsets, const int *counts,
    double beta, int *status)
{
    *status = 0;
    if (N < 2 || U <= 0 || capacity <= 0) { *status = -1; return 0.0; }
    PommExactView m = {N, rowPtr, col, colSym, NULL, NULL, NULL, sym};
    int *ci = (int *) malloc(2 * (size_t) capacity * sizeof(int));
    float *cw = (float *) malloc(2 * (size_t) capacity * sizeof(float));
    PommProbF *probs = (PommProbF *) malloc((size_t) U * sizeof(PommProbF));
    double Pb = 0.0;
    if (!ci || !cw || !probs) {
        *status = -3;
    } else {
        long long nSeq = 0;
        for (int u = 0; u < U; u++) {
            int st;
            probs[u] = pommSequenceProbabilityF(&m, val, tokens + offsets[u],
                offsets[u + 1] - offsets[u], capacity, ci, cw, ci + capacity,
                cw + capacity, &st);
            if (st == POMM_EXACT_OVERFLOW) *status = -4;
            nSeq += counts[u];
        }
        if (nSeq > POMM_EXACT_MAX_SEQ) *status = -1;
        else Pb = pommPbSingle(probs, counts, U, (int) nSeq, beta);
    }
    free(ci); free(cw); free(probs);
    return Pb;
}
