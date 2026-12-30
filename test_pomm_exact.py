"""Tests for the exact Monte Carlo null of P_b (pomm_exact_core.h).

Run inside one base directory.
"""
import os
import tempfile
import unittest
from unittest import mock
from collections import Counter

import numpy as np

import POMM

M64 = (1 << 64) - 1


def mix64(z):
    z ^= z >> 30
    z = (z * 0xBF58476D1CE4E5B9) & M64
    z ^= z >> 27
    z = (z * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def sequence_key(seed, stream, replicate, sequence):
    h = mix64((seed + 0x9E3779B97F4A7C15) & M64)
    h = mix64(h ^ ((stream + 0x632BE59BD9B4E019) & M64))
    h = mix64(h ^ ((replicate + 0x8CB92BA72F3D8DD7) & M64))
    return mix64(h ^ ((sequence + 0xD6E8FEB86659FD93) & M64))


def dense_probability(S, P, seq):
    S = np.asarray(S)
    alpha = np.zeros(len(S))
    alpha[0] = 1.0
    for symbol in list(seq) + [-1]:
        alpha = (alpha @ P) * (S == symbol)
    return alpha[1]


def reference_replicate(model, S, P, n_seq, seed, stream, replicate, beta):
    """Independent re-implementation from the specification in the header."""
    sequences = []
    for k in range(n_seq):
        state_rng = sequence_key(seed, stream, replicate, k)
        state, seq = 0, []
        while True:
            a, b = int(model['rowPtr'][state]), int(model['rowPtr'][state + 1])
            state_rng = (state_rng + 0x9E3779B97F4A7C15) & M64
            u = mix64(state_rng)
            lo, hi = u & 0xFFFFFFFF, u >> 32
            column = (lo * (b - a)) >> 32
            pick = column if hi < int(model['thresh'][a + column]) else int(model['alias'][a + column])
            nxt = int(model['col'][a + pick])
            if nxt == 1:
                break
            seq.append(int(S[nxt]))
            state = nxt
        sequences.append(tuple(seq))
    counts = Counter(sequences)
    probs = {s: dense_probability(S, P, s) for s in counts}
    Pc = sum(probs.values())
    tv = sum(0.5 * abs(counts[s] / n_seq - probs[s] / Pc) for s in counts)
    return (1 - beta) * Pc + beta * (1 - tv)


def random_model(seed, symbols=(1, 1, 2, 2, 3, 3, 3), fanout=4, end=(0.1, 0.4)):
    rng = np.random.default_rng(seed)
    S = [0, -1] + list(symbols)
    N = len(S)
    P = np.zeros((N, N))
    for row in [0] + list(range(2, N)):
        support = rng.choice(np.arange(2, N), size=min(fanout, N - 2), replace=False)
        P[row, support] = rng.random(len(support)) + 0.05
        if row:
            P[row, :] *= (1 - rng.uniform(*end)) / P[row, :].sum()
            P[row, 1] = 1 - P[row, :].sum()
    return S, POMM.normP(P)


class ExactSamplerTests(unittest.TestCase):
    def test_replicates_match_independent_reference(self):
        S, P = random_model(1)
        model = POMM.prepareExactModel(S, P)
        seed, stream = 0xDEADBEEF12345, 99
        expected = [reference_replicate(model, S, P, 40, seed, stream, 3 + r,
                                        POMM.betaTotalVariationDistance)
                    for r in range(6)]
        for precision, tolerance in (("double", 1e-12), ("single", 1e-7)):
            with self.subTest(precision), mock.patch.object(POMM, "exactPrecision", precision):
                samples, events = POMM._exactNullC(
                    [model], 40, 6, seed=seed, streams=[stream], sampleOffset=3)
                self.assertEqual(int(events.sum()), 0)
                np.testing.assert_allclose(samples[0], expected, rtol=0, atol=tolerance)

    def test_observed_matches_forward_definition(self):
        S, P = random_model(2)
        data = [list(s) for s in POMM.generateSequencePOMM(S, P, 60)]
        observations = POMM.prepareExactObservations(data)
        model = POMM.prepareExactModel(S, P)
        unique = list(Counter(tuple(x) for x in data).items())
        probs = np.array([dense_probability(S, P, s) for s, _ in unique])
        counts = np.array([c for _, c in unique], dtype=float)
        Pc = probs.sum()
        tv = 0.5 * np.abs(counts / counts.sum() - probs / Pc).sum()
        beta = POMM.betaTotalVariationDistance
        for precision, tolerance in (("double", 1e-12), ("single", 1e-7)):
            with self.subTest(precision), mock.patch.object(POMM, "exactPrecision", precision):
                self.assertAlmostEqual(POMM.exactObservedPb(model, observations),
                                       (1 - beta) * Pc + beta * (1 - tv), delta=tolerance)

    def test_independent_of_thread_split_and_offsets(self):
        S, P = random_model(3)
        model = POMM.prepareExactModel(S, P)
        old = os.environ.get("POMM_SAMPLING_THREADS")
        try:
            os.environ["POMM_SAMPLING_THREADS"] = "1"
            one, _ = POMM._exactNullC([model], 25, 200, seed=5, streams=[7])
            os.environ["POMM_SAMPLING_THREADS"] = "3"
            three, _ = POMM._exactNullC([model], 25, 200, seed=5, streams=[7])
        finally:
            if old is None:
                os.environ.pop("POMM_SAMPLING_THREADS", None)
            else:
                os.environ["POMM_SAMPLING_THREADS"] = old
        np.testing.assert_array_equal(one, three)
        tail, _ = POMM._exactNullC([model], 25, 50, seed=5, streams=[7], sampleOffset=150)
        np.testing.assert_array_equal(tail[0], one[0, 150:])
        other, _ = POMM._exactNullC([model], 25, 50, seed=5, streams=[8])
        self.assertFalse(np.array_equal(other[0], one[0, :50]))

    def test_true_model_null_matches_naive_simulation(self):
        from scipy.stats import ks_2samp
        S, P = random_model(4)
        model = POMM.prepareExactModel(S, P)
        exact, _ = POMM._exactNullC([model], 80, 1500, seed=11, streams=[0])
        rng = np.random.default_rng(3)
        np.random.seed(3)
        naive = []
        cache = {}
        for _ in range(600):
            seqs = [tuple(s) for s in POMM.generateSequencePOMM(S, P, 80)]
            counts = Counter(seqs)
            probs = {}
            for s in counts:
                if s not in cache:
                    cache[s] = dense_probability(S, P, s)
                probs[s] = cache[s]
            Pc = sum(probs.values())
            tv = sum(0.5 * abs(counts[s] / 80 - probs[s] / Pc) for s in counts)
            beta = POMM.betaTotalVariationDistance
            naive.append((1 - beta) * Pc + beta * (1 - tv))
        del rng
        self.assertGreater(ks_2samp(exact[0], naive).pvalue, 1e-3)

    def test_pvalue_api_and_tie_tolerance(self):
        S, P = random_model(5)
        data = [list(s) for s in POMM.generateSequencePOMM(S, P, 50)]
        pv, PBs, PbT = POMM.getPVSampledSeqsPOMM(S, P, data, nSample=300,
                                                 samplingBackend="c", samplingSeed=4)
        self.assertTrue(np.all(np.diff(PBs) >= 0))
        self.assertAlmostEqual(pv, np.mean(PBs <= PbT))
        observed = POMM.exactObservedPb(POMM.prepareExactModel(S, P),
                                        POMM.prepareExactObservations(data))
        self.assertAlmostEqual(PbT, observed + POMM.pbTieTolerance, places=15)

    def test_nonterminating_model_is_reported_not_hung(self):
        S = [0, -1, 1, 2]
        P = np.zeros((4, 4))
        P[0, 2] = 1.0
        P[2, 3] = 1.0
        P[3, 2] = 1.0          # 1 -> 2 -> 1 ... never ends
        model = POMM.prepareExactModel(S, P)
        old = POMM.exactMaxSequenceLength
        try:
            POMM.exactMaxSequenceLength = 50
            samples, events = POMM._exactNullC([model], 5, 3, seed=1, streams=[0])
        finally:
            POMM.exactMaxSequenceLength = old
        self.assertEqual(int(events[0, 0]), 15)
        np.testing.assert_array_equal(samples, 0.0)


class CalibrationTests(unittest.TestCase):
    def test_true_model_is_rejected_at_the_nominal_rate(self):
        # Most sequences of this model are individually rare. The sampler used
        # until 2026-12-29 rejects it in 48% of cases at p < 0.01.
        rng = np.random.default_rng(8)
        S = [0, -1] + list(range(1, 11))
        P = np.zeros((12, 12))
        P[0, 2:] = rng.dirichlet(np.ones(10))
        for row in range(2, 12):
            P[row, 2:] = 0.9 * rng.dirichlet(np.ones(10))
            P[row, 1] = 0.1
        np.random.seed(5)
        n, pvs = 300, []
        for k in range(n):
            data = [list(s) for s in POMM.generateSequencePOMM(S, P, 500)]
            pvs.append(POMM.getPVSampledSeqsPOMM(
                S, P, data, nSample=300, samplingSeed=k)[0])
        for level in (0.01, 0.05, 0.10):
            rate = np.mean(np.array(pvs) < level)
            self.assertLess(abs(rate - level),
                            4 * np.sqrt(level * (1 - level) / n), (level, rate))


class EarlyDecisionTests(unittest.TestCase):
    def test_same_samples_and_consistent_decisions(self):
        S, P = random_model(6)
        np.random.seed(2)
        short = 0
        for k in range(12):
            data = [list(s) for s in POMM.generateSequencePOMM(S, P, 60)]
            if k % 3 == 0:                  # data that the model does not explain
                data = [s[:1] for s in data]
            full = POMM.getPVSampledSeqsPOMM(S, P, data, nSample=4000, samplingSeed=k)
            for threshold in (0.015, 0.205, 0.905):
                pv, PBs, PbT = POMM.getPVSampledSeqsPOMM(
                    S, P, data, nSample=4000, samplingSeed=k, threshold=threshold)
                self.assertEqual(PbT, full[2])
                self.assertAlmostEqual(pv, np.mean(PBs <= PbT))
                self.assertEqual(pv >= threshold, full[0] >= threshold)
                self.assertIn(len(PBs), (500, 2000, 4000))
                short += len(PBs) < 4000
        self.assertGreater(short, 20)

    def test_no_early_decision_near_the_threshold(self):
        self.assertFalse(POMM._decidedEarly(8, 500, 0.015))
        self.assertTrue(POMM._decidedEarly(0, 500, 0.015))
        self.assertTrue(POMM._decidedEarly(100, 500, 0.015))


class SearchTests(unittest.TestCase):
    osIn = [[1, 2, 3], [1, 3, 2], [2, 3], [1, 2]] * 25

    def test_final_test_uses_all_samples(self):
        PBs = POMM.NGramPOMMSearch(self.osIn, nSample=3000, samplingSeed=1)[3]
        self.assertEqual(len(PBs), 3000)

    def test_checkpoint_of_the_other_sampler_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            fn = os.path.join(folder, "model")
            real, calls = POMM.getPVSampledSeqsPOMM, []

            def failing(*args, **kwargs):
                calls.append(1)
                if len(calls) > 1:
                    raise KeyboardInterrupt
                return real(*args, **kwargs)

            with mock.patch.object(POMM, "getPVSampledSeqsPOMM", failing), \
                    self.assertRaises(KeyboardInterrupt):
                POMM.NGramPOMMSearch(self.osIn, nSample=500, samplingSeed=1, fnSave=fn)
            with self.assertRaisesRegex(ValueError, "nullSampler='exact'"):
                POMM.NGramPOMMSearch(self.osIn, nSample=500, samplingSeed=1,
                                     fnSave=fn, nullSampler='enumeration')
            POMM.NGramPOMMSearch(self.osIn, nSample=500, samplingSeed=1, fnSave=fn)

    def test_rounding_errors_do_not_change_the_proposals(self):
        D = np.random.default_rng(1).integers(1, 4, 45) / 4
        noisy = D + np.random.default_rng(2).uniform(-1e-15, 1e-15, 45)
        iid = list(range(2, 12))
        self.assertEqual(POMM._stage3ClusterCandidates(D, iid),
                         POMM._stage3ClusterCandidates(noisy, iid))


class SinglePrecisionTests(unittest.TestCase):
    """The default single-precision sampler against double, and across hardware."""

    def setUp(self):
        self.models = [random_model(seed) for seed in (1, 2, 3)]
        # long sequences: the forward weights must be rescaled many times
        self.models.append(random_model(4, end=(0.02, 0.03)))

    def test_default_is_single(self):
        self.assertEqual(POMM.exactPrecision, "single")

    def test_null_matches_double(self):
        for S, P in self.models:
            model = POMM.prepareExactModel(S, P)
            single, _ = POMM._exactNullC([model], 120, 400, seed=9, streams=[0])
            with mock.patch.object(POMM, "exactPrecision", "double"):
                double, _ = POMM._exactNullC([model], 120, 400, seed=9, streams=[0])
            self.assertLess(np.abs(single - double).max(), POMM.pbTieTolerance / 4)

    def test_observed_matches_double(self):
        for S, P in self.models:
            np.random.seed(5)
            seqs = [list(map(int, s)) for s in POMM.generateSequencePOMM(S, P, 150)]
            model = POMM.prepareExactModel(S, P)
            observations = POMM.prepareExactObservations(seqs)
            single = POMM.exactObservedPb(model, observations)
            with mock.patch.object(POMM, "exactPrecision", "double"):
                double = POMM.exactObservedPb(model, observations)
            self.assertAlmostEqual(single, double, delta=POMM.pbTieTolerance / 4)


class NGramStartTests(unittest.TestCase):
    """Merging starts from the shortest n-gram model with p >= ngramPValue."""

    def start(self, pvalues, **kwargs):
        """The n-gram order chosen when the models have these p-values."""
        seqs = [[1, 2, 1, 3], [2, 1, 3], [1, 2], [3, 2, 1, 2]] * 5
        tested = []

        class Chosen(Exception):
            pass

        def fake(S, P, osIn, *args, **kw):
            tested.append(len(S))
            return pvalues[len(tested) - 1], np.zeros(2), 0.0

        def stop(osIn, n):
            raise Chosen(n - 1)

        with mock.patch.object(POMM, "getPVSampledSeqsPOMM", fake), \
                mock.patch.object(POMM, "getUniqueSequencesByStartSymbol", stop):
            with self.assertRaises(Chosen) as caught:
                POMM.NGramPOMMSearch(seqs, pValue=0.01, samplingBackend="c",
                                     samplingSeed=1, **kwargs)
        return caught.exception.args[0], len(tested)

    def test_choice(self):
        self.assertEqual(self.start([0.0, 0.7]), (2, 2))
        self.assertEqual(self.start([0.0, 0.1, 0.99]), (3, 3))
        # never above the cutoff: the best of the first and three longer ones
        self.assertEqual(self.start([0.0, 0.1, 0.3, 0.2, 0.25]), (3, 5))
        self.assertEqual(self.start([0.0, 0.1], ngramPValue=0.0), (2, 2))


if __name__ == "__main__":
    unittest.main()
