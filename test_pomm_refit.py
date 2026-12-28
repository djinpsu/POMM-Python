"""Tests of the Baum-Welch refit after every merge in NGramPOMMSearch."""
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

import POMM


def exampleSequences():
    """Songs of a known model: C is followed by D after A, by E after B."""
    rng = np.random.default_rng(3)
    seqs = []
    for _ in range(300):
        seq = [1, 3, 4] if rng.random() < 0.5 else [2, 3, 5]
        while rng.random() < 0.3:
            seq = seq + ([1, 3, 4] if rng.random() < 0.5 else [2, 3, 5])
        seqs.append(seq)
    return seqs


class RefitTests(unittest.TestCase):
    def setUp(self):
        self.osIn = exampleSequences()
        osU, osK, _ = POMM.getUniqueSequences(self.osIn)
        self.osU, self.osK = osU, osK
        self.packed = POMM._packSequencesBW(osU, osK)
        self.S, P, self.SnumVis = POMM.constructNGramPOMMC(self.osIn, 3)
        self.P = POMM.normP(P)

    def merged(self):
        iid = np.where(np.array(self.S) == 3)[0]
        return POMM._mergeStateJJtoII(
            int(iid[0]), int(iid[1]), len(self.S), self.SnumVis, self.P)

    def test_sparse_fit_matches_original_baum_welch(self):
        visits, PRaw = self.merged()
        S, P, _ = POMM.removeUnreachableStates(
            self.S, POMM.normP(PRaw.copy()), returniid=True)
        ml, PRef, _ = POMM.BWPOMMCFun(
            [self.osU, self.osK, S, P.copy(), 1e-6, 10000])
        _, PFit, mlFit, nUnreachable = POMM._refitMergedModel(
            S, P, [1] * len(S), self.packed)
        self.assertEqual(nUnreachable, 0)
        self.assertAlmostEqual(ml, mlFit, places=6)
        np.testing.assert_allclose(PFit, PRef, atol=1e-8)

    def test_refit_never_lowers_likelihood_or_adds_connections(self):
        visits, PRaw = self.merged()
        P0 = POMM.normP(PRaw.copy())
        _, PFit, ml, _ = POMM._refitMergedModel(
            self.S, PRaw, visits, self.packed)
        before = POMM.computeLogLike(self.S, P0, self.osU, self.osK)
        self.assertGreaterEqual(ml, before - 1e-9)
        self.assertTrue(np.all(PFit[P0 == 0.0] == 0.0))

    def test_expected_visits_match_symbol_counts(self):
        visits, PRaw = self.merged()
        out, _, _, _ = POMM._refitMergedModel(
            self.S, PRaw, visits, self.packed)
        for sym in (1, 2, 3, 4, 5):
            expected = sum(seq.count(sym) for seq in self.osIn)
            fitted = sum(v for s, v in zip(self.S, out) if s == sym)
            self.assertAlmostEqual(fitted / expected, 1.0, places=3)

    def test_unreachable_sequences_are_counted(self):
        packed = POMM._packSequencesBW(self.osU + [np.array([5, 1])],
                                       self.osK + [1])
        P = self.P.copy()
        P[np.array(self.S) == 5, :] = 0.0
        P[np.array(self.S) == 5, 1] = 1.0
        _, _, ml, nUnreachable = POMM._refitMergedModel(
            self.S, P, self.SnumVis, packed)
        self.assertGreater(nUnreachable, 0)
        self.assertTrue(np.isfinite(ml))

    def test_search_finds_the_known_model_and_refit_is_default(self):
        with mock.patch.object(POMM, "_refitMergedModel",
                               wraps=POMM._refitMergedModel) as fit:
            S, P, pv, _, _ = POMM.NGramPOMMSearch(
                self.osIn, nSample=2000, samplingSeed=1)
            self.assertGreater(fit.call_count, 0)
            fit.reset_mock()
            POMM.NGramPOMMSearch(self.osIn, nSample=2000, samplingSeed=1,
                                 refitAfterMerge=False)
            fit.assert_not_called()
        self.assertEqual(sorted(S[2:]), [1, 2, 3, 3, 4, 5])
        self.assertGreaterEqual(pv, POMM.pValue)

    def test_interrupted_search_resumes_to_the_same_model(self):
        original = POMM.getPVSampledSeqsPOMM
        with mock.patch.object(POMM, "getPVSampledSeqsPOMM",
                               side_effect=original) as sample:
            full = POMM.NGramPOMMSearch(
                self.osIn, nSample=1000, samplingSeed=1)
            nCalls = sample.call_count
        self.assertGreater(nCalls, 2)
        for stopAt in range(nCalls):
            calls = []

            def failing(*args, **kwargs):
                calls.append(1)
                if len(calls) > stopAt:
                    raise KeyboardInterrupt
                return original(*args, **kwargs)

            with tempfile.TemporaryDirectory() as folder:
                fn = os.path.join(folder, "model")
                with mock.patch.object(POMM, "getPVSampledSeqsPOMM", failing):
                    with self.assertRaises(KeyboardInterrupt):
                        POMM.NGramPOMMSearch(self.osIn, nSample=1000,
                                             samplingSeed=1, fnSave=fn)
                resumed = POMM.NGramPOMMSearch(
                    self.osIn, nSample=1000, samplingSeed=1, fnSave=fn)
            self.assertEqual(resumed[0], full[0])
            np.testing.assert_allclose(resumed[1], full[1])
            self.assertEqual(resumed[2], full[2])

    def test_merging_uses_margin_and_final_test_uses_target(self):
        target = 0.05
        seeds, real = [], POMM.getPVSampledSeqsPOMM

        def record(*args, **kwargs):
            seeds.append(kwargs.get('samplingSeed'))
            return real(*args, **kwargs)

        ranks = []
        realRank = POMM._rankAcceptablePairwiseCandidates

        def rank(results, threshold):
            ranks.append(threshold)
            return realRank(results, threshold)

        with mock.patch.object(POMM, "getPVSampledSeqsPOMM", record), \
                mock.patch.object(
                    POMM, "_rankAcceptablePairwiseCandidates", rank):
            S, P, pv, _, _ = POMM.NGramPOMMSearch(
                self.osIn, pValue=target, nSample=1000, samplingSeed=1)
        self.assertGreater(len(ranks), 0)
        for threshold in ranks:
            self.assertAlmostEqual(threshold, target + 0.005)
        # Merging shares one seed; the final test must not reuse it.
        self.assertEqual(set(seeds[:-1]), {1})
        self.assertNotEqual(seeds[-1], 1)
        fresh = real(S, P, self.osIn, nSample=1000, samplingSeed=seeds[-1],
                     samplingBackend=POMM.selectPOMMBackends()[
                         'samplingBackend'])
        self.assertEqual(pv, fresh[0])

    def test_pv_cache_is_not_shared_between_modes(self):
        saved = {'model': POMM._modelFingerprint(self.S, self.P),
                 'pvs': {(2, 3): 0.4}}
        self.assertEqual(
            POMM._loadPairwisePvCache(saved, self.S, self.P, 'refit'), {})


if __name__ == "__main__":
    unittest.main()
