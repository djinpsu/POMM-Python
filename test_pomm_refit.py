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
        # The threshold goes down in steps and ends at the target.
        self.assertEqual(ranks, sorted(ranks, reverse=True))
        self.assertAlmostEqual(ranks[-1], target + 0.005)
        allowed = [step + 0.005 for step in
                   (*POMM.mergeStepsDefault, target) if step >= target]
        for threshold in ranks:
            self.assertLess(min(abs(threshold - x) for x in allowed), 1e-12)
        # Merging shares one seed; the final test must not reuse it.
        self.assertEqual(set(seeds[:-1]), {1})
        self.assertNotEqual(seeds[-1], 1)
        fresh = real(S, P, self.osIn, nSample=1000, samplingSeed=seeds[-1],
                     samplingBackend=POMM.selectPOMMBackends()[
                         'samplingBackend'])
        self.assertEqual(pv, fresh[0])

    def test_merge_steps(self):
        def thresholds(**kwargs):
            found, realRank = [], POMM._rankAcceptablePairwiseCandidates

            def rank(results, threshold):
                found.append(round(threshold - 0.005, 6))
                return realRank(results, threshold)

            with mock.patch.object(
                    POMM, "_rankAcceptablePairwiseCandidates", rank):
                res = POMM.NGramPOMMSearch(
                    self.osIn, nSample=1000, samplingSeed=1, **kwargs)
            return set(found), res

        self.assertEqual(thresholds(mergeSteps=())[0], {0.01})
        self.assertEqual(thresholds(refitAfterMerge=False)[0], {0.01})
        used, res = thresholds(mergeSteps=(0.05, 0.2, 0.001))
        self.assertEqual(used, {0.2, 0.05, 0.01})
        self.assertEqual(sorted(res[0][2:]), [1, 2, 3, 3, 4, 5])
        with self.assertRaises(ValueError):
            POMM.NGramPOMMSearch(self.osIn, mergeSteps=(1.5,))

    def test_steps_above_the_start_model_are_skipped(self):
        real = POMM.getPVSampledSeqsPOMM

        def low(*args, **kwargs):
            pv, PBs, PbT = real(*args, **kwargs)
            return min(pv, 0.1), PBs, PbT

        found, realRank = [], POMM._rankAcceptablePairwiseCandidates

        def rank(results, threshold):
            found.append(round(threshold - 0.005, 6))
            return realRank(results, threshold)

        with mock.patch.object(POMM, "getPVSampledSeqsPOMM", low), \
                mock.patch.object(
                    POMM, "_rankAcceptablePairwiseCandidates", rank):
            POMM.NGramPOMMSearch(self.osIn, nSample=1000, samplingSeed=1)
        self.assertEqual(max(found), 0.05)

    def test_checkpoint_without_a_step_continues_at_the_target(self):
        _, PBs, PbT = POMM.getPVSampledSeqsPOMM(
            self.S, self.P, self.osIn, nSample=1000, samplingSeed=1)
        with tempfile.TemporaryDirectory() as folder:
            fn = os.path.join(folder, "model")
            POMM.saveIntermediateData(
                3, 3, self.S, self.P, self.SnumVis, 0.95, PBs, PbT,
                [], [], [], fn + '.inter.dat')
            self.assertIsNone(POMM._readMergeStep(fn + '.inter.dat'))
            found, realRank = [], POMM._rankAcceptablePairwiseCandidates

            def rank(results, threshold):
                found.append(round(threshold - 0.005, 6))
                return realRank(results, threshold)

            with mock.patch.object(
                    POMM, "_rankAcceptablePairwiseCandidates", rank):
                POMM.NGramPOMMSearch(self.osIn, nSample=1000,
                                     samplingSeed=1, fnSave=fn)
        self.assertEqual(set(found), {0.01})

    def test_several_merges_per_set_of_refits(self):
        # From a 5-gram model, many pairs of one symbol can be merged.
        def search(misses):
            folder = tempfile.TemporaryDirectory()
            self.addCleanup(folder.cleanup)
            fn = os.path.join(folder.name, "model")
            S, P, visits = POMM.constructNGramPOMMC(self.osIn, 5)
            P = POMM.normP(P)
            pv, PBs, PbT = POMM.getPVSampledSeqsPOMM(
                S, P, self.osIn, nSample=1000, samplingSeed=1)
            symbols = [1, 2, 3, 4, 5]     # leave all to the pairwise stage
            POMM.saveIntermediateData(
                5, 5, S, P, visits, pv, PBs, PbT, symbols, symbols, [],
                fn + '.inter.dat')
            fits = []
            real = POMM._refitPairwiseCandidates

            def count(*args, **kwargs):
                out = real(*args, **kwargs)
                fits.append(len(out))
                return out

            with mock.patch.object(POMM, "_PAIR_MISSES", misses), \
                    mock.patch.object(
                        POMM, "_refitPairwiseCandidates", count):
                res = POMM.NGramPOMMSearch(
                    self.osIn, nSample=1000, samplingSeed=1, fnSave=fn)
            return res, sum(fits), len(S)

        one, fitsOne, nStart = search(0)
        many, fitsMany, _ = search(24)
        self.assertGreater(nStart, 12)
        self.assertLess(fitsMany, fitsOne)
        for S, P, pv, _, _ in (one, many):
            self.assertEqual(sorted(S[2:]), [1, 2, 3, 3, 4, 5])
            self.assertGreaterEqual(pv, POMM.pValue)

    def test_pv_cache_is_not_shared_between_modes(self):
        saved = {'model': POMM._modelFingerprint(self.S, self.P),
                 'pvs': {(2, 3): 0.4}}
        self.assertEqual(
            POMM._loadPairwisePvCache(saved, self.S, self.P, 'refit'), {})


if __name__ == "__main__":
    unittest.main()
