"""Tests of the Baum-Welch refit after every merge in NGramPOMMSearch."""
import inspect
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


class PairHistoryTests(unittest.TestCase):
    def test_reindex_and_new_endpoints(self):
        h = POMM._PairHistory(8, "reject", 0.01)
        for i, j in [(2, 6), (5, 6)]:
            h.record(dict(ii=i, jj=j, pv=0., PBs=np.zeros(2000)))
        self.assertFalse(h.eligible(2, 6, .015))
        # 3 merges into 2; 4 becomes unreachable.
        h.advance([0, 1, 2, 5, 6, 7], [[2, 3]])
        self.assertTrue(h.eligible(2, 4, .015))
        self.assertFalse(h.eligible(3, 4, .015))
        self.assertTrue(h.eligible(4, 5, .015))

    def test_bounds_and_temporary_deferral(self):
        h = POMM._PairHistory(5, "filter", 0.01)
        h.record(dict(ii=2, jj=3, pv=.15, PBs=np.zeros(500)))
        self.assertFalse(h.eligible(2, 3, .505))
        self.assertTrue(h.eligible(2, 3, .055))
        self.assertFalse(POMM._pairDecision(0, 500, .905, .001, .005))
        self.assertTrue(POMM._pairDecision(0, 2000, .905, .001, .005))
        h.mode = 'reject'
        self.assertTrue(h.eligible(2, 3, .505))
        h.record(dict(ii=2, jj=3, pv=0., PBs=np.zeros(500)))
        self.assertTrue(h.eligible(2, 3, .015))

    def test_intermediate_pass_refreshes_priority_and_bounds(self):
        S = [0, -1, 1, 1, 2, 2, 3, 3]
        h = POMM._PairHistory(len(S), 'priority', .01)
        def record(i, p):
            h.record(dict(ii=i, jj=i+1, pv=p, PBs=np.zeros(2000)))

        record(2, .8)
        record(4, .1)
        record(6, .7)
        self.assertEqual([q[1] for q in h.queue(S, [1, 2, 3], .015)], [2, 6, 4])
        # At .505 the first pair drops to .3 and the third is eliminated.
        # Pair 4 remains deferred, retaining its original estimate.
        record(2, .3)
        record(6, 0.)
        self.assertEqual(h.queue(S, [1, 2, 3], .015), [(.3, 2, 3), (.1, 4, 5)])
        self.assertTrue(h.eligible(2, 3, .205))
        self.assertFalse(h.eligible(4, 5, .205))
        # S9 retests the first pair at .205. Its latest p must supersede
        # both earlier scores, moving it behind the deferred pair.
        record(2, .04)
        self.assertEqual(h.queue(S, [1, 2, 3], .015), [(.1, 4, 5), (.04, 2, 3)])

    def test_priority_requires_current_evidence(self):
        h = POMM._PairHistory(6, "priority", .01)
        h.record(dict(ii=2, jj=3, pv=.04, PBs=np.zeros(2000)))
        h.record(dict(ii=4, jj=5, pv=.13, PBs=np.zeros(2000)))
        S = [0, -1, 1, 1, 2, 2]
        tried = []

        def reject(batch, symbols):
            for c in batch:
                tried.append((c['ii'], c['jj']))
                yield dict(pv=0.)

        with mock.patch.object(POMM, '_refitPairwiseCandidates', return_value=[
                dict(ii=2, jj=3), dict(ii=4, jj=5)]):
            result = POMM._priorityMerge(S, None, None, [1, 2], h, .015, None,
                                         .001, 1e-6, 10, None, reject)
        self.assertIsNone(result)
        self.assertEqual(tried, [(4, 5), (2, 3)])

    def test_priority_full_search(self):
        with mock.patch.object(POMM, '_priorityMerge', wraps=POMM._priorityMerge) as queue:
            S, _, pv, null, _ = POMM.NGramPOMMSearch(
                exampleSequences(), samplingBackend='c', refitAfterMerge=True,
                pairHistory='priority', samplingSeed=1, nSample=1000)
        self.assertTrue(queue.called)
        self.assertEqual(len(null), 1000)
        self.assertGreaterEqual(pv, .01)
        self.assertEqual(sorted(S[2:]), [1, 2, 3, 3, 4, 5])

    def test_priority_commits_and_rebuilds(self):
        data = exampleSequences()
        S, P, visits = POMM.constructNGramPOMMC(data, 5)
        P = POMM.normP(P)
        original = len(S)
        with tempfile.TemporaryDirectory() as folder:
            fn = os.path.join(folder, "model")
            pv, null, pb = POMM.getPVSampledSeqsPOMM(
                S, P, data, nSample=1000, samplingSeed=1)
            POMM.saveIntermediateData(5, 5, S, P, visits, pv, null, pb,
                                      [], [], [], fn + '.inter.dat', mergeStep=.01)
            with mock.patch.object(POMM, '_priorityMerge', wraps=POMM._priorityMerge) as queue:
                S, P, pv, null, _ = POMM.NGramPOMMSearch(
                    data, samplingBackend='c', refitAfterMerge=True, fnSave=fn,
                    pairHistory='priority', samplingSeed=1, nSample=1000)
        self.assertGreater(queue.call_count, 2)
        self.assertLess(len(S), original)
        self.assertEqual(len(S), len(queue.call_args.args[4].ids))
        self.assertEqual(len(null), 1000)
        self.assertGreaterEqual(pv, .01)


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

    def test_sparse_scratch_is_reset_after_incomplete_prefixes(self):
        # Both symbol-1 states can be active. Subsequent short or impossible
        # paths must not inherit forward/backward mass from the longer path.
        S = [0, -1, 1, 1, 2, 3]
        P = np.zeros((6, 6))
        P[0, [2, 3]] = [0.6, 0.4]
        P[2, [1, 4]] = [0.3, 0.7]
        P[3, [1, 4, 5]] = [0.2, 0.5, 0.3]
        P[4, [1, 2]] = [0.6, 0.4]
        P[5, 1] = 1.
        good = [[1, 2, 1, 2], [1], [1, 3], [1, 2]]
        mixed = [good[0], [1, 2, 1, 3], good[1], good[2], [1, 3, 2], good[3]]
        for steps in (0, 1, 8):
            def fit(seqs):
                packed = POMM._packSequencesBW(seqs, [1] * len(seqs))
                return POMM._fitMergedTransitions(S, P, packed, maxSteps=steps)
            clean, _, ml, missed = fit(good)
            result, _, ll, skipped = fit(mixed)
            self.assertEqual((missed, skipped), (0, 2))
            np.testing.assert_array_equal(result, clean)
            self.assertEqual(ll, ml)
            self.assertAlmostEqual(ll, POMM.computeLogLike(S, clean, good, [1] * 4))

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

    def test_default_is_s9_and_pooled_merges_are_optional(self):
        with mock.patch.object(POMM, "_refitMergedModel",
                               wraps=POMM._refitMergedModel) as fit, \
                mock.patch.object(POMM, "_fitMergedPair",
                                  wraps=POMM._fitMergedPair) as fitPair:
            with mock.patch.object(POMM, "_priorityMerge", wraps=POMM._priorityMerge) as queue:
                default = POMM.NGramPOMMSearch(self.osIn, nSample=2000, samplingSeed=1)
            queue.assert_called()
            S, P, pv, _, _ = default
            self.assertGreater(fit.call_count + fitPair.call_count, 0)
            s9 = POMM.NGramPOMMSearch(
                self.osIn, nSample=2000, samplingSeed=1, refitAfterMerge=True,
                pairHistory='priority', mergeSteps=(.9, .5, .2))
            for actual, expected in zip(default, s9):
                np.testing.assert_array_equal(actual, expected)
            fitPair.reset_mock()
            fit.reset_mock()
            POMM.NGramPOMMSearch(self.osIn, nSample=2000, samplingSeed=1,
                                 refitAfterMerge=False)
            fit.assert_not_called()
            fitPair.assert_not_called()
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
                mock.patch.object(POMM, "_priorityMerge", wraps=POMM._priorityMerge) as queue, \
                mock.patch.object(
                    POMM, "_rankAcceptablePairwiseCandidates", rank):
            S, P, pv, _, _ = POMM.NGramPOMMSearch(
                self.osIn, pValue=target, nSample=1000, samplingSeed=1)
        # The threshold goes down in steps and ends at the target.
        self.assertEqual(ranks, sorted(ranks, reverse=True))
        queue.assert_called()
        self.assertAlmostEqual(queue.call_args.args[5], target + 0.005)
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

            with mock.patch.object(POMM, "_priorityMerge", wraps=POMM._priorityMerge) as queue, \
                    mock.patch.object(
                    POMM, "_rankAcceptablePairwiseCandidates", rank):
                res = POMM.NGramPOMMSearch(
                    self.osIn, nSample=1000, samplingSeed=1, **kwargs)
            found.extend(round(call.args[5] - .005, 6) for call in queue.call_args_list)
            return set(found), res

        self.assertEqual(thresholds(mergeSteps=())[0], {0.01})
        default = thresholds()[0]
        self.assertEqual(default, {.9, .5, .2, .01})
        self.assertEqual(thresholds(refitAfterMerge=False)[0], default | {.05})
        self.assertEqual(thresholds(pairHistory=None)[0], default | {.05})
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
            POMM.NGramPOMMSearch(self.osIn, nSample=1000, samplingSeed=1, pairHistory=None)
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
                                     samplingSeed=1, fnSave=fn, pairHistory=None)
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
                    self.osIn, nSample=1000, samplingSeed=1, fnSave=fn, refitAfterMerge=True,
                    pairHistory=None)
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


class UniqueSequencesTests(unittest.TestCase):
    def test_counts_in_order_of_first_appearance(self):
        sequences = [[3, 1], np.array([2]), (3, 1), [2, 2], [2], [3, 1, 1], [3, 1]]
        unique, counts, symbols = POMM.getUniqueSequences(sequences)
        self.assertEqual([u.tolist() for u in unique], [[3, 1], [2], [2, 2], [3, 1, 1]])
        self.assertEqual(counts, [3, 2, 1, 1])
        self.assertTrue(all(isinstance(u, np.ndarray) for u in unique))
        self.assertEqual(symbols.tolist(), [1, 2, 3])
        self.assertEqual(symbols.dtype.kind, 'i')

    def test_no_sequences(self):
        unique, counts, symbols = POMM.getUniqueSequences([])
        self.assertEqual((unique, counts, symbols.tolist()), ([], [], []))


class SparseRefitTests(unittest.TestCase):
    """The shortcuts give what the full calculations give."""

    def setUp(self):
        rng = np.random.default_rng(3)
        self.S = [0, -1] + [1 + i % 4 for i in range(20)]
        N = len(self.S)
        P = rng.random((N, N)) * (rng.random((N, N)) < 0.4)
        P[np.equal.outer(self.S, self.S)] = 0       # no repeats
        P[2:, 1] = 0.3
        P[0, 2:6] = 1.0
        P[1] = 0
        self.P = POMM.normP(P)
        self.SnumVis = [100, 100] + [int(x) for x in rng.integers(1, 50, N - 2)]
        self.SnumVis[2] = self.SnumVis[6] = 0       # equal weights
        np.random.seed(5)
        self.osU, self.osK, _ = POMM.getUniqueSequences(
            POMM.generateSequencePOMM(self.S, self.P, 300))
        self.packed = POMM._packSequencesBW(self.osU, self.osK)

    def test_pooled_order_matches_direct_likelihood(self):
        before = self.P.copy()
        expected = []
        for cand in POMM._iterFrozenPairwiseCandidates(
                self.S, self.P, self.SnumVis, [1], 0.0):
            ll = POMM.computeLogLike(self.S, cand['P'], self.osU, self.osK)
            expected.append((-ll, (cand['ii'], cand['jj'])))
        with POMM.ThreadPoolExecutor(max_workers=2) as pool:
            order = POMM._pooledLikelihoodOrder(
                self.S, self.P, self.SnumVis, 1, 0.0, self.packed, pool)
        self.assertEqual(order, [pair for _, pair in sorted(expected)])
        np.testing.assert_array_equal(before, self.P)

    def test_selective_pairs_respect_cached_block_positions(self):
        order = [(2, 6), (2, 10), (2, 14), (2, 18), (6, 10)]
        scores = {order[0]: 0.1, order[2]: 0.6}
        visited = []
        for candidate in POMM._selectivePairs(
                self.S, self.P, self.SnumVis, 1, 0.001, order, 2, scores, 0.5):
            pair = candidate['ii'], candidate['jj']
            self.assertEqual('P' in candidate, pair not in scores)
            visited.append(pair)
            scores.setdefault(pair, 0.8 if pair == order[3] else 0.2)
        self.assertEqual(visited, order[:4])
        self.assertNotIn(order[4], scores)

    def test_selective_search_rejects_invalid_modes(self):
        for size in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                POMM.NGramPOMMSearch(self.osU, pairSelectionSize=size)
        with self.assertRaises(ValueError):
            POMM.NGramPOMMSearch(self.osU, pairSelectionSize=4, refitAfterMerge=True)

    def test_exact_sampler_prepares_sparse_pair_like_dense(self):
        with mock.patch('builtins.print'):
            pairs = POMM._refitPairwiseCandidates(
                self.S, self.P, self.SnumVis, 1, self.packed, 0.001, maxSteps=20)
        self.assertTrue(pairs)
        for pair in pairs:
            dense = POMM.prepareExactModel(self.S, pair['P'])
            direct = POMM.prepareExactModel(self.S, pair)
            for key in dense:
                np.testing.assert_array_equal(direct[key], dense[key], err_msg=key)

    def test_pair_refit_matches_full_matrices(self):
        N = len(self.S)
        candidates = []
        with mock.patch('builtins.print'):
            for sm in (1, 2, 3, 4):
                candidates += POMM._refitPairwiseCandidates(
                    self.S, self.P, self.SnumVis, sm, self.packed, 0.001,
                    maxSteps=20)
        self.assertEqual(len(candidates), 40)
        for c in candidates:
            _, PTest = POMM._mergeStateJJtoII(
                c['ii'], c['jj'], N, self.SnumVis, self.P, quiet=True)
            PFit, keep, ml, nUnreachable = POMM._fitMergedTransitions(
                self.S, PTest, self.packed, maxSteps=20)
            found = np.zeros((N, N))
            found.flat[c['index']] = c['value']
            np.testing.assert_allclose(found, PFit, atol=1e-10)
            np.testing.assert_array_equal(c['keep'], keep)
            self.assertAlmostEqual(c['ml'], ml, places=7)
            self.assertEqual(c['nUnreachable'], nUnreachable)

    def test_group_refit_matches_full_matrices(self):
        N = len(self.S)
        symbols = np.asarray(self.S, dtype=np.int32)
        model = POMM.sparse.csr_matrix(self.P)
        model.sort_indices()
        for cluster in ([2, 6], [2, 6, 10], [6, 2, 18, 14], [3, 7, 11, 15, 19]):
            with mock.patch('builtins.print'):
                visits, PTest = POMM._mergeStateGroup(
                    cluster, N, self.SnumVis, self.P)
                c = POMM._refitMergedGroup(
                    cluster, symbols, model, self.SnumVis, self.packed, 0.001,
                    maxSteps=20)
            visits, PFit, ml, nUnreachable = POMM._refitMergedModel(
                self.S, PTest, visits, self.packed, maxSteps=20)
            np.testing.assert_allclose(c['rawP'], PFit, atol=1e-10)
            np.testing.assert_allclose(
                c['P'], POMM.normP(PFit.copy(), Pcut=0.001), atol=1e-10)
            np.testing.assert_allclose(c['SnumVis'], visits, rtol=1e-8)
            self.assertAlmostEqual(c['ml'], ml, places=7)
            self.assertEqual(c['nUnreachable'], nUnreachable)
            stats = []
            h1 = POMM._refitMergedGroup(
                cluster, symbols, model, self.SnumVis, self.packed, 0.001,
                maxSteps=20, plannedGroup=True,
                groupStats=lambda *values: stats.append(values))
            self.assertEqual(stats[0][2:], (True, False))
            for key in ('rawP', 'P', 'SnumVis', 'ml', 'nUnreachable'):
                np.testing.assert_array_equal(c[key], h1[key])

    def test_planned_groups_match_streaming_search(self):
        """The default planned group refits give bitwise the same search."""
        default = inspect.signature(POMM.NGramPOMMSearch).parameters['plannedGroups'].default
        self.assertIs(default, True)
        opts = dict(samplingBackend='c', sequenceBackend='c', bwBackend='c',
                    nSample=1000, samplingSeed=1, bwSeed=1)
        flags, fit = [], POMM._refitMergedGroup

        def record(*args, **kwargs):
            flags[-1].append(kwargs['plannedGroup'])
            return fit(*args, **kwargs)

        results = []
        with mock.patch('builtins.print'), mock.patch.object(POMM, '_refitMergedGroup', record):
            for planned in (False, True):
                flags.append([])
                results.append(POMM.NGramPOMMSearch(
                    exampleSequences(), plannedGroups=planned, **opts))
        self.assertGreater(len(flags[0]), 0)
        self.assertEqual(flags, [[False] * len(flags[0]), [True] * len(flags[0])])
        for a, b in zip(*results):
            np.testing.assert_array_equal(a, b)

    def test_expected_visits_solve_the_flow_equations(self):
        keep = np.arange(len(self.S))
        visits = POMM._expectedVisits(self.P, keep, self.SnumVis, self.packed)
        A = self.P.copy()
        A[1] = 0
        e = np.zeros(len(keep))
        e[0] = 1
        expected = np.linalg.solve(np.eye(len(keep)) - A.T, e) * sum(self.osK)
        np.testing.assert_allclose(visits[2:], expected[2:], rtol=1e-10)

    def test_continuation_probabilities(self):
        seqs = [[1], [1, 2], [1, 3, 2, 4], [1, 2, -1], [1, 9], [2, 1]]
        ids = [i for i, x in enumerate(self.S) if x == 1]
        found = POMM._continuationProbabilities(self.S, self.P, seqs, ids)
        for i, state in enumerate(ids):
            start = self.P.copy()
            start[0] = 0
            start[0, state] = 1
            expected = [POMM.computeSequenceProbNoEnd(ss, self.S, start)
                        for ss in seqs]
            np.testing.assert_allclose(found[i], expected, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
