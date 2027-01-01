"""CPU-only Stage 4 refits, sparse commits, sampling budgets and checkpoints."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import POMM as p
from test_pomm_refit import exampleSequences


class SparseStage4Tests(unittest.TestCase):
    def test_pruning_and_visit_weights(self):
        data = exampleSequences()
        S, P, visits = p.constructNGramPOMMC(data, 5)
        P = p.normP(P)
        packed = p._packSequencesBW(*p.getUniqueSequences(data)[:2])
        csr = p.sparse.csr_matrix(P)
        checked = 0
        for symbol in set(S[2:]):
            pairs = p._refitPairwiseCandidates(S, csr, visits, symbol, packed, .001)
            for pair in pairs:
                dense = p._applyPairwiseMerge(S, P, visits, pair, .001)
                retained = pair['retained']
                sparse = p._applyPairwiseMerge(S, csr, visits, pair, .001)
                self.assertEqual(pair['retained'], retained)
                self.assertEqual(dense[0], sparse[0])
                self.assertTrue(sparse[1].has_canonical_format)
                np.testing.assert_array_equal(dense[1], sparse[1].toarray())
                np.testing.assert_array_equal(dense[2], sparse[2])
                checked += 1
        self.assertGreater(checked, 0)
        np.testing.assert_array_equal(csr.toarray(), P)

    def test_prune_tiny_edges(self):
        S = [0, -1, 1, 2, 3]
        P = np.zeros((5, 5))
        P[0, 2] = 1.
        P[2, 1:] = [1.-1.5e-10, 0., .75e-10, .75e-10]
        P[3:, 1] = 1.
        index = np.flatnonzero(P)
        pair = p._RefittedPair(N=5, index=index, value=P.flat[index], Pcut=0.)
        states, mat, kept = p._sparsePairModel(S, pair)
        ref, dense, ids = p.removeUnreachableStates(S, pair["P"], returniid=True)
        self.assertEqual((states, kept), (ref, ids))
        np.testing.assert_array_equal(mat.toarray(), dense)

    def test_search_and_checkpoint(self):
        data = exampleSequences()
        args = dict(samplingBackend='c', bwBackend='c', samplingSeed=1, bwSeed=1, nSample=1000)
        # Start both runs at the same 5-gram checkpoint with earlier merges
        # skipped, so this small fixture exercises several real commits.
        S, P, visits = p.constructNGramPOMMC(data, 5)
        P = p.normP(P)
        pv, null, pb = p.getPVSampledSeqsPOMM(
            S, P, data, nSample=1000, samplingSeed=1, samplingBackend="c")
        with tempfile.TemporaryDirectory() as folder:
            def run(**options):
                name = str(Path(folder) / str(options.get("sparseStage4", "default")))
                p.saveIntermediateData(5, 5, S, P, visits, pv, null, pb,
                                       [], [], [], name + ".inter.dat", mergeStep=.01)
                return p.NGramPOMMSearch(data, fnSave=name, **args, **options)
            with mock.patch.object(p, '_sparsePairModel', wraps=p._sparsePairModel) as commit:
                dense = run(sparseStage4=False)
                commit.assert_not_called()
                result = run()
                self.assertGreater(commit.call_count, 1)
        self.assertIsInstance(result[1], np.ndarray)
        for a, b in zip(dense, result):
            np.testing.assert_array_equal(a, b)
        S, P = result[:2]
        csr = p.sparse.csr_matrix(P)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "check"
            p.saveIntermediateData(1, 1, S, csr, [], 0., [], 0., [], [], [], path)
            restored = p.readIntermediateData(path)[3]
            self.assertIsInstance(restored, np.ndarray)
            np.testing.assert_array_equal(restored, P)
            self.assertEqual(p._modelFingerprint(S, csr), p._modelFingerprint(S, restored))

    def test_no_pooled_search(self):
        with self.assertRaisesRegex(ValueError, "G3"):
            p.NGramPOMMSearch([], sparseStage4=True, refitAfterMerge=False)
        with mock.patch.object(p, '_sparsePairModel', wraps=p._sparsePairModel) as commit:
            p.NGramPOMMSearch(exampleSequences(), samplingBackend='c', bwBackend='c',
                              samplingSeed=1, bwSeed=1, nSample=1000, refitAfterMerge=False)
            commit.assert_not_called()


class FirstPassTests(unittest.TestCase):
    def test_default_and_uncapped_checkpoint(self):
        for schedule in ("baseline", "G1a", "G1b"):
            self.assertIsNone(p._resolveFirstPass(schedule, "auto"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model"
            p.saveIntermediateData(*([None] * 11), path, nullSampler="exact")
            p._checkCheckpointSampler(path, "exact", stage4FirstPass="G5a")
            with self.assertRaisesRegex(ValueError, "stage4FirstPass"):
                p._checkCheckpointSampler(path, "exact", stage4FirstPass=None)
            p.saveIntermediateData(*([None] * 11), path, nullSampler="exact", stage4FirstPass=None)
            p._checkCheckpointSampler(path, "exact", stage4FirstPass=None)
            with self.assertRaisesRegex(ValueError, "stage4FirstPass=None"):
                p._checkCheckpointSampler(path, "exact")

    def test_caps_preserve_interim_bounds(self):
        looks, error = p._samplingLooks(10000, False, "G1c")
        self.assertEqual(p.STAGE4_FIRST_PASS_CAPS,
                         {"G5a": 5000, "G5b": 2500, "G5c": 1000, "G5d": 2000})
        for cap in p.STAGE4_FIRST_PASS_CAPS.values():
            self.assertEqual(p._pairSamplingPlan(10000, False, "G1c", cap),
                             ([n for n in looks if n < cap], error, cap))

    def test_cap_on_cpu_pairs_only(self):
        calls = []

        def sample(models, nseq, count, *, sampleOffset, **kwargs):
            calls.append((sampleOffset, count))
            return (np.arange(count) % 2)[None, :], np.zeros((1, 3))

        with mock.patch.object(p, "prepareExactModel", return_value={}), \
                mock.patch.object(p, "exactObservedPb", return_value=.5), \
                mock.patch.object(p, "_exactNullC", sample):
            args = dict(observations={"nSeq": 1}, stage4Schedule="G1c", pairCap=5000)
            result = next(p._evaluatePairwiseCandidatesC(
                [p._RefittedPair()], [], [], 10000, threshold=.5, samplingSeed=1, **args))
            self.assertEqual(len(result["PBs"]), 5000)
            self.assertEqual(calls, [(0, 250), (250, 750), (1000, 1500), (2500, 2500)])
            calls.clear()
            p._exactPValue([], {}, [], 10000, seed=1, **args)
            self.assertEqual(calls, [(0, 10000)])


class RefitSettingsTests(unittest.TestCase):
    def test_mac_physical_cores_and_fallback(self):
        with mock.patch.object(p.sys, 'platform', 'darwin'), \
                mock.patch.object(p, 'nCPU', 24), mock.patch.object(p, 'nProc', 23), \
                mock.patch.object(p.subprocess, 'check_output', return_value=b'12\n') as detect:
            self.assertEqual(p._detectRefitWorkers(), 12)
            detect.side_effect = OSError
            self.assertEqual(p._detectRefitWorkers(), 8)

    def test_linux_affinity_and_smt(self):
        def siblings(path):
            cpu = int(path.parents[1].name[3:]) % 12
            return f'{cpu},{cpu+12}\n'

        with mock.patch.object(p.sys, 'platform', 'linux'), \
                mock.patch.object(p, 'nCPU', 24), \
                mock.patch.object(os, 'sched_getaffinity', create=True, return_value=set(range(24))) as mask, \
                mock.patch.object(p, '_linuxRefitLimit', side_effect=lambda n: n), \
                mock.patch.object(Path, 'read_text', siblings):
            self.assertEqual(p._detectRefitWorkers(), 12)
            mask.return_value = {0, 12, 13}
            self.assertEqual(p._detectRefitWorkers(), 2)

    def test_linux_cpu_quota_in_parent(self):
        files = {'/group': '0::/user/job', '/cg/cpu.max': 'max 100000',
                 '/cg/user/cpu.max': '300000 100000', '/cg/user/job/cpu.max': 'max 100000'}
        with mock.patch.object(Path, 'read_text', lambda path: files[str(path)]):
            self.assertEqual(p._linuxRefitLimit(12, Path('/cg'), Path('/group')), 3)
            self.assertEqual(p._linuxRefitLimit(1, Path('/cg'), Path('/group')), 1)

    def test_worker_count_does_not_change_refit_batches_or_results(self):
        data = exampleSequences()
        reference = None
        for count in (None, 8, 12, 24):
            with self.subTest(count=count), \
                    mock.patch.object(p, 'ThreadPoolExecutor', wraps=p.ThreadPoolExecutor) as pool, \
                    mock.patch.object(p, '_refitPairwiseCandidates',
                                      wraps=p._refitPairwiseCandidates) as fits:
                result = p.NGramPOMMSearch(data, samplingBackend='c', nSample=1000,
                                             samplingSeed=1, bwSeed=1,
                                             **({} if count is None else {'refitWorkers': count}))
                pool.assert_any_call(max_workers=count or p.DEFAULT_REFIT_WORKERS)
                self.assertTrue(fits.called)
                batches = [call.kwargs['pairs'] for call in fits.call_args_list]
                if reference is None:
                    reference = batches, result
                self.assertEqual(batches, reference[0])
                for actual, expected in zip(result, reference[1]):
                    np.testing.assert_array_equal(actual, expected)

    def test_invalid_refit_workers(self):
        for count in (0, -1, 1.5, True):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, 'refitWorkers'):
                p.NGramPOMMSearch([], refitWorkers=count)

    def test_stage4_limit_and_inheritance(self):
        for override, expected in [({}, 500), ({"stage4MaxSteps": None}, 83),
                                   ({"stage4MaxSteps": 17}, 17)]:
            with self.subTest(override=override), \
                    mock.patch.object(p, '_refitPairwiseCandidates',
                                      wraps=p._refitPairwiseCandidates) as refits, \
                    mock.patch.object(p, '_priorityMerge', wraps=p._priorityMerge) as priority:
                p.NGramPOMMSearch(exampleSequences(), samplingBackend='c',
                                     samplingSeed=1, nSample=1000, bwMaxSteps=83,
                                     **override)
                self.assertTrue(refits.called)
                self.assertEqual({c.kwargs['maxSteps'] for c in refits.call_args_list},
                                 {expected})
                self.assertTrue(priority.called)
                self.assertEqual({c.args[9] for c in priority.call_args_list}, {expected})

    def test_stage4_limit_validation(self):
        for limit in [0, -1, 1.5, True, 2**31]:
            with self.subTest(limit=limit), self.assertRaisesRegex(ValueError, 'stage4MaxSteps'):
                p.NGramPOMMSearch([], stage4MaxSteps=limit)

    def test_checkpoint_stage4_limit(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'test.inter.dat'
            p.saveIntermediateData(1, 1, [], None, [], 0., [], 0., [], [], [], path,
                                      nullSampler='exact')
            p._checkCheckpointSampler(path, 'exact', 500)
            with self.assertRaisesRegex(ValueError, 'stage4MaxSteps'):
                p._checkCheckpointSampler(path, 'exact', 1000)
