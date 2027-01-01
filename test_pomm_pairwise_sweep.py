import os
import tempfile
import unittest
from unittest import mock

import numpy as np

import POMM


class PairwiseSymbolSweepTests(unittest.TestCase):
    def setUp(self):
        self.S = [0, -1, 1, 1, 1, 2, 2]
        self.SnumVis = [0, 0, 10, 20, 30, 15, 25]
        self.P = np.zeros((7, 7), dtype=np.float64)
        self.P[0, 2:] = [0.20, 0.15, 0.15, 0.25, 0.25]
        self.P[2, [1, 3]] = [0.8, 0.2]
        self.P[3, [1, 2, 3]] = [0.8, 0.1, 0.1]
        self.P[4, 1] = 1.0
        self.P[5, [1, 6]] = [0.7, 0.3]
        self.P[6, [1, 5, 6]] = [0.7, 0.2, 0.1]

    @staticmethod
    def candidate(ii, jj, sm, pv):
        return {'ii': ii, 'jj': jj, 'sm': sm, 'pv': pv}

    @staticmethod
    def measured(ii, jj, sm, pv):
        """A candidate as the C sweep records it: pv plus its sampled null."""
        return {
            'ii': ii, 'jj': jj, 'sm': sm, 'pv': pv,
            'PBs': np.array([0.1, 0.2]), 'PbT': 0.15,
        }

    def commit(self, ranked, S=None, P=None, SnumVis=None, replay=None):
        return POMM._commitBestPairwiseMerge(
            self.S if S is None else S,
            self.P if P is None else P,
            self.SnumVis if SnumVis is None else SnumVis,
            ranked, 0.0, replay=replay,
        )

    def test_ranks_only_acceptable_pairs_best_first(self):
        ranked = POMM._rankAcceptablePairwiseCandidates(
            [
                self.candidate(2, 3, 1, 0.7),
                self.candidate(2, 4, 1, 0.9),
                self.candidate(3, 4, 1, 0.3),
            ],
            0.5,
        )
        self.assertEqual(
            [(item['ii'], item['jj']) for item in ranked],
            [(2, 4), (2, 3)],
        )

    def test_ranking_ties_keep_generation_order(self):
        ranked = POMM._rankAcceptablePairwiseCandidates(
            [
                self.candidate(2, 3, 1, 0.8),
                self.candidate(2, 4, 1, 0.8),
                self.candidate(3, 4, 1, 0.8),
            ],
            0.5,
        )
        self.assertEqual(
            [(item['ii'], item['jj']) for item in ranked],
            [(2, 3), (2, 4), (3, 4)],
        )

    def test_all_candidates_of_a_symbol_use_the_same_frozen_model(self):
        candidates = list(
            POMM._iterFrozenPairwiseCandidates(
                self.S, self.P, self.SnumVis, [1], Pcut=0.0
            )
        )
        self.assertEqual(
            [(item['ii'], item['jj']) for item in candidates],
            [(2, 3), (2, 4), (3, 4)],
        )
        for candidate in candidates:
            visits, expected = POMM._mergeStateJJtoII(
                candidate['ii'], candidate['jj'], len(self.S),
                self.SnumVis, self.P,
            )
            np.testing.assert_allclose(
                candidate['P'], POMM.normP(expected, Pcut=0.0)
            )
            self.assertEqual(candidate['SnumVis'], visits)

    def test_merge_matches_raw_merge_then_clean(self):
        candidate = self.candidate(2, 3, 1, 0.8)
        visits, expected = POMM._mergeStateJJtoII(
            2, 3, len(self.S), self.SnumVis, self.P
        )
        expected = POMM.normP(expected, Pcut=0.0)
        expectedS, expectedP, retained = POMM.removeUnreachableStates(
            self.S, expected, returniid=True
        )
        expectedVisits = [visits[index] for index in retained]

        actualS, actualP, actualVisits = POMM._applyPairwiseMerge(
            self.S, self.P, self.SnumVis, candidate, Pcut=0.0
        )
        self.assertEqual(actualS, expectedS)
        self.assertEqual(actualVisits, expectedVisits)
        np.testing.assert_allclose(actualP, expectedP)

    def test_merge_applies_cutoff_normalization_and_removal_once(self):
        with (
            mock.patch.object(POMM, "normP", wraps=POMM.normP) as norm_mock,
            mock.patch.object(
                POMM, "removeUnreachableStates",
                wraps=POMM.removeUnreachableStates,
            ) as remove_mock,
        ):
            POMM._applyPairwiseMerge(
                self.S, self.P, self.SnumVis,
                self.candidate(2, 3, 1, 0.8), Pcut=0.125,
            )
        norm_mock.assert_called_once()
        self.assertEqual(norm_mock.call_args.kwargs["Pcut"], 0.125)
        remove_mock.assert_called_once()

    def test_commits_the_best_pair_without_resampling(self):
        ranked = [
            self.measured(2, 4, 1, 0.9),
            self.measured(2, 3, 1, 0.7),
        ]
        merged_pairs = []
        original = POMM._applyPairwiseMerge

        def record(*args, **kwargs):
            merged_pairs.append((args[3]['ii'], args[3]['jj']))
            return original(*args, **kwargs)

        with (
            mock.patch.object(
                POMM, "_applyPairwiseMerge", side_effect=record
            ),
            mock.patch.object(POMM, "getPVSampledSeqsPOMM") as sample_mock,
        ):
            accepted = self.commit(ranked)
        sample_mock.assert_not_called()
        self.assertEqual(merged_pairs, [(2, 4)])
        self.assertEqual(accepted['pv'], 0.9)
        self.assertEqual(accepted['PbT'], 0.15)
        np.testing.assert_allclose(accepted['PBs'], [0.1, 0.2])
        self.assertEqual(
            (accepted['candidate']['ii'], accepted['candidate']['jj']), (2, 4)
        )

    def test_rank_only_candidates_are_replayed_for_their_null(self):
        # A rank-only accelerator batch has no PBs/PbT to carry forward.
        ranked = [self.candidate(2, 4, 1, 0.9)]
        replayed = []

        def replay(cand):
            replayed.append((cand['ii'], cand['jj']))
            return 0.9, np.array([0.3, 0.4]), 0.35

        with mock.patch.object(POMM, "getPVSampledSeqsPOMM") as sample_mock:
            accepted = self.commit(ranked, replay=replay)
        sample_mock.assert_not_called()
        self.assertEqual(replayed, [(2, 4)])
        self.assertEqual(accepted['PbT'], 0.35)
        np.testing.assert_allclose(accepted['PBs'], [0.3, 0.4])

    def test_rank_only_candidates_without_a_replay_are_an_error(self):
        with self.assertRaises(ValueError):
            self.commit([self.candidate(2, 4, 1, 0.9)])

    def test_pv_cache_is_reused_only_for_the_model_it_was_measured_on(self):
        saved = {
            'model': POMM._modelFingerprint(self.S, self.P),
            'pvs': {(2, 3): 0.42, (2, 4): 0.11},
        }
        restored = POMM._loadPairwisePvCache(saved, self.S, self.P)
        self.assertEqual(restored, {(2, 3): 0.42, (2, 4): 0.11})

        # Any change to the model must invalidate the whole cache.
        moved = self.commit([self.measured(2, 3, 1, 0.8)])
        self.assertEqual(
            POMM._loadPairwisePvCache(saved, moved['S'], moved['P']), {}
        )
        nudged = self.P.copy()
        nudged[5, 6] += 1e-9
        self.assertEqual(
            POMM._loadPairwisePvCache(saved, self.S, nudged), {}
        )

    def test_pv_cache_survives_a_pickle_round_trip(self):
        cache = {
            'model': POMM._modelFingerprint(self.S, self.P),
            'pvs': {(2, 3): 0.42},
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = os.path.join(temp_dir, "search.inter.dat")
            POMM.saveIntermediateData(
                2, 2, self.S, self.P, self.SnumVis, 0.9,
                np.array([0.1, 0.2]), 0.15, [1, 2], [1, 2], [], checkpoint,
                pairwise_complete=False, pairwise_pvs=cache,
            )
            loaded = POMM.readIntermediateData(checkpoint)
        self.assertEqual(
            POMM._loadPairwisePvCache(loaded[12], loaded[2], loaded[3]),
            {(2, 3): 0.42},
        )

    def test_intermediate_files_without_a_pv_cache_still_load(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = os.path.join(temp_dir, "search.inter.dat")
            POMM.saveIntermediateData(
                2, 2, self.S, self.P, self.SnumVis, 0.9,
                np.array([0.1, 0.2]), 0.15, [1, 2], [1, 2], [], checkpoint,
            )
            loaded = POMM.readIntermediateData(checkpoint)
        self.assertIsNone(loaded[12])
        self.assertEqual(POMM._loadPairwisePvCache(loaded[12], self.S, self.P),
                         {})

    def test_recorded_pvs_accumulate_per_pair(self):
        scored = {}
        POMM._recordPairwisePvs(
            [self.measured(2, 3, 1, 0.7), self.measured(2, 4, 1, 0.2)], scored
        )
        POMM._recordPairwisePvs([self.measured(3, 4, 1, 0.5)], scored)
        self.assertEqual(scored, {(2, 3): 0.7, (2, 4): 0.2, (3, 4): 0.5})

    def test_next_symbol_is_swept_against_the_committed_model(self):
        # Symbol 1 commits (2, 3); symbol 2's pairs must then come from the
        # model that merge produced, not from the model frozen for the sweep.
        first = self.commit([self.measured(2, 3, 1, 0.8)])
        self.assertEqual(len(first['S']), 6)

        rebuilt = list(
            POMM._iterFrozenPairwiseCandidates(
                first['S'], first['P'], first['SnumVis'], [2], Pcut=0.0
            )
        )
        self.assertEqual(
            [(item['ii'], item['jj'], item['sm']) for item in rebuilt],
            [(4, 5, 2)],
        )

    def test_checkpoint_resume_matches_uninterrupted_continuation(self):
        first = self.commit([self.measured(2, 3, 1, 0.8)])
        rebuilt = list(
            POMM._iterFrozenPairwiseCandidates(
                first['S'], first['P'], first['SnumVis'], [2], Pcut=0.0
            )
        )
        rebuilt[0].update(
            {'pv': 0.8, 'PBs': np.array([0.1, 0.2]), 'PbT': 0.15}
        )

        uninterrupted = POMM._commitBestPairwiseMerge(
            first['S'], first['P'], first['SnumVis'], rebuilt, 0.0,
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = os.path.join(temp_dir, "search.inter.dat")
            POMM.saveIntermediateData(
                2, 2, first['S'], first['P'], first['SnumVis'],
                first['pv'], first['PBs'], first['PbT'],
                [1, 2], [1, 2], [], checkpoint, pairwise_complete=False,
            )
            loaded = POMM.readIntermediateData(checkpoint)

        resumed_candidates = list(
            POMM._iterFrozenPairwiseCandidates(
                loaded[2], loaded[3], loaded[4], [2], Pcut=0.0
            )
        )
        resumed_candidates[0].update(
            {'pv': 0.8, 'PBs': np.array([0.1, 0.2]), 'PbT': 0.15}
        )
        resumed = POMM._commitBestPairwiseMerge(
            loaded[2], loaded[3], loaded[4], resumed_candidates, 0.0,
        )

        self.assertEqual(resumed['S'], uninterrupted['S'])
        self.assertEqual(resumed['SnumVis'], uninterrupted['SnumVis'])
        np.testing.assert_allclose(resumed['P'], uninterrupted['P'])
        self.assertEqual(resumed['pv'], uninterrupted['pv'])

    def test_checkpoint_resume_preserves_committed_model(self):
        first = self.commit([self.measured(2, 3, 1, 0.8)])
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = os.path.join(temp_dir, "search.inter.dat")
            POMM.saveIntermediateData(
                2, 2, first['S'], first['P'], first['SnumVis'],
                first['pv'], first['PBs'], first['PbT'],
                [1, 2], [1, 2], [], checkpoint, pairwise_complete=False,
            )
            loaded = POMM.readIntermediateData(checkpoint)
        self.assertEqual(loaded[2], first['S'])
        self.assertEqual(loaded[4], first['SnumVis'])
        np.testing.assert_allclose(loaded[3], first['P'])
        self.assertFalse(loaded[11])   # pairwise_complete


if __name__ == "__main__":
    unittest.main()
