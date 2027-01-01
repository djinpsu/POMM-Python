import os
import unittest
from unittest import mock

import numpy as np

import POMM


class PureCBackendTests(unittest.TestCase):
    def setUp(self):
        self.states = np.array([0, -1, 1, 2], dtype=np.int32)
        self.transitions = np.array(
            [
                [0.0, 0.0, 0.6, 0.4],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.5, 0.0, 0.5],
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )

    def test_backend_selection_is_cpu_only(self):
        selected = POMM.selectPOMMBackends()
        self.assertEqual(selected["samplingBackend"], "c")
        self.assertEqual(selected["sequenceBackend"], "c")
        self.assertEqual(selected["bwBackend"], "c")
        self.assertIsNone(selected["samplingDevice"])
        self.assertIsNone(selected["sequenceDevice"])
        self.assertIsNone(selected["bwDevice"])

    def test_threaded_sampler_is_reproducible(self):
        first = POMM._sampleModifiedCompletenessThreaded(
            self.states, self.transitions, 20, 500, samplingSeed=17,
            workerCount=3,
        )
        second = POMM._sampleModifiedCompletenessThreaded(
            self.states, self.transitions, 20, 500, samplingSeed=17,
            workerCount=3,
        )
        np.testing.assert_array_equal(first, second)
        self.assertTrue(np.all((first >= 0.0) & (first <= 1.0)))

    def test_sequence_probabilities_are_enumerated_once(self):
        original = POMM._enumerateSeqProbsRawC
        with mock.patch.object(
            POMM, "_enumerateSeqProbsRawC", wraps=original
        ) as enumerate_mock:
            result = POMM._sampleModifiedCompletenessThreaded(
                self.states, self.transitions, 10, 100, samplingSeed=5,
                workerCount=4,
            )
        self.assertEqual(result.size, 100)
        self.assertEqual(enumerate_mock.call_count, 1)

    def test_worker_count_is_bounded_and_configurable(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                POMM._cSamplingWorkerCount(100),
                min(POMM.nProc, 8),
            )
        with mock.patch.dict(
            os.environ,
            {
                "POMM_SAMPLING_THREADS": "3",
                "POMM_SAMPLING_PROCESSES": "7",
            },
            clear=True,
        ):
            self.assertEqual(
                POMM._cSamplingWorkerCount(100),
                min(POMM.nProc, 3),
            )
        with mock.patch.dict(
            os.environ, {"POMM_SAMPLING_THREADS": "0"}, clear=True
        ):
            with self.assertRaisesRegex(ValueError, "must be positive"):
                POMM._cSamplingWorkerCount(100)

    def test_sampling_input_validation(self):
        with self.assertRaisesRegex(ValueError, "nSeqs must be positive"):
            POMM._sampleModifiedCompletenessThreaded(
                self.states, self.transitions, 0, 1
            )
        with self.assertRaisesRegex(ValueError, "nSample must be nonnegative"):
            POMM._sampleModifiedCompletenessThreaded(
                self.states, self.transitions, 1, -1
            )
        with self.assertRaisesRegex(ValueError, "workerCount must be positive"):
            POMM._sampleModifiedCompletenessThreaded(
                self.states, self.transitions, 1, 1, workerCount=0
            )
        self.assertEqual(
            POMM._sampleModifiedCompletenessThreaded(
                self.states, self.transitions, 1, 0
            ).size,
            0,
        )


if __name__ == "__main__":
    unittest.main()
