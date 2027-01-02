"""Checkpoint cadence, compatibility and failure safety."""
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import POMM as p
from test_pomm_refit import exampleSequences


class H2Tests(unittest.TestCase):
    def test_atomic_write_failure_preserves_previous_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'search.inter.dat'
            args = [None] * 11 + [path]
            p.saveIntermediateData(*args, mergeStep=.9)
            before = path.read_bytes()

            def interrupt(data, out):
                out.write(b'incomplete')
                out.flush()
                self.assertEqual(path.read_bytes(), before)
                raise KeyboardInterrupt

            with mock.patch.object(p.pickle, 'dump', interrupt), self.assertRaises(KeyboardInterrupt):
                p.saveIntermediateData(*args, mergeStep=.5)
            with mock.patch.object(p.os, 'replace', side_effect=OSError), self.assertRaises(OSError):
                p.saveIntermediateData(*args, mergeStep=.5)
            self.assertEqual(list(path.parent.iterdir()), [path])
            self.assertEqual(path.read_bytes(), before)
            p.saveIntermediateData(*args, mergeStep=.5)
            self.assertEqual(p._readMergeStep(path), .5)

    def test_boundaries_and_periodic_writes(self):
        data = exampleSequences()
        for timed in (False, True):
            with self.subTest(timed=timed), tempfile.TemporaryDirectory() as folder:
                name = str(Path(folder) / 'search')
                path = Path(name + '.inter.dat')
                events = []
                clock = mock.Mock(wraps=p.time)
                clock.monotonic.return_value = 0.
                save = p.saveIntermediateData

                def record(*args, **kwargs):
                    save(*args, **kwargs)
                    state = pickle.loads(path.read_bytes())
                    events.append((clock.monotonic(), state['mergeStep'], state['pairwise_complete']))

                times = iter([599., 600., 1199., 1200.])

                def sample(*args, **kwargs):
                    if not events or events[-1][1] is None:
                        return .99, np.zeros(1000), 0.
                    if timed:
                        clock.monotonic.return_value = next(times, 1200.)
                    return 0., np.zeros(1000), 0.

                with mock.patch.object(p, 'time', clock), \
                        mock.patch.object(p, 'saveIntermediateData', record), \
                        mock.patch.object(p, 'getPVSampledSeqsPOMM', sample):
                    p.NGramPOMMSearch(data, fnSave=name, ngramStart=5, nSample=1000,
                                      samplingBackend='c', bwBackend='c', samplingSeed=1, bwSeed=1)
                t = 1200 if timed else 0
                expected = [(0, None, False), (0, .9, False)]
                if timed:
                    expected += [(600, .9, False), (1200, .9, False)]
                expected += [(t, .5, False), (t, .2, False), (t, .01, False), (t, .01, True)]
                self.assertEqual(events, expected)
                self.assertFalse(path.exists())
