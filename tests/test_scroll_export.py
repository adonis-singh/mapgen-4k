"""Check generated formats with tempo changes, independent of training checkpoints."""
import unittest

import numpy as np

from mapgen.export import ChartDiff, format_osu, format_qua
from mapgen.osu import parse_osu
from mapgen.prepare_v2 import osu_timing, parse_qua


class ScrollExportTests(unittest.TestCase):
    def test_constant_speed_across_tempo_changes(self):
        timing = np.array([[0., 500., 4.], [1000., 250., 4.], [1600., 500., 4.]])
        diff = ChartDiff("Normal", [(0, 0, -1), (700, 1, 1500), (2000, 2, -1)], 12.)
        args = ("song.mp3", "Track", "Artist", diff, timing)
        doc, notes, grid = parse_qua(format_qua(*args), human_only=False)
        self.assertTrue(doc["BPMDoesNotAffectScrollVelocity"])
        self.assertEqual(doc["InitialScrollVelocity"], 1.)
        self.assertEqual(doc["SliderVelocities"], [])
        self.assertEqual(notes, diff.notes)
        np.testing.assert_allclose(grid, timing)
        osu = format_osu(*args)
        np.testing.assert_allclose(osu_timing(osu), timing)
        self.assertEqual(parse_osu(osu).notes, diff.notes)
        # At twice the BPM the inherited speed must be halved.
        points = osu.split("[TimingPoints]\n")[1].split("\n\n")[0].splitlines()
        self.assertEqual([(float(x.split(",")[0]), float(x.split(",")[1])) for x in points],
                         [(0., 500.), (1000., 250.), (1000., -200.), (1600., 500.)])
