import unittest

import numpy as np
import torch

from mapgen.accents_v7 import AcousticClock, Accents, track, WIDTH
from mapgen.layers_v7 import layer_context
from mapgen.train_accents_v7 import offsets, targets
from mapgen.timing_v7 import clock_grid
from mapgen.events_v7 import DOWN, UP, TAP


class AcousticTest(unittest.TestCase):
    def test_alignment_requires_agreement_across_song_halves(self):
        times = np.arange(500, 30000, 500)
        strength = np.zeros(6100)
        strength[times // 5 + 4] = 15
        self.assertAlmostEqual(offsets(strength, times, times)[0], 20.0, delta=2.0)
        strength.fill(0.0)
        strength[times[:30] // 5 + 5] = 15
        strength[times[30:] // 5 - 6] = 15
        self.assertAlmostEqual(offsets(strength, times, times)[0], 0.0, delta=1.0)

    def test_release_and_musical_grid_labels(self):
        grid, _ = clock_grid([[0.0, 400.0, 4.0]], 2000)
        seq = np.array([[12, 1, DOWN, 100], [24, 1, UP, 200], [36, 1, TAP * 5, 300]])
        labels = targets(200, seq, grid)
        self.assertEqual(labels[10, 0], 127)
        self.assertEqual(labels[10, 1], 127)
        self.assertEqual(labels[20, 0], 0)
        self.assertEqual(labels[20, 2], 127)
        self.assertEqual(labels[30, 3], 127)
        self.assertEqual(labels[40, 4], 127)

    def test_missed_secondary_parts_and_double_counting(self):
        prob = np.zeros((100, 6), np.float32)
        prob[[10, 22, 38], 0] = 1.0
        x = np.zeros((100, WIDTH), np.int8)
        x[[10, 22], 21] = 90
        x[38, 17] = 100
        evidence = Accents(prob, x)
        row = evidence.score([(380, 0, -1)])
        both = evidence.score([(100, 0, 380), (220, 3, -1), (380, 2, -1)])
        self.assertGreater(both["responsive_accents"], row["responsive_accents"])
        self.assertEqual(both["acoustic_match"], 1.0)
        self.assertEqual(evidence.score([(100, 0, -1), (100, 1, -1)]), evidence.score([(100, 3, -1)]))
        missing = evidence.score([])
        self.assertEqual(missing["acoustic_match"], 0.0)

    def test_track_chunking_preserves_acoustic_predictions(self):
        rng = np.random.default_rng(873)
        model = AcousticClock(16).eval()
        x = rng.integers(-48, 49, size=(9400, WIDTH), dtype=np.int8)
        context = layer_context(12.0, 7.0, 0.1, 0.3)
        chunked = track(model, x, context)
        with torch.no_grad():
            p = model.probabilities(
                torch.from_numpy(x)[None],
                torch.tensor(context)[None],
                torch.ones(1, len(x), dtype=torch.bool),
            )[0].numpy()
        whole = Accents(p, x)
        np.testing.assert_array_equal(chunked.times, whole.times)
        np.testing.assert_allclose(chunked.confidence, whole.confidence, atol=2.0e-5)
