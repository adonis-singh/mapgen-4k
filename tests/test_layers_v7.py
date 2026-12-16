import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from mapgen.accents_v7 import Accents
from mapgen.events_v7 import DOWN, TAP, UP
from mapgen.layers_v7 import CHANNELS, STEP, TARGETS, TRIPLE_METER, layer_context, layer_features, layer_targets
from mapgen.metrics_v7 import ArticulationEvidence, LayerEvidence, phrase_pressure, rhythm_stats
from mapgen.phrases_v7 import PhrasePool, Reprises
from mapgen.timing_v7 import clock_grid
from mapgen.train_layers_v7 import LayerPlanner, Windows, objective


class ArticulationTests(unittest.TestCase):
    def setUp(self):
        self.audio = dict(fast=np.zeros((600, 80), np.int8),
                          piano=np.zeros((150, 176), np.uint8),
                          beat_prior=np.zeros((300, 2), np.float16))
        self.grid = np.arange(600) * 10.
        self.active = np.arange(601) / 100.

    def evidence(self, fixed=False):
        return ArticulationEvidence(self.audio, self.active, self.grid, fixed_timing=fixed)

    def test_sustained_pitch_and_short_notes_with_equal_energy(self):
        self.audio['piano'][25:75, 38] = 220
        held = self.evidence()
        self.audio['piano'].fill(0)
        for i in range(25, 75):
            self.audio['piano'][i, 38 + i % 4] = 220
        taps = self.evidence()
        self.assertGreater(held.guide(12)[1][100], 0)
        self.assertLess(taps.guide(12)[1][100], 0)
        note = [(1000, 0, 3000)]
        repeated = [(t, i % 4, -1) for i, t in enumerate(range(1000, 3000, 125))]
        self.assertGreater(held.score(note), held.score(repeated))
        self.assertGreater(held.score(note), taps.score(note))
        self.assertGreater(held.score(note), held.score(note + [(1000, 1, 3000)]))

    def test_rest_penalizes_both_new_presses_and_unreleased_holds(self):
        self.active = np.minimum(self.active, 2.)
        evidence = self.evidence()
        for q in (9, 18):
            self.assertLess(evidence.guide(q)[0][350], -8)
        before = [(1000, 1, 1900)]
        self.assertGreater(evidence.score(before), evidence.score(before + [(3500, 2, -1)]))
        self.assertGreater(evidence.score(before), evidence.score([(1000, 1, 4500)]))

    def test_real_attacks_without_a_beat(self):
        self.audio['fast'][110:120, :64] = 40
        rows, _ = self.evidence().guide(12)
        self.assertGreater(rows[110], rows[85])

    def test_metered_passage_or_manual_clock_preserves_existing_cues(self):
        self.audio['beat_prior'][::25, 0] = 1.
        self.audio['piano'][25:75, 38] = 230
        for evidence in (self.evidence(), self.evidence(fixed=True)):
            for guide in evidence.guide(12):
                np.testing.assert_array_equal(guide, 0.)
            self.assertEqual(evidence.score([(1000, 2, 3000)]), 0.)


class LayersTest(unittest.TestCase):
    def setUp(self):
        self.grid, self.pulse = clock_grid([[0.0, 400.0, 4.0]], 12000)

    def test_press_and_release_are_independent(self):
        seq = np.array(
            [[0, 0, DOWN, 0], [STEP, 0, TAP * 4, 100], [2 * STEP, 0, UP, 200], [4 * STEP, 0, TAP * 5, 400]]
        )
        labels = layer_targets(seq, self.grid)
        np.testing.assert_array_equal(
            labels[:5], [[1, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0], [1, 0, 0, 1]]
        )

    def test_accent_inside_hold_needs_a_press(self):
        n = len(self.grid[::STEP])
        features = np.zeros((n, CHANNELS), np.int8)
        logits = np.full((n, TARGETS), -7.0, np.float32)
        logits[[0, 2, 4], 0] = 7.0
        features[[2, 4], 10] = 84
        evidence = LayerEvidence(self.grid, features, logits, 12000)
        held = [(0, 0, 400)]
        covered = held + [(200, 1, -1), (400, 2, -1)]
        sparse, risk = evidence.match(held)
        full, revised = evidence.match(covered)
        self.assertAlmostEqual(sparse["secondary_coverage"], 0.0)
        self.assertAlmostEqual(full["secondary_coverage"], 1.0)
        self.assertLess(revised.max(), risk.max())
        doubled, _ = evidence.match(covered + [(400, 3, -1)])
        self.assertEqual(full["secondary_coverage"], doubled["secondary_coverage"])
        bias = evidence.guide(self.grid)
        self.assertGreater(bias[2 * STEP], bias[0])
        self.assertEqual(bias[STEP + 1], 0.0)

    def test_dense_transition_and_silence(self):
        steady = np.arange(0, 12000, 150)
        rise = np.r_[np.arange(0, 6000, 300), np.arange(6000, 12000, 80)]

        def assess(t, active):
            return phrase_pressure(t, np.ones_like(t), np.array([6000]), active)[0]

        live = np.arange(1201) * 0.01
        self.assertEqual(0, assess(steady, live))
        self.assertGreater(assess(rise, live), 5.0)
        self.assertEqual(0, assess(rise, np.maximum(0.0, live - 6.0)))
        fast = np.array([100, 175, 250, 400, 475, 550, 625, 800])
        stats = rhythm_stats(fast, fast, self.grid)
        self.assertEqual(stats["rapid_run"], 3)
        self.assertAlmostEqual(stats["rapid_fraction"], 5 / 7)

    def test_instrument_features_and_training(self):
        fast = np.zeros((1200, 80), np.int8)
        fast[100, 65 + 4 * 3] = 72
        values = layer_features(
            fast,
            np.zeros((300, 204), np.int8),
            np.zeros((300, 176), np.uint8),
            np.zeros((1200, 2)),
            self.grid,
            self.pulse,
        )
        self.assertEqual(values.shape, (120, CHANNELS))
        self.assertEqual(values[10, 26], 72)
        self.assertEqual(values[10, 2], 0)
        ctx = layer_context(12, 7, 0.1, 0.3)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = np.column_stack((values, np.zeros((120, TARGETS), np.int8)))
            data.tofile(root / "train.bin")
            np.save(root / "train.npy", np.array([[0, 60, *ctx], [60, 60, *ctx]]))
            rows = Windows(root, "train", "cpu", width=64)
            x, c, v, y = next(rows.batches(2, False))
            self.assertEqual(v.sum().item(), 120)
            model = LayerPlanner(16)
            loss = objective(model(x, c, v), y, v)
            loss.backward()
            self.assertTrue(torch.isfinite(model.project.weight.grad).all())

    def test_phrase_switch_cannot_cut_a_hold_or_make_a_jack(self):
        # The second section begins just before the 6400ms downbeat.
        continuous = [(t, (t // 200) % 4, -1) for t in range(0, 12000, 200)]
        hold = [(4000, 0, 6800), (7000, 1, -1)]
        close = [(6300, 0, -1), (6500, 1, -1)]
        good = [(5400, 3, -1), (6800, 1, -1)]
        recall = Reprises(self.grid, np.full(30, -1), np.zeros(30), 12000)
        pool = PhrasePool([continuous, hold, close, good], self.grid, np.arange(0, 30, 4), 12000, recall)
        (edge,) = pool.edges
        self.assertTrue(np.all(np.isfinite(np.diag(edge))))
        self.assertTrue(np.isinf(edge[1, 0]) and np.isinf(edge[0, 1]))
        self.assertTrue(np.isinf(edge[2, 0]))
        self.assertTrue(np.isfinite(edge[3, 0]))

    def test_selected_phrases_only_use_complete_sampled_events(self):
        clock, _ = clock_grid([[0.0, 400.0, 4.0]], 25600)
        bars = np.arange(0, 64, 4)
        fast = [(t, (t // 150) % 4, -1) for t in range(0, 25600, 150)]
        slow = [(t, 3, -1) for t in range(0, 25600, 800)]
        first = [n for n in fast if n[0] < 12800] + [n for n in slow if n[0] >= 12800]
        second = [n for n in slow if n[0] < 12800] + [n for n in fast if n[0] >= 12800]
        n = len(clock[::STEP])
        evidence = LayerEvidence(clock, np.zeros((n, CHANNELS)), np.ones((n, TARGETS)), 25600)
        recall = Reprises(clock, np.arange(64) - 32, np.ones(64), 25600)
        self.assertGreater(recall.score(slow), recall.score(first))
        pool = PhrasePool([first, second], clock, bars, 25600, recall)
        accents = Accents(np.zeros((2560, 6)), np.zeros((2560, 56)))
        trials = list(pool.proposals(12, evidence, [6.8, 1.4, 0.1, 1.0, 0.05, 0.3], accents))
        self.assertTrue(trials)
        for chart in trials:
            for left, right in zip(pool.bounds[:-1], pool.bounds[1:]):
                block = lambda notes: [x for x in notes if left <= x[0] < right]
                self.assertIn(block(chart), [block(first), block(second)])

    def test_percussion_can_continue_after_the_lead_stops(self):
        n = len(self.grid[::STEP])
        features = np.zeros((n, CHANNELS), np.int8)
        features[[1, 32, 48, 64], :3] = [12, 36, 32]
        logits = np.full((n, TARGETS), -7.0, np.float32)
        evidence = LayerEvidence(self.grid, features, logits, 12000)
        self.assertFalse(evidence.exposed[1])
        self.assertEqual(evidence.exposed.sum(), 3)
        self.assertEqual(evidence.match([(3200, 0, -1), (4800, 2, -1)])[0]["missed_pulses"], 1.0)

    def test_partial_beats_do_not_create_extra_phrases(self):
        clock, pulse = clock_grid([[125., 400., 4.]], 8131)
        recall = np.arange(len(pulse))-8
        repeats = Reprises(clock, recall, np.ones(len(pulse)), 8131)
        self.assertTrue(np.all(clock[repeats.earlier] >= 0))
        self.assertTrue(np.all(clock[repeats.later] <= 8131))
        self.assertGreater(len(repeats.later), 0)

    def test_three_beat_bar_recurs_after_twelve_sixteenths(self):
        n = len(self.grid[::STEP])
        features = np.zeros((n, CHANNELS), np.int8)
        features[:, TRIPLE_METER] = 24
        features[[0, 12, 24], :3] = [12, 36, 32]
        evidence = LayerEvidence(self.grid, features, np.full((n, TARGETS), -7., np.float32), 12000)
        self.assertEqual(evidence.exposed.sum(), 3)
