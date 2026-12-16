import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from mapgen.arrangement import search_range, select, musical_score
from mapgen.export import parse_difficulties
from mapgen.generate_v7 import chart_diffs, Generator
from mapgen.speech import boundaries, landmarks, speech_candidate, voice_guide, voice_score


class Arrangements(unittest.TestCase):
    def test_auto_is_default_and_numbers_stay_in_order(self):
        engine = Generator.__new__(Generator)
        engine.group = 4
        with patch("mapgen.arrangement.arrange", return_value=("take", [])) as arrange:
            self.assertEqual(engine.generate(), ("take", []))
            self.assertEqual(arrange.call_args.args[1], "auto")
        self.assertEqual(parse_difficulties("auto", "14, 7.25"), [14., 7.25])
        for name in ("easy", "auto", "hard"):
            self.assertEqual(parse_difficulties(name, None), name)
        for value in ("auto,12", "9,9.0", "7,,12", "0", "nan", "inf"):
            with self.assertRaises(ValueError):
                parse_difficulties("auto", value)
        with self.assertRaisesRegex(ValueError, "numeric"):
            engine.mapset("auto", edit=([], 1))

    def test_label_and_meter_come_from_selected_take(self):
        result = SimpleNamespace(notes=[(0, 0, -1)], metrics={"rating": 3.125})
        diff, = chart_diffs("auto", [(result, [])])
        self.assertEqual((diff.name, diff.rating), ("Auto", 3.125))
        custom, = chart_diffs([12.], [(result, [])])
        self.assertEqual(custom.name, "Normal (12)")

    def test_relative_choices_follow_the_same_song(self):
        def take(q, score):
            return SimpleNamespace(metrics={"rating": q}, score=score)

        for base in (1, 15):
            takes = [take(base+i, score) for i, score in enumerate([1, 3, 5, 1, 4, 2, 0, 2])]
            takes.append(take(100, -np.inf))
            chosen = [select(takes, m)[0] for m in ("easy", "auto", "hard")]
            self.assertEqual(chosen, [takes[i] for i in [1, 2, 7]])
            self.assertIs(select([takes[0]], "auto")[0], takes[0])

    def test_same_duration_different_attack_density(self):
        evidence = SimpleNamespace(weak=np.zeros(100), quiet=np.zeros(100), sustain=np.zeros(100))
        def estimate(n):
            return search_range(SimpleNamespace(confidence=np.full(n, .8)),
                                SimpleNamespace(expected=np.ones(n)), evidence, 10000)
        sparse, dense = estimate(15), estimate(75)
        self.assertGreater(dense[0], sparse[0])
        self.assertGreater(dense[1], sparse[1])

    def test_rejects_illegal_and_unplayable_charts(self):
        for metric in (dict(illegal=1), dict(illegal=0, close_rows=1), dict(illegal=0, close_rows=0, notes=3)):
            self.assertEqual(musical_score(SimpleNamespace(metrics=metric), 0), -np.inf)


class Dialogue(unittest.TestCase):
    def test_voiced_musical_beat_stays_music(self):
        prior = np.zeros((500, 2))
        self.assertTrue(speech_candidate(prior, .9))
        self.assertFalse(speech_candidate(prior, .1))
        prior[::20, 0] = 1.
        self.assertFalse(speech_candidate(prior, .9))

    def test_ctc_blanks_do_not_start_another_word(self):
        np.testing.assert_array_equal(boundaries([0,2,2,0,3,1,1,0,4], 1), [2,16])

    def test_an_isolated_vowel_yields_one_hold(self):
        f = np.zeros((300, 80), np.int8)
        f[75:145, 76] = 80
        e = landmarks(f, np.array([80]))
        self.assertEqual(e.shape, (1,3))
        self.assertGreater(e[0,1] - e[0,0], 50)
        self.assertEqual(landmarks(f, []).shape, (0,3))
        self.assertEqual(landmarks(f*0, np.array([50])).shape, (0,3))

    def test_one_slot_per_sound_and_no_forced_rows_in_pauses(self):
        grid = np.arange(500, dtype=np.float32)*10
        cues = np.array([[10, -1, .9], [35, 91, .8], [330, -1, .6]])
        rows, art, deadline = voice_guide(grid, cues, "cpu", .86)
        self.assertEqual(torch.where(rows > -100)[0].tolist(), [10,35,91,330])
        self.assertGreater(float(art[0,35,0]), 0.)
        self.assertEqual(int(deadline[0,91]), 330)
        metric = dict(illegal=0, close_rows=0, critic_mean=0., imbalance=0., single_hand_runs=0, finger_chains=0)
        def grade(notes):
            return voice_score(SimpleNamespace(notes=notes, metrics=metric), cues, 3., .86)
        valid = [(100,0,-1), (350,1,910), (3300,3,-1)]
        self.assertTrue(np.isfinite(grade(valid)))
        self.assertEqual(grade(valid+[(2000,2,-1)]), -np.inf)
        self.assertEqual(grade([(350,0,3300)]), -np.inf)
