import unittest

import numpy as np

from mapgen.events_v7 import (ACTIONS, DOWN, GAP, MIRROR, ROW_GAP, SKIP, STOP, UP, edit_region,
                              encode, history, limits, sequence)
from mapgen.split_v7 import acoustic_pairs
from mapgen.timing_v7 import TICKS, clock_grid, infer_timing, timing_errors, timing_labels


class EventTests(unittest.TestCase):
    def setUp(self):
        self.grid, _ = clock_grid([[0, 500., 4]], 10000)
        self.bounds = limits(self.grid, 10000)

    def test_explicit_releases(self):
        notes = [(50, 0, 1000), (50, 2, 1234), (998, 1, -1), (1020, 0, -1), (3950, 2, -1)]
        e = encode(notes, self.grid, 10000)
        out = e.notes()
        self.assertEqual(MIRROR[MIRROR].tolist(), list(range(256)))
        self.assertEqual(e.mirror().mirror().notes(), out)
        self.assertEqual(out[1][2], 1234)
        self.assertGreaterEqual(out[3][0] - out[0][2], GAP)
        self.assertTrue((np.diff(e.ms) >= ROW_GAP).all())
        seq = sequence(e, *self.bounds)
        self.assertEqual(seq[-1, 1], STOP)
        self.assertIn(SKIP, seq[:, 1])
        prev, down, ready, last = history(seq, self.bounds[0])
        self.assertFalse(down[-1].any())
        self.assertFalse(((ACTIONS[seq[:, 2]] != 0) & (seq[:, 3:4] < ready)).any())
        self.assertTrue((ACTIONS[e.tokens] == UP).any())
        self.assertTrue((ACTIONS[e.tokens] == DOWN).any())

    def test_boundary_holds(self):
        notes = [(10, 0, 1120), (1130, 2, -1), (1200, 3, 2240), (1900, 1, -1), (2010, 2, -1)]
        fixed, inside, a, b, ready = edit_region(notes, self.grid, 10000, 2*TICKS, 4*TICKS)
        self.assertEqual(fixed, [notes[0], notes[2], notes[4]])
        self.assertEqual(inside, [notes[1], notes[3]])
        self.assertEqual(ready[0], 1120 + GAP)
        self.assertLess(ready[3], 1200)
        self.assertLessEqual(self.grid[b-1], 2010 - GAP)

    def test_instant_chord_and_release(self):
        notes = [(60, 2, 422), (422, 1, 680), (422, 3, -1)]
        e = encode(notes, self.grid, 10000)
        self.assertEqual(e.notes(), notes)
        self.assertEqual(ACTIONS[e.tokens[1]].tolist(), [0, DOWN, UP, 1])

    def test_training_rating_matches_projected_notes(self):
        from mapgen.prepare_v7 import chart_metadata
        from mapgen.rating_v7 import rating_profile
        notes = sorted([(100+i*250, i%4, -1) for i in range(32)] +
                       [(110+i*250, (i+1)%4, -1) for i in range(32)])
        events = encode(notes, self.grid, 10000)
        seq = sequence(events, *self.bounds)
        original = rating_profile(notes)[0]
        row = chart_metadata(dict(q=original), seq, np.ones(12), len(self.grid)//TICKS)
        self.assertEqual(row["q"], original)
        self.assertEqual(row["target_q"], rating_profile(events.notes())[0])
        self.assertGreater(abs(original-row["target_q"]), .1)

    def test_long_context(self):
        duration = 710000
        clock, _ = clock_grid([[581, 300, 4]], duration)
        notes = [(100 + 80*i, i%4, -1) for i in range(8300)]
        events = encode(notes, clock, duration)
        self.assertEqual(events.notes(), notes)
        self.assertGreater(len(sequence(events, *limits(clock, duration))), 8192)

    def test_timing(self):
        p = [[175., 300., 4.]]
        a = timing_labels(12000, p)
        flux = np.zeros(24000, np.float32)
        flux[35::60] = 1.
        frame_times = np.arange(6000)*20.
        prior = np.column_stack([np.exp(-.5*((((frame_times-187.+period/2)%period)-period/2)/18)**2)
                                 for period in (300.,1200.)])
        est, info = infer_timing(flux, a, prior)
        self.assertLess(abs(info["bpm"] - 200), .006)
        self.assertLess(timing_errors(est, p, 120000)["phase_ms"], 2)

    def test_change_between_two_stable_tempos(self):
        ref = [[80., 500., 4], [40080., 400., 4]]
        labels = timing_labels(9000, ref)
        labels[:, 5] = .14
        clock, meta = infer_timing(labels[:, 0].repeat(2), labels, labels[::2, :2])
        self.assertGreater(meta["segments"], 1)
        self.assertLessEqual(meta["segments"], 8)
        self.assertLess(abs(clock[0, 1]-500), 2)
        self.assertLess(abs(clock[-1, 1]-400), 2)
        self.assertGreater(timing_errors(clock, ref, 90000)["within_20ms"], .94)

    def test_dotted_pulse_is_not_a_tempo_change(self):
        from mapgen.timing_v7 import phase_stability
        prior = np.zeros(4200)
        prior[20:2100:20] = 1.
        prior[2100::30] = 1.
        lock, gain = phase_stability(prior, 400)
        self.assertAlmostEqual(lock, 1.)
        self.assertAlmostEqual(gain, 0.)

    def test_shifted_fingerprint(self):
        rng = np.random.default_rng(42)
        fp = rng.integers(0, 2**32, 800, dtype=np.uint32)
        edit = fp[117:700].copy()
        edit[::2] ^= 12
        self.assertEqual(list(acoustic_pairs([fp, edit, fp[::-1]])), [(0, 1, -117)])


class ReplayTests(unittest.TestCase):
    def test_quaver_frames(self):
        import lzma
        from pathlib import Path
        import tempfile
        from mapgen.replays_v7 import read_edges
        header = b"\x050.0.3\x03abc\x00\x00\x00" + bytes(68)
        events = b"-10000|0,121|4,121|4,254|6,312|2,366|0,441|1,"
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"test.qr"
            p.write_bytes(header + lzma.compress(events, format=lzma.FORMAT_ALONE))
            edges, end = read_edges(p, "abc")
        self.assertEqual(edges, [[441], [254], [121], []])
        self.assertEqual(end, 441)


class DecoderTests(unittest.TestCase):
    def test_large_artwork_preserves_gapless_timing(self):
        import io
        from mutagen.id3 import APIC, COMM, ID3
        from mapgen.decode_v7 import audio_payload

        audio = bytes.fromhex("ff fb e4 64") + bytes(512)
        output = io.BytesIO(audio)
        tag = ID3()
        tag.add(APIC(mime="image/jpeg", data=bytes(1 << 21)))
        tag.add(COMM(lang="eng", desc="iTunSMPB", text=" 00000000 00000210"))
        tag.save(output, v2_version=3)
        clean = audio_payload(output.getvalue())
        self.assertTrue(clean.endswith(audio))
        self.assertLess(len(clean), 4096)
        result = ID3(io.BytesIO(clean))
        self.assertFalse(result.getall("APIC"))
        self.assertEqual(result.getall("COMM")[0].text, [" 00000000 00000210"])
        self.assertEqual(audio_payload(clean), clean)

    def test_transfer_receipt_survives_consumption_and_restart(self):
        import json
        import tempfile
        from pathlib import Path
        from mapgen.features_v7 import accept_uploads

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            incoming, out = root / "batch", root / "recordings"
            incoming.mkdir()
            out.mkdir()
            (root / "q.piece").write_bytes(b"abc")
            receipt = incoming / "q.ready"
            receipt.write_text(json.dumps([["q", 3, 1]]))
            accepted = set()
            accept_uploads(incoming, out, accepted)
            self.assertEqual((incoming / "q.tar").read_bytes(), b"abc")
            self.assertTrue(receipt.is_file())
            self.assertIn(receipt, accepted)
            (out / "q.json").write_text("{}")
            (incoming / "q.tar").unlink()
            accept_uploads(incoming, out, set())
            self.assertFalse((incoming / "q.tar").exists())

    def test_wave_inside_id3(self):
        import io
        import wave
        from mapgen.decode_v7 import decode

        buf = io.BytesIO()
        with wave.open(buf, "wb") as stream:
            stream.setparams((1, 2, 44100, 0, "NONE", ""))
            stream.writeframes(np.arange(441, dtype="<i2").tobytes())
        audio = buf.getvalue()
        tag = bytes([73, 68, 51, 3, 0, 0, 0, 0, 2, 1]) + bytes(257)
        np.testing.assert_array_equal(decode(tag + audio), decode(audio))


class RhythmTests(unittest.TestCase):
    def test_audio_grid_rewards_correct_holds_once(self):
        from mapgen.metrics_v7 import GridEvidence

        clock = np.arange(100)*10
        logits = np.full((100, 5), -60., np.float32)
        logits[20, 1:3] = 60.
        logits[50, 3] = 60.
        evidence = GridEvidence(clock, logits)
        correct = evidence.score([(200, 1, 500)])
        self.assertAlmostEqual(correct["onset_match"], 1.)
        self.assertAlmostEqual(correct["hold_match"], 1.)
        self.assertAlmostEqual(correct["release_match"], 1.)
        late = evidence.score([(200, 1, 560)])
        self.assertLess(late["release_match"], .001)
        self.assertAlmostEqual(evidence.score([(185, 0, -1), (215, 1, -1)])["onset_match"], 2/3)
        self.assertEqual(evidence.score([])["release_match"], 0.)

    def test_straight_and_triplet_subdivisions(self):
        from mapgen.metrics_v7 import rhythm_stats
        grid, _ = clock_grid([[0, 480, 4]], 5000)
        t = np.array([0, 120, 240, 320, 400, 480, 640, 800, 960, 1020, 1080])
        m = rhythm_stats(t, t, grid)
        self.assertEqual(m["uncommon_snap"], 0)
        self.assertEqual(m["tight_rows"], 0)
        t = np.array([0, 120, 150, 480])
        m = rhythm_stats(t, t, grid)
        self.assertEqual(m["uncommon_snap"], .25)
        self.assertAlmostEqual(m["tight_rows"], 1/3)
        self.assertEqual(m["pace_changes"], 1.)
