import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from mapgen.analysis_v7 import PLAN, STYLE, phrase_similarity
from mapgen.data_v7 import aligned_audio, collate
from mapgen.evaluate_release import alignment, selection
from mapgen.events_v7 import GRID_POS_WEIGHTS
from mapgen.generate_v7 import articulation_cues
from mapgen.layers_v7 import STEP
from mapgen.listener import Listener, SUB
from mapgen.storage_v7 import audio_bytes, unpack_features
from mapgen.timing_v7 import clock_grid
from mapgen.train_listener import Forecast


def recording(n):
    rng = np.random.default_rng(n)
    fast = rng.integers(-96, 96, (n, 80), dtype=np.int8)
    mid = rng.integers(-96, 96, ((n+3)//4, 204), dtype=np.int8)
    piano = rng.integers(0, 256, (n//4, 176), dtype=np.uint8)
    flux = rng.random(2*n - 1).astype(np.float16)
    grid, pulse = clock_grid([[85, 480, 4]], (n-1)*10)
    return dict(aligned_audio(fast, mid, piano, flux), grid=grid, pulse=pulse,
                nframe=np.int32(n), nbeat=np.int32(len(pulse)))


class ListenerTests(unittest.TestCase):
    def test_articulation_compares_each_attack_to_the_song(self):
        joint = torch.tensor([[[.8, .01], [.8, .50], [.8, .01]]])
        instruments = torch.logit(joint)
        grid = torch.zeros(1, 3*STEP, 5)
        grid[:, ::STEP, 1:3] = instruments + torch.tensor(GRID_POS_WEIGHTS[1:3]).log()
        jumps = np.tile(np.array([[.4, .9]], np.float32), (3, 1))
        cues = articulation_cues(grid, instruments, jumps, 1.)
        self.assertLess(float(cues[0, 0, 0]), 0.)
        self.assertGreater(float(cues[0, STEP, 0]), 0.)
        self.assertTrue((cues[:, 1:STEP] == 0).all())
        outside = articulation_cues(grid, instruments, jumps, 0.)
        self.assertTrue((outside[..., 3] == 0).all())
        self.assertGreater(float(outside[0, STEP, 2]), 0.)
        torch.testing.assert_close(outside, articulation_cues(grid, -instruments, jumps, 0.))
        uniform = instruments[:, :1].expand_as(instruments)
        grid[:, ::STEP, 1:3] = uniform + torch.tensor(GRID_POS_WEIGHTS[1:3]).log()
        self.assertLess(float(articulation_cues(grid, uniform, jumps, 1.)[..., 0].abs().max()), 1e-5)

    def test_phrase_match_checks_rhythm_under_the_same_chord(self):
        grid, _ = clock_grid([[0, 400., 4]], 4800)
        fast = np.zeros((480, 80), np.int8)
        # All three bars share a pitch and an energy level. Only the middle
        # bar shifts each attack by half a beat.
        for start in (0, 180, 320):
            for i in range(4):
                fast[start+40*i:start+40*i+4, :64] = 60
                fast[start+40*i:start+40*i+4, 69] = 48
        piano = np.zeros((120, 176), np.uint8)
        piano[:, 40] = 250
        scores = phrase_similarity(grid, fast, np.zeros((120, 204), np.int8), piano)
        self.assertGreater(scores[0, 2], scores[0, 1])

    def test_feature_shard_has_only_two_measured_arrays(self):
        items = [recording(n) for n in (996, 1001, 2003)]
        data = b"".join(x[k].tobytes() for x in items for k in ("fast", "mid"))
        pos = 0
        for item in items:
            n = len(item["fast"])
            fast, mid = unpack_features(data, pos, n)
            np.testing.assert_array_equal(fast, item["fast"])
            np.testing.assert_array_equal(mid, item["mid"])
            self.assertEqual(len(item["piano"]), len(mid))
            self.assertEqual(item["flux"].shape, (n, 2))
            pos += audio_bytes(n)
        self.assertEqual(pos, len(data))

    @torch.no_grad()
    def test_padding_and_grid_overhang_do_not_change_song(self):
        model = Listener(32).eval()
        short = recording(1001)
        beats = int(short["nbeat"])
        local, context = model(collate([short]))
        both_local, both_context = model(collate([short, recording(2549)]))
        torch.testing.assert_close(local[0], both_local[0, :beats*SUB], atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(context[0], both_context[0, :beats], atol=2e-5, rtol=2e-5)
        self.assertEqual(torch.count_nonzero(both_local[0, beats*SUB:]), 0)
        self.assertEqual(torch.count_nonzero(both_context[0, beats:]), 0)

    def test_chart_supervision_trains_both_scales(self):
        model = Forecast(32)
        song = recording(1501)
        truth = np.zeros(len(song["grid"]), dtype=np.int16)
        truth[::48] = 5
        truth[12::48] = 2
        truth[36::48] = 3
        song.update(q=np.float32(12), style=np.zeros(len(STYLE), np.float32), truth=truth,
                    plan=np.zeros((len(song["pulse"]), len(PLAN)), np.float32))
        loss = model(collate([song]))
        self.assertTrue(torch.isfinite(loss).all())
        loss.sum().backward()
        for blocks in (model.listener.attacks, model.listener.sections):
            self.assertGreater(float(blocks[0].conv.weight.grad.norm()), 0)


class ComparisonTests(unittest.TestCase):
    def test_comparison_preserves_seeds_and_rejects_repeated_songs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "test.json"
            items = [dict(id=str(i), group=i, split="test", q=q) for i, q in enumerate((6, 12, 20, 10))]
            (root / "compiled.json").write_text(json.dumps({"records": items}))
            path.write_text(json.dumps([r["id"] for r in items]))
            self.assertEqual(selection(root, path, "test"), [(1, items[1]), (3, items[3])])
            with self.assertRaises(ValueError):
                selection(root, path, "val")
            path.write_text(json.dumps(["1", "1"]))
            with self.assertRaises(ValueError):
                selection(root, path, "test")

    def test_offset_diagnostic_does_not_change_raw_matches(self):
        timing = [[0, 500., 4]]
        audio = recording(2001)
        audio["fast"][:] = 0
        audio["flux"][:] = 0
        reference = np.array([(t, 0, -1) for t in range(500, 20000, 500)])
        hits = reference.copy()
        hits[:, 0] += 50
        audio["flux"].reshape(-1)[hits[:, 0] // 5] = 100
        audio["fast"][hits[:, 0] // 10, 69] = 60
        stats = alignment(hits, reference, timing, audio)
        self.assertEqual(stats["onset_f1"], 0)
        self.assertEqual(stats["accent_f1"], 0)
        self.assertEqual(stats["aligned_onset_f1"], 1)
        self.assertEqual(stats["aligned_accent_f1"], 1)


if __name__ == "__main__":
    unittest.main()
