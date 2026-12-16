import unittest

import numpy as np
import torch

from mapgen.data_v7 import collate, generation_input
from mapgen.events_v7 import ACTIONS, CHORD, DOWN, FAR, GAP, UP
from mapgen.models_v7 import CONFIGS, MapPolicy
from mapgen.policy_v7 import Grammar, Sampling, selected
from mapgen.rating_v6 import quaver_4k_rating
from mapgen.rating_v7 import rating_profile
from mapgen.train_layers_v7 import LayerPlanner
from mapgen.accents_v7 import AcousticClock
from mapgen.sample_v7 import Sampler, events_from_rollout, repeat_batch


def synthetic(n=2400):
    rng = np.random.default_rng(7)

    def z(k, d):
        return rng.integers(-35, 36, (k, d), dtype=np.int8)

    return dict(fast=z(n, 80), mid=z(n//4, 204),
                piano=z(n//4, 176).clip(0).astype(np.uint8),
                flux=np.abs(z(n, 2).astype(np.float16)) / 10)


class TestPolicy(unittest.TestCase):
    def test_terminal_hold(self):
        gram = Grammar()
        allowed = gram.action_mask(torch.tensor([99.]), torch.tensor([[True, False, False, False]]),
                                   torch.tensor([[95., 100., 0., 0.]]), torch.tensor([100.]), torch.tensor([1]))
        mask = allowed[0].numpy()
        self.assertTrue(mask.any())
        self.assertTrue((ACTIONS[mask, 0] == UP).all())
        self.assertFalse((ACTIONS[mask, 1] > 0).any())
        self.assertFalse((ACTIONS[mask] == DOWN).any())
        self.assertTrue((CHORD[mask] <= 1).all())

    def test_rapid_finger_cost_preserves_legal_alternatives(self):
        gram = Grammar()
        raw = torch.zeros(4, 256)
        times = torch.tensor([102., 115., 119., 120.])
        down = torch.zeros(4, 4, dtype=torch.bool)
        ready = torch.tensor([[24., -FAR, -FAR, -FAR]]).repeat(4, 1)
        logp = gram.tokens(raw, times, down, ready, torch.full((4,), 900.),
                           torch.full((4,), 2), torch.ones(4), Sampling(repeat_cost=1.7))
        torch.testing.assert_close(logp[:, 4] - logp[:, 1], torch.tensor([1.7, 1.7, 1.7, 0.]))
        self.assertGreater(float(logp[0, 1].exp()), 0.)

    def test_rhythm_temperature_only_changes_event_spacing(self):
        gram = Grammar()
        raw = torch.zeros(1, 1, 194)
        raw[..., 0] = 1.
        clock = torch.arange(900).float()[None] * 10
        down = torch.zeros(1, 1, 4, dtype=torch.bool)
        ready = torch.full((1, 1, 4), -FAR)
        params = Sampling(rhythm_temperature=.8)
        logp = gram.deltas(raw, torch.zeros_like(clock), clock, torch.tensor([[-1]]),
                           down, ready, torch.full((1, 1), -FAR), torch.tensor([[800]]), params)
        self.assertAlmostEqual(float(logp[..., 0] - logp[..., 1]), 1.25, places=5)
        inputs = (torch.randn(1, 1, 256), torch.tensor([[100.]]), down, ready,
                  torch.tensor([[900.]]), torch.tensor([[2]]), torch.ones(1, 1))
        torch.testing.assert_close(gram.tokens(*inputs, params), gram.tokens(*inputs, Sampling()))

    def test_probability_accounting(self):
        torch.manual_seed(77)
        model = MapPolicy(CONFIGS["test"]).eval()
        params = Sampling(.91, .04, .6, .3, -.2, repeat_cost=1.7, rhythm_temperature=.8,
                          rapid_cost=1., articulation=.28)
        b = collate([generation_input(synthetic(), np.array([[28., 400., 4.]]), 12, cap=2)])
        sampler = Sampler(model, 3, 80, 320, params)
        with torch.no_grad():
            mem = model.condition(b, model.encode(b))
            mem["articulation"] = torch.randn(1, mem["row"].size(1), 4)
            z = sampler.sample(b, mem, 4321)
            ld, la = model.replay(z, repeat_batch(mem, 3), z["true_clock"], params)
            lp = torch.stack([selected(ld, z["seq"][..., 1]), selected(la, z["seq"][..., 2])], -1)
            torch.testing.assert_close(lp[z["target"]], z["logp"][z["target"]], atol=2e-5, rtol=2e-5)
            z2 = sampler.sample(b, mem, 4321)
            self.assertTrue(torch.equal(z["seq"], z2["seq"]))
        for chart in events_from_rollout(z):
            self.assertTrue((CHORD[chart.tokens] <= 2).all())
            self.assertTrue(len(chart.notes()) > 0)
            last_release = [-FAR]*4
            for t, lane, end in chart.notes():
                self.assertGreaterEqual(t-last_release[lane], GAP)
                if end > t:
                    self.assertGreaterEqual(end-t, GAP)
                    last_release[lane] = end

    def test_music_reward_cannot_win_by_lowering_every_rating(self):
        from mapgen.grpo_v7 import song_advantages

        actual = torch.linspace(8., 11., 16)
        # Even a quality score completely explained by low difficulty cannot
        # teach the model to move away from the requested rating.
        below = song_advantages(-actual, actual, 12.)
        above = song_advantages(actual, actual, 7.)
        self.assertTrue((below.diff() > 0).all())
        self.assertTrue((above.diff() < 0).all())
        tied = torch.full((4,), 12.)
        advantage = song_advantages(torch.tensor([0., 1., 2., 3.]), tied, 12.)
        self.assertTrue((advantage.diff() > 0).all())
        self.assertTrue(torch.isfinite(advantage).all())

    def test_benchmark_penalizes_opposite_errors_across_bands(self):
        from mapgen.evaluate_v7 import aggregate

        def row(requested, actual):
            return dict(success=True, score=4., requested=requested, rating=actual,
                        onset_f1=.8, release_f1=.1, start_f1=.2, lane_f1=.4,
                        rating_error=abs(actual-requested), peak_above_q=3., p90_above_q=1.,
                        coverage=.98, hole_seconds=0., illegal=0., close_rows=0., phase_ms=5.,
                        drift_ms_120s=2., within_20ms=.9, diversity=0.)

        biased = aggregate([row(7., 9.), row(12., 12.), row(19., 17.)])
        self.assertAlmostEqual(biased["rating_bias"], 0.)
        self.assertAlmostEqual(biased["mean_band_bias"], 4/3)
        self.assertLess(biased["score"], 4.)
        balanced = aggregate([row(10., 11.), row(16., 15.)])
        self.assertAlmostEqual(balanced["score"], 4.)

    def test_local_rewards_conserve_song_advantages(self):
        from mapgen.grpo_v7 import distribute_credit

        song = torch.tensor([.75, -.25])
        local = torch.tensor([[.1, 1., .2], [-.2, .5, 25.]])
        valid = torch.tensor([[True, True, True], [True, True, False]])
        credit = distribute_credit(song, local, valid)
        torch.testing.assert_close(credit.sum(1)/valid.sum(1), .73*song)
        self.assertEqual(float(credit[1, 2]), 0.)
        self.assertGreater(float(credit[0, 1]), float(credit[0, 2]))

    def test_qss(self):
        notes = [(50+t*123, t%4, 50+t*123+135 if t%5==1 else -1) for t in range(310)]
        notes += [(50+t*123, (t+1)%4, -1) for t in range(0, 310, 4)]
        q, times, scores = rating_profile(notes)
        self.assertAlmostEqual(q, quaver_4k_rating(notes), places=9)
        from mapgen.metrics_v7 import audio_evidence, measure
        from mapgen.timing_v7 import clock_grid
        clock, _ = clock_grid([[0., 400., 4.]], 40000)
        metrics = measure(sorted(notes), audio_evidence(synthetic(4000)), clock)
        self.assertAlmostEqual(metrics["final15s"], scores[-1])
        self.assertAlmostEqual(metrics["last30s_peak"], scores[times >= times[-1]-15000].max())
        for t, actual in zip(times, scores):
            sl = [(int(x-t), l, int(min(y-t, 15000)) if y>x else -1)
                  for x, l, y in notes if t <= x < t+15000]
            self.assertAlmostEqual(actual, quaver_4k_rating(sl, short_map_adj=False), places=9)


class IntegrationTests(unittest.TestCase):
    def test_replay_budget_preserves_complete_trajectories(self):
        from mapgen.grpo_v7 import replay_width
        self.assertEqual(replay_width(500, 12288, 8), 8)
        self.assertEqual(replay_width(2410, 12288, 8), 5)
        self.assertEqual(replay_width(7200, 12288, 8), 1)
        with self.assertRaises(ValueError):
            replay_width(9000, 8192, 8)

    def test_group_update_preserves_reference_and_audio_encoder(self):
        from mapgen.critic_v7 import Critic
        from mapgen.grpo_v7 import (actor_parameters, actor_state, frozen_reference,
                                    restore_actor, rewards, update)
        from mapgen.preferences_v7 import FEATURES

        torch.manual_seed(712)
        actor = MapPolicy(CONFIGS["test"]).eval()
        optimizer = torch.optim.AdamW(actor_parameters(actor), lr=1e-5)
        reference = frozen_reference(actor)
        self.assertIs(actor.encoder[0].qkv.weight, reference.encoder[0].qkv.weight)
        self.assertIsNot(actor.jump.weight, reference.jump.weight)
        self.assertTrue(actor.jump.weight.requires_grad)
        self.assertFalse(any(p.requires_grad for p in reference.parameters()))
        params = Sampling(.94, .02, repeat_cost=1.7)
        audio = synthetic(1600)
        batch = collate([generation_input(audio, [[0., 400., 4.]], 12., cap=2)])
        runner = Sampler(actor, 3, 64, 256, params)
        with torch.no_grad():
            memory = actor.condition(batch, actor.encode(batch))
            sample = runner.sample(batch, memory, 11)
            advantages, info = rewards(actor, Critic().eval(), batch, memory, sample, audio,
                                       dict(weights=[0.] * len(FEATURES)), 12.)
        self.assertTrue(np.isfinite(list(info.values())).all())
        self.assertTrue((advantages[~sample["target"]] == 0).all())
        reference_jump = reference.jump.weight.clone()
        result = update(actor, reference, optimizer, memory, sample, advantages,
                        params, microbatch=2, updates=2)
        self.assertLess(result["replay_error"], 2e-5)
        self.assertTrue(np.isfinite(list(result.values())).all())
        self.assertFalse(torch.equal(actor.jump.weight, reference_jump))
        self.assertTrue(torch.equal(reference.jump.weight, reference_jump))
        self.assertTrue(torch.equal(actor.encoder[0].qkv.weight, reference.encoder[0].qkv.weight))
        self.assertFalse(actor.training)
        resumed = MapPolicy(CONFIGS["test"])
        resumed.load_state_dict(reference.state_dict())
        restore_actor(resumed, actor_state(actor))
        for name, value in actor.state_dict().items():
            self.assertTrue(torch.equal(value, resumed.state_dict()[name]))

    def test_masked_regeneration(self):
        from mapgen.generate_v7 import Generator
        from mapgen.critic_v7 import Critic
        from mapgen.preferences_v7 import FEATURES
        torch.manual_seed(19)
        generator = Generator(MapPolicy(CONFIGS["test"]), Critic(),
                              dict(weights=[0.]*len(FEATURES), references=[([12.],[[.1]*12])]),
                              LayerPlanner(), AcousticClock(), group=2, max_events=192)
        generator.song(synthetic(), np.array([[0., 400., 4.]]))
        notes = [(t, (t//200)%2, -1) for t in range(0, 23000, 200)]
        notes += [(4400, 2, 5250), (11000, 3, 11700)]
        notes.sort()
        chart, _ = generator.generate(12, edit=(notes, 4), bars=4, alternatives=4, seed=144)
        self.assertTrue(generator.comfort)
        fixed = lambda a: [n for n in a if n[0]<4800 or n[0]>=11200 or n[2]>=11200]
        self.assertEqual(fixed(notes), fixed(chart.notes))
        self.assertNotEqual(notes, chart.notes)
        self.assertFalse(chart.metrics["illegal"])

    def test_critic_supervision(self):
        from mapgen.critic_v7 import Critic, critic_loss
        torch.manual_seed(9)
        b = collate([generation_input(synthetic(), np.array([[0.,400.,4.]]),12) for _ in range(8)])
        b["truth"] = torch.zeros_like(b["known"])
        b["truth"][:, :, ::12] = 1
        b["truth"][:, ::2, 0] += 8
        b["truth"][:, ::2, 24] += 12
        model = Critic()
        loss, hits, counts = critic_loss(model, b, torch.arange(8))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(int(counts.sum()), 0)
        self.assertTrue((hits <= counts).all())

    def test_pairwise_fit(self):
        from mapgen.preferences_v7 import FEATURES, fit
        delta = np.linspace(-1, 1, num=len(FEATURES))
        m = fit([dict(preferred=delta, rejected=-delta, difficulties=[12], styles=[np.zeros(12)])])
        self.assertEqual(m["ballots"], 1)
        self.assertGreater(delta @ m["weights"], 0)

    def test_ln_sampling_uses_annotated_channel(self):
        from mapgen.analysis_v7 import STYLE, pattern_weights
        base = dict(q=12., quality=1.)
        empty = np.zeros(len(STYLE))
        chord, hold = empty.copy(), empty.copy()
        chord[STYLE.index("chords")] = .75
        hold[STYLE.index("holds")] = .75
        a, b, c = pattern_weights([dict(base,style=z) for z in [empty, chord, hold]])
        self.assertEqual(a,b)
        self.assertGreater(c,b)


class FrozenRows(unittest.TestCase):
    def test_reserved_head_reduces_capacity_and_closes_its_lane(self):
        from mapgen.sample_v7 import Sampler
        from mapgen.events_v7 import ROW_GAP
        torch.manual_seed(7)
        model = MapPolicy(CONFIGS["test"]).eval()
        s = Sampler(model, 2, 4, max_events=192)
        b = {"first": torch.tensor([20]), "end": torch.tensor([130]),
             "grid": torch.arange(192).float().view(1,-1)*10}
        s.clock.copy_(b["grid"])
        s.cap.fill_(2)
        s._reserve(b, [(1003, 3, 1499)], 192)
        self.assertTrue((s.clock[:, 100]==1003).all())
        self.assertTrue((s.capacity[:, 100]==1).all())
        self.assertTrue((s.capacity[:, [99,101]]==0).all())
        self.assertTrue((s.deadlines[:, 0, 3] <= 1003-GAP).all())
        a = model.grammar.action_mask(s.clock[:, 100:101], s.down, s.ready.fill_(-FAR),
                                      torch.tensor([[1290.]]), s.capacity[:, 100:101],s.deadlines)
        valid = a[0,0].numpy()
        self.assertTrue((ACTIONS[valid,3]==0).all())
        self.assertTrue((CHORD[valid]<=1).all())
        self.assertTrue((s.clock[:, 100] - s.clock[:, 97] >= ROW_GAP).all())

    def test_shift_duplicate_arrangements(self):
        from mapgen.split_v7 import same_arrangement
        x = np.array([[10, 0, -1], [51, 1, 200], [220, 2, -1]])
        y = np.array([[60, 0, -1], [101, 1, 250], [271, 2, -1]])
        self.assertTrue(same_arrangement(x,y))
        y[1,2] += 12
        self.assertFalse(same_arrangement(x,y))


class MusicCoverage(unittest.TestCase):
    def test_quiet_intro_and_silence(self):
        from mapgen.metrics_v7 import audio_evidence, coverage_deadlines, measure
        audio = synthetic(3200)
        audio['fast'][:2100] = -45
        audio['fast'][:2100, 15] = 38
        audio['piano'][:525] = 0
        audio['piano'][:525, 49] = 150
        audio['flux'].fill(0)
        audio['flux'].reshape(-1)[80::60] = 10
        missing = [(21049,2,-1),(21500,1,-1),(21900,0,-1)]
        grid = np.arange(3200)*10
        m = measure(missing,audio_evidence(audio),grid)
        self.assertGreater(m['worst_hole'],19)
        self.assertGreater(m['max_active_head_gap'],19)
        horizon = coverage_deadlines(grid, audio)
        self.assertLess(horizon[0],250)
        audio['fast'][:2100] = -70
        audio['piano'][:525] = 0
        audio['flux'][:2100] = 0
        silent = coverage_deadlines(grid,audio)
        self.assertGreater(silent[0],2000)

    def test_tonal_fade_requires_transients(self):
        from mapgen.metrics_v7 import coverage_deadlines
        audio = synthetic(3200)
        audio["fast"].fill(0)
        audio["fast"][:, 0] = 50
        audio["fast"][:800] = -48
        audio["fast"][:800, 0] = -4
        audio["piano"].fill(0)
        audio["piano"][:200, 46] = 180
        audio["flux"].fill(0)
        grid = np.arange(3200)*10
        self.assertGreater(coverage_deadlines(grid, audio)[0], 780)
        audio["flux"].reshape(-1)[80:1600:80] = 2.6
        self.assertLess(coverage_deadlines(grid, audio)[0], 270)

    def test_coverage_forbids_skipping_active_opening(self):
        grammar = Grammar()
        raw = torch.zeros(1,1,194)
        raw[:,:,192] = 11.
        grid = torch.arange(900).float()[None]*10
        pos = torch.tensor([[-1]])
        down = torch.zeros(1,1,4,dtype=torch.bool)
        ready = torch.full((1,1,4),-FAR)
        last = torch.full((1,1),-FAR)
        end = torch.tensor([[800]])
        log = grammar.deltas(raw,torch.zeros_like(grid),grid,pos,down,ready,last,end,Sampling(),
                             horizon=torch.tensor([[125]]))
        self.assertEqual(log[...,126:].exp().sum(),0)
        self.assertAlmostEqual(float(log.exp().sum()),1.,places=5)

    def test_mapset_is_strictly_ordered_after_scoring(self):
        from mapgen.generate_v7 import Candidate, choose_levels
        def c(q, score):
            return Candidate([],score,dict(rating=q,holds=.1,nps=7),None,None,None)
        selections = choose_levels([10.5,12,13.5],[[c(10.3,1),c(12.1,2)],
                                  [c(10.1,3),c(12,1.9)],[c(11.9,3),c(13.45,1.9)]])
        self.assertEqual([x.metrics["rating"] for x in selections],[10.3,12,13.45])


class ReleaseTests(unittest.TestCase):
    def test_incomplete_search_groups_fail_before_sampling(self):
        from mapgen.generate_v7 import Generator

        # No GPU allocations needed to test the CUDA dispatch boundary.
        search = Generator.__new__(Generator)
        search.device = torch.device("cuda")
        search.group = 4
        for levels in ([12], [8.5, 12, 16]):
            with self.assertRaisesRegex(ValueError, "Candidate count"):
                search.mapset(levels, candidates=31)
            with self.assertRaisesRegex(ValueError, "Alternative count"):
                search.mapset(levels, alternatives=6)

    def test_mapset_reuses_only_eligible_charts_and_rescores_for_destination(self):
        from mapgen.generate_v7 import Candidate, Generator

        class Search:
            group = 2
            def _request(self, q, cap, controls, comfortable):
                self.q = q
                self.cap = 2 if q < 14 else 3

            def _rescore(self, rows):
                return [(self.q, notes) for notes in rows]

        def make(q, chord):
            return Candidate([(100, k, -1) for k in range(chord)], 1.,
                             dict(rating=q, max_chord=chord), None, None, None)

        low, high = make(15., 1), make(12., 2)
        pools = [[low], [high, make(12., 3)]]
        Generator._share(Search(), [12., 15.], pools, None, None, False)
        self.assertEqual(pools[0][1:], [(12., high.notes)])
        self.assertEqual(pools[1][2:], [(15., low.notes)])

    def test_self_contained_model_and_profile(self):
        import json
        from pathlib import Path
        import tempfile
        from mapgen.critic_v7 import Critic
        from mapgen.preferences_v7 import FEATURES
        from mapgen.analysis_v7 import STYLE
        from mapgen.release_v7 import package
        from mapgen.train_v7 import save_model
        from mapgen.generate_v7 import load_generator
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            model=MapPolicy(CONFIGS["test"]).eval()
            save_model(model, root/"actor.pt",phase="audio",step=61,score=1.,blind={"total":8})
            torch.save(dict(model=Critic().state_dict(),score=.8),root/"critic.pt")
            vote = dict(difficulties=[12.],styles=[[.22]*len(STYLE)],
                        preferred=[.1]*len(FEATURES),rejected=[0.]*len(FEATURES))
            (root/"votes.json").write_text(json.dumps([vote]))
            torch.save(dict(model=LayerPlanner().state_dict(), validation={}), root/"layers.pt")
            torch.save(dict(model=AcousticClock().state_dict(), stats={}), root/"acoustic.pt")
            package(root/"actor.pt",root/"critic.pt",root/"layers.pt",root/"acoustic.pt",
                    root/"votes.json",root/"release.pt")
            engine=load_generator(root/"release.pt","cpu",group=2)
            engine.song(synthetic(),[[0.,400.,4.]])
            engine._request(12.,2,{"holds":.12},True)
            self.assertEqual(engine.controls["holds"],.12)
            self.assertEqual(engine.sampler.params.repeat_cost, 1.7)
            self.assertEqual(engine.sampler.params.articulation, .35)
            self.assertEqual(engine.sampler.params.rhythm_temperature, .7)
            self.assertEqual(engine.sampler.params.temperature, 1.)
            engine._request(12., 2, {"jacks": .2}, True)
            self.assertEqual(engine.sampler.params.repeat_cost, 0.)
            self.assertEqual(engine.sampler.params.rhythm_temperature, .7)
            engine._request(12., 2, {}, False)
            self.assertEqual(engine.sampler.params.rhythm_temperature, 1.)
            self.assertEqual(engine.preferences["ballots"],1)
            self.assertEqual(engine.model.config,CONFIGS["test"])
            self.assertFalse(engine.model.training)
            self.assertFalse(engine.critic.training)
            self.assertFalse(engine.layers.training)
            self.assertFalse(engine.acoustic.training)
            self.assertFalse(any(p.requires_grad for p in engine.model.parameters()))
            self.assertFalse(any(p.requires_grad for p in engine.critic.parameters()))

    def test_fast_sampler_matches_reference_rollout(self):
        torch.manual_seed(91)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = MapPolicy(CONFIGS["test"]).to(device).eval()
        params = Sampling(.95, .04, .3, .2, -.1, repeat_cost=1.7, rhythm_temperature=.7,
                          rapid_cost=.8, articulation=.35)
        b = collate([generation_input(synthetic(), np.array([[28., 400., 4.]]), 12, cap=2)])
        b = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in b.items()}
        with torch.no_grad():
            mem = model.condition(b, model.encode(b))
            mem["articulation"] = torch.randn(1, mem["row"].size(1), 4, device=device)
            ref_sampler = Sampler(model, 4, 80, 320, params, compiled=False, record_replay=True)
            ref = ref_sampler.sample(b, mem, 4321)

            fast_sampler = Sampler(model, 4, 80, 320, params, compiled=(device == "cuda"),
                                   record_replay=False, dynamic_params=True)
            fast = fast_sampler.sample(b, mem, 4321, item_params=params)
            self.assertTrue(torch.equal(ref["seq"], fast["seq"]))
            self.assertTrue(torch.equal(ref["truth"], fast["truth"]))

            # Multi-seed batched rollout matches sequential sub-group rollouts bit-for-bit.
            ref_a = ref_sampler.sample(b, mem, 1111)
            ref_b = ref_sampler.sample(b, mem, 2222)
            batched_sampler = Sampler(model, 8, 80, 320, params, compiled=(device == "cuda"),
                                      record_replay=False, dynamic_params=True)
            batched = batched_sampler.sample(b, mem, [1111, 2222], item_params=params)
            batched_events = events_from_rollout(batched)
            ref_events = events_from_rollout(ref_a) + events_from_rollout(ref_b)
            self.assertEqual([e.notes() for e in batched_events], [e.notes() for e in ref_events])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Triton kernel parity test")
    def test_triton_bf16w_and_flash_decode_parity(self):
        from mapgen.kernels_v7 import bf16w_linear, bf16w_swiglu, flash_decode, rope_kv_write
        from mapgen.models_v7 import HEAD, rotate, rotary

        torch.manual_seed(123)
        device = torch.device("cuda")
        B, H, D, T = 12, 4, HEAD, 128
        w_bf16 = torch.randn(256, H * D, device=device, dtype=torch.bfloat16)
        x = torch.randn(B, H * D, device=device, dtype=torch.float32)
        res = torch.randn(B, 256, device=device, dtype=torch.float32)
        out = torch.empty(B, 256, device=device, dtype=torch.float32)
        bf16w_linear(x, w_bf16, out, res=res)
        torch.testing.assert_close(out, res + x @ w_bf16.float().T, atol=2e-4, rtol=2e-4)

        w_up = torch.randn(512, H * D, device=device, dtype=torch.bfloat16)
        sw_out = torch.empty(B, 256, device=device, dtype=torch.float32)
        bf16w_swiglu(x, w_up, sw_out)
        g, v = (x @ w_up.float().T).chunk(2, dim=-1)
        torch.testing.assert_close(sw_out, torch.nn.functional.silu(g) * v, atol=5e-4, rtol=5e-4)

        cos, sin = rotary(torch.arange(T, device=device), torch.float32)
        k_cache = torch.randn(B, H, T, D, device=device, dtype=torch.float32)
        v_cache = torch.randn(B, H, T, D, device=device, dtype=torch.float32)
        qkv = torch.randn(B, 3 * H * D, device=device, dtype=torch.float32)
        pos = torch.tensor([73], device=device, dtype=torch.long)
        q_buf = torch.empty(B, H, D, device=device, dtype=torch.float32)
        mid_o = torch.empty(B, H, 8, D, device=device, dtype=torch.float32)
        mid_lse = torch.empty(B, H, 8, device=device, dtype=torch.float32)
        attn_out = torch.empty(B, H * D, device=device, dtype=torch.float32)

        k_ref, v_ref = k_cache.clone(), v_cache.clone()
        q0, k0, v0 = qkv.view(B, 1, 3, H, D).permute(2, 0, 3, 1, 4).unbind()
        ph = (cos.index_select(0, pos), sin.index_select(0, pos))
        q0, k0 = rotate(q0, ph), rotate(k0, ph)
        k_ref.index_copy_(2, pos, k0)
        v_ref.index_copy_(2, pos, v0)
        mask = (torch.arange(T, device=device) <= pos).view(1, 1, 1, T)
        ref_o = torch.nn.functional.scaled_dot_product_attention(q0, k_ref, v_ref, attn_mask=mask)
        ref_o = ref_o.transpose(1, 2).reshape(B, H * D)

        rope_kv_write(qkv, cos.contiguous(), sin.contiguous(), k_cache, v_cache, q_buf, pos, H, D)
        flash_decode(q_buf, k_cache, v_cache, pos, mid_o, mid_lse, attn_out)
        torch.testing.assert_close(attn_out, ref_o, atol=5e-6, rtol=5e-6)
