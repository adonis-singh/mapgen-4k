"""Batched sparse sampling. Preallocated KV storage and CUDA graph replay keep the event loop on device."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from .events_v7 import BOS, FAR, GAP, MAX_EVENTS, MAX_JUMP, ROW_GAP, SKIP, STOP, Events
from .models_v7 import HEAD, SUB, MapPolicy, rotary
from .policy_v7 import Sampling, advance, choose, gather_rows, selected
from .timing_v7 import TICKS


def predicted_clock(grid, offset):
    diff = torch.diff(grid, dim=-1)
    width = torch.cat((diff, diff[:, -1:]), dim=-1)
    return torch.round(grid + offset * width)


def cut_batch(batch, selection):
    return {k: v[selection] for k, v in batch.items() if isinstance(v, torch.Tensor)}


def repeat_batch(batch, count):
    return {k: v.repeat_interleave(count, dim=0) for k, v in batch.items() if isinstance(v, torch.Tensor)}


class RolloutLimit(RuntimeError):
    pass


class Sampler:
    """A fixed-size group context. Graphs are tied to the policy storage, not to a particular song."""
    def __init__(self, policy: MapPolicy, group, max_beats, max_events=MAX_EVENTS,
                 params=Sampling(), *, compiled=True, record_replay=True, dynamic_params=False):
        self.policy = policy
        self.params = params
        self.group = group
        self.max_events = max_events
        self.max_beats = max_beats
        self.device = dev = policy.gap.weight.device
        self.compiled = compiled and dev.type == "cuda"
        self.record_replay = record_replay
        self.dynamic_params = dynamic_params
        self._use_triton = dev.type == "cuda"
        self._bf16_decoder = (self._use_triton and len(policy.decoder) > 0
                              and policy.decoder[0].qkv.weight.dtype == torch.bfloat16)
        self._bf16_heads = self._bf16_decoder and policy.previous.weight.dtype == torch.bfloat16
        self._mat_prec = "tf32" if self._bf16_decoder else "tf32x3"
        self.graphs = {}
        self.graphs_multi = {}
        c = policy.config
        dtype = policy.gap.weight.dtype

        def zeros(*shape, ty=dtype):
            return torch.zeros(group, *shape, device=dev, dtype=ty)

        def ints(*shape):
            return zeros(*shape, ty=torch.long)

        mem_ty = torch.bfloat16 if (self._bf16_decoder and not record_replay) else dtype
        self.mem = dict(beat=zeros(max_beats, c.decoder, ty=mem_ty), detail=zeros(max_beats*SUB, c.local, ty=mem_ty),
                        motif=zeros(max_beats, 4, ty=torch.float32), row=zeros(max_beats*TICKS, ty=torch.float32))
        if dynamic_params or params.articulation:
            self.mem["articulation"] = zeros(max_beats*TICKS, 4, ty=torch.float32)
        self.clock = zeros(max_beats*TICKS, ty=torch.float32)
        self.recall = ints(max_beats)
        self.grid = ints(max_beats*TICKS)
        self.end = ints(1)
        self.deadline = ints(max_beats*TICKS)
        self.last_event = ints(1)
        self.cap = ints(1)
        self.capacity = ints(max_beats*TICKS)
        self.deadlines = zeros(1, 4, ty=torch.float32)
        self.editing = False
        self.prev = ints(1, 3)
        self.down = zeros(1, 4, ty=torch.bool)
        self.ready = zeros(1, 4, ty=torch.float32)
        self.last = zeros(1, ty=torch.float32)
        self.strike = zeros(1, 4, ty=torch.float32)
        self.prior = zeros(1, 4, ty=torch.float32)
        self.chain = zeros(1, ty=torch.float32)
        self.stopped = zeros(1, ty=torch.bool)
        self.seq = ints(max_events, 4)
        self.valid = zeros(max_events, ty=torch.bool)
        if record_replay:
            self.logp = zeros(max_events, 2, ty=torch.float32)
            self.entry = ints(max_events, 3)
            self.held = zeros(max_events, 4, ty=torch.bool)
            self.times = zeros(max_events, 4, ty=torch.float32)
            self.recent = zeros(max_events, ty=torch.float32)
        if dynamic_params:
            self.p_rapid = zeros(1, 1, ty=torch.float32)
            self.p_repeat = zeros(1, 1, ty=torch.float32)
            self.p_rhythm_temp = torch.ones((group, 1, 1), device=dev, dtype=torch.float32)
            self.p_articulation = zeros(1, 1, ty=torch.float32)
            self._set_params(params)
        self.pos = torch.zeros(1, device=dev, dtype=torch.long)
        heads = c.decoder // HEAD
        cache_dtype = torch.float16 if (self._use_triton and not record_replay) else dtype
        self.cache = torch.zeros((c.depth, 2, group, heads, max_events, HEAD),
                                 device=dev, dtype=cache_dtype)
        self._attn_splits = 4 if group >= 12 else 8
        self._attn_block_t = 64 if group <= 8 else 32
        self.axis = torch.arange(max_events, device=dev)
        self.phase = rotary(self.axis, dtype)
        self.random = zeros(max_events, STOP+1+256, ty=torch.float32)
        if self._use_triton:
            self._cos = self.phase[0].contiguous()
            self._sin = self.phase[1].contiguous()
            self._qkv_buf = None if self._bf16_decoder else torch.empty((group, 3 * c.decoder), device=dev, dtype=torch.float32)
            self._q_buf = torch.empty((group, heads, HEAD), device=dev, dtype=torch.float32)
            self._attn_out = torch.empty((group, c.decoder), device=dev, dtype=torch.float32)
            self._mid_o = torch.empty((group, heads, self._attn_splits, HEAD), device=dev, dtype=torch.float32)
            self._mid_lse = torch.empty((group, heads, self._attn_splits), device=dev, dtype=torch.float32)
            hidden = policy.decoder[0].down.in_features if len(policy.decoder) else c.decoder
            self._ffn_buf = torch.empty((group, hidden), device=dev, dtype=torch.float32)
            self._hn_buf = torch.empty((group, c.decoder), device=dev, dtype=torch.float32)
            self._h2_buf = torch.empty((group, c.decoder), device=dev, dtype=torch.float32)
            self._raw_buf = torch.empty((group, STOP + 1), device=dev, dtype=torch.float32)
            self._lanes_h_buf = torch.empty((group, c.decoder * 2), device=dev, dtype=torch.float32)
            self._logits_buf = torch.empty((group, 256), device=dev, dtype=torch.float32)
            self._delta_buf = torch.empty((group, 1), device=dev, dtype=torch.long)
            self._tick_buf = torch.empty((group, 1), device=dev, dtype=torch.long)
            self._now_buf = torch.empty((group, 1), device=dev, dtype=torch.float32)
            self._ls_buf = torch.empty((group, c.local + 13), device=dev, dtype=torch.float32)
            self._sum_buf = torch.empty((group, c.decoder), device=dev, dtype=torch.float32)
            self._rec_buf = torch.empty((group, c.decoder), device=dev, dtype=torch.float32)

    def _set_params(self, item_params):
        if not isinstance(item_params, Sampling) and len(item_params) != self.group:
            raise ValueError(f"Expected {self.group} Sampling items, got {len(item_params)}")
        # These scalars, unlike the per-item tensors, are captured by CUDA
        # graphs. Switching between voice and music must not reuse stale odds.
        params = item_params if isinstance(item_params, Sampling) else item_params[0]
        if (params.chord_bias, params.hold_bias, params.temperature, params.min_p, params.density_bias) != (
            self.params.chord_bias, self.params.hold_bias, self.params.temperature, self.params.min_p, self.params.density_bias
        ):
            self.graphs.clear()
            self.graphs_multi.clear()
        self.params = params
        if isinstance(item_params, Sampling):
            self.p_rapid.fill_(item_params.rapid_cost)
            self.p_repeat.fill_(item_params.repeat_cost)
            self.p_rhythm_temp.fill_(item_params.rhythm_temperature)
            self.p_articulation.fill_(item_params.articulation)
            return
        self.p_rapid.copy_(torch.tensor([p.rapid_cost for p in item_params], device=self.device).view(self.group, 1, 1))
        self.p_repeat.copy_(torch.tensor([p.repeat_cost for p in item_params], device=self.device).view(self.group, 1, 1))
        self.p_rhythm_temp.copy_(torch.tensor([p.rhythm_temperature for p in item_params], device=self.device).view(self.group, 1, 1))
        self.p_articulation.copy_(torch.tensor([p.articulation for p in item_params], device=self.device).view(self.group, 1, 1))

    def _decode_step_cuda(self, h, i):
        from .kernels_v7 import (bf16w_linear, bf16w_qkv_rope_kv_write, bf16w_swiglu,
                                 flash_decode, rmsnorm, rope_kv_write)
        model = self.policy
        heads = model.config.decoder // HEAD
        h2 = h.view(self.group, model.config.decoder)
        if not h2.is_contiguous():
            h2 = h2.contiguous()
        prec = self._mat_prec
        for layer, cache in zip(model.decoder, self.cache.unbind()):
            rmsnorm(h2, layer.norm1.weight, self._hn_buf)
            if self._bf16_decoder:
                bf16w_qkv_rope_kv_write(
                    self._hn_buf, layer.qkv.weight, self._cos, self._sin,
                    cache[0], cache[1], self._q_buf, i, heads, HEAD,
                    precision=prec,
                )
            else:
                torch.matmul(self._hn_buf, layer.qkv.weight.T, out=self._qkv_buf)
                rope_kv_write(self._qkv_buf, self._cos, self._sin, cache[0], cache[1], self._q_buf, i, heads, HEAD)
            flash_decode(
                self._q_buf, cache[0], cache[1], i, self._mid_o, self._mid_lse, self._attn_out,
                num_splits=self._attn_splits, block_t=self._attn_block_t,
            )
            if self._bf16_decoder:
                bf16w_linear(self._attn_out, layer.project.weight, h2, res=h2, precision=prec)
                rmsnorm(h2, layer.norm2.weight, self._hn_buf)
                bf16w_swiglu(self._hn_buf, layer.up.weight, self._ffn_buf, precision=prec)
                bf16w_linear(self._ffn_buf, layer.down.weight, h2, res=h2, precision=prec)
            else:
                h2.add_(F.linear(self._attn_out, layer.project.weight))
                rmsnorm(h2, layer.norm2.weight, self._hn_buf)
                gate, value = F.linear(self._hn_buf, layer.up.weight).chunk(2, dim=-1)
                h2.add_(F.linear(F.silu(gate) * value, layer.down.weight))
        return rmsnorm(h2, model.out_norm.weight, h2)

    def _step(self, limit):
        model = self.policy
        i = self.pos
        prev = self.prev
        past = prev[..., 0]
        if self._use_triton and not self.record_replay and self.dynamic_params:
            from .kernels_v7 import (action_prep, bf16w_linear, history_prep, rmsnorm,
                                     sample_delta, sample_token_advance)
            history_prep(prev, self.down, self.ready, self.last, self.clock,
                         self.mem["detail"], self.mem["beat"],
                         model.phase.weight, model.gap.weight, model.action.weight,
                         self._ls_buf, self._sum_buf)
            if self._bf16_heads:
                # Keep input finger-state projections and final categorical logit heads at
                # full FP32 (tf32x3) precision so hold/release boundaries stay sharp over
                # long songs while the transformer stack runs fast TF32 Tensor Cores.
                bf16w_linear(self._ls_buf, model.previous.weight, self._sum_buf,
                             bias=model.previous.bias, res=self._sum_buf, precision="tf32x3")
                h2 = rmsnorm(self._sum_buf, model.input_norm.weight, self._h2_buf)
                h2 = self._decode_step_cuda(h2, i)
                raw = bf16w_linear(h2, model.jump.weight, self._raw_buf, bias=model.jump.bias, precision="tf32x3")
            else:
                h2 = model.input_norm(self._sum_buf + model.previous(self._ls_buf))
                h2 = self._decode_step_cuda(h2, i)
                raw = model.jump(h2)
            sample_delta(raw, self.mem["row"], self.clock, prev, self.down, self.ready, self.last, self.end,
                         self.deadline, self.last_event, self.chain, self.stopped,
                         self.random, i, model.grammar.delta_bias, self.capacity, self.deadlines,
                         self.p_rapid, self.p_rhythm_temp,
                         self._delta_buf, self._tick_buf, self._now_buf, self.params, self.editing)
            action_prep(h2, self._tick_buf, self._delta_buf, self._now_buf,
                        self.down, self.ready, self.last,
                        self.mem["detail"], self.mem["beat"], self.recall, self.grid, self.mem["motif"],
                        model.phase.weight, model.gap.weight, model.action.weight, model.mirror,
                        self._ls_buf, self._rec_buf, self._sum_buf)
            if self._bf16_heads:
                bf16w_linear(self._ls_buf, model.now.weight, self._sum_buf,
                             bias=model.now.bias, res=self._sum_buf, precision="tf32x3")
                bf16w_linear(self._rec_buf, model.reuse.weight, self._sum_buf,
                             res=self._sum_buf, precision="tf32x3")
                rmsnorm(self._sum_buf, model.lanes[0].weight, self._sum_buf)
                bf16w_linear(self._sum_buf, model.lanes[1].weight, self._lanes_h_buf,
                             bias=model.lanes[1].bias, silu=True, precision="tf32x3")
                logits = bf16w_linear(self._lanes_h_buf, model.lanes[3].weight, self._logits_buf,
                                      bias=model.lanes[3].bias, precision="tf32x3")
            else:
                logits = model.lanes(self._sum_buf + model.now(self._ls_buf) + model.reuse(self._rec_buf))
            sample_token_advance(logits, self._delta_buf, self._tick_buf, self._now_buf, self.clock, self.end,
                                 self.cap, self.capacity, self.deadlines,
                                 self.down, self.ready, self.last, self.prior, self.strike, self.chain, self.stopped,
                                 self.mem["articulation"], self.random, i,
                                 self.p_repeat, self.p_rapid, self.p_articulation,
                                 self.seq, self.valid, self.grid, self.last_event, self.prev,
                                 self.params, self.editing)
            self.pos.add_(1)
            return
        h = model.history_input(self.mem, prev, self.down, self.ready, self.last, self.clock)
        if self._use_triton:
            h = self._decode_step_cuda(h, i).unsqueeze(1)
        else:
            phase = tuple(p.index_select(0, i) for p in self.phase)
            mask = self.axis[:limit] <= i
            for layer, cache in zip(model.decoder, self.cache.unbind()):
                h = layer(h, phase, mask.view(1, 1, 1, limit), cache=cache[:, :, :, :limit], position=i)
            h = model.out_norm(h)
        normalize = self.record_replay
        if self.dynamic_params:
            dl = model.grammar.deltas(model.jump(h), self.mem["row"], self.clock, past, self.down,
                                      self.ready, self.last, self.end, self.params,
                                      (self.capacity, self.deadlines) if self.editing else None,
                                      gather_rows(self.deadline, self.last_event), self.chain,
                                      rapid_cost=self.p_rapid, rhythm_temperature=self.p_rhythm_temp,
                                      normalize=normalize)
        else:
            dl = model.grammar.deltas(model.jump(h), self.mem["row"], self.clock, past, self.down,
                                      self.ready, self.last, self.end, self.params,
                                      (self.capacity, self.deadlines) if self.editing else None,
                                      gather_rows(self.deadline, self.last_event), self.chain,
                                      normalize=normalize)
        noise = self.random.index_select(1, i)
        delta = choose(dl, noise[..., :STOP+1])
        delta = torch.where(self.stopped, STOP, delta)
        tick = torch.where(delta == STOP, past, past + (delta+1).clamp_max(MAX_JUMP))
        now = gather_rows(self.clock, tick)
        logits = model.action_logits(h, self.mem, tick, delta, now, self.down, self.ready, self.last,
                                     self.recall, self.grid)
        cue = gather_rows(self.mem["articulation"], tick) if (self.dynamic_params or self.params.articulation) else None
        if self.dynamic_params:
            al = model.grammar.tokens(logits, now, self.down, self.ready, gather_rows(self.clock, self.end-1),
                                      gather_rows(self.capacity, tick) if self.editing else self.cap,
                                      delta, self.params, self.deadlines if self.editing else None, self.prior, cue,
                                      repeat_cost=self.p_repeat, rapid_cost=self.p_rapid,
                                      articulation_weight=self.p_articulation, normalize=normalize)
        else:
            al = model.grammar.tokens(logits, now, self.down, self.ready, gather_rows(self.clock, self.end-1),
                                      gather_rows(self.capacity, tick) if self.editing else self.cap,
                                      delta, self.params, self.deadlines if self.editing else None, self.prior, cue,
                                      normalize=normalize)
        token = choose(al, noise[..., STOP+1:])
        stamp = torch.where(delta < SKIP, now.long(), -1)
        self.seq.index_copy_(1, i, torch.stack((tick, delta, token, stamp), -1))
        self.valid.index_copy_(1, i, ~self.stopped)
        if self.record_replay:
            logp = torch.stack((selected(dl, delta), selected(al, token)), -1)
            self.logp.index_copy_(1, i, logp)
            self.entry.index_copy_(1, i, prev)
            self.held.index_copy_(1, i, self.down)
            self.times.index_copy_(1, i, self.ready)
            self.recent.index_copy_(1, i, self.last)
        actions = model.grammar.actions.index_select(0, token.flatten()).view(self.group, 1, 4)
        down, ready, last = advance(actions, now, self.down, self.ready, self.last)
        if self.dynamic_params or self.params.rapid_cost:
            pressed = model.grammar.pressed_lanes.index_select(0, token.flatten()).view(self.group, 1, 4).bool()
            self.prior.copy_(torch.where(pressed, self.strike, self.prior))
            self.strike.copy_(torch.where(pressed, now[..., None], self.strike))
            self.chain.copy_(torch.where((token > 0) & (now - self.last < 130), self.chain + 1., 0.))
        ix = tick.clamp_min(0)
        self.grid.scatter_(1, ix, token | self.grid.gather(1, ix))
        self.last_event.copy_(torch.where(token>0,tick,self.last_event))
        self.prev.copy_(torch.stack((tick, delta, token), -1))
        self.down.copy_(down)
        self.ready.copy_(ready)
        self.last.copy_(last)
        self.stopped.logical_or_(delta == STOP)
        self.pos.add_(1)

    def _compile(self, limit, *, steps=1):
        graph = torch.cuda.CUDAGraph()
        original = (self.prev, self.down, self.ready, self.last, self.stopped, self.pos, self.grid, self.last_event,
                    self.strike, self.prior, self.chain)
        state = [x.clone() for x in original]
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self._step(limit)
            for x, y in zip(original, state):
                x.copy_(y)
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(steps):
                self._step(limit)
        if steps == 1:
            self.graphs[limit, self.editing] = graph
        else:
            self.graphs_multi[limit, self.editing, steps] = graph

    def _reserve(self, b, fixed, length):
        """Reserve chord slots and guarantee an open release tick before every anchored LN."""
        times = self.clock[:, :length]
        capacity = self.capacity[:, :length]
        capacity.copy_(self.cap)
        first = int(b["first"][0])
        last = int(b["end"][0])-1
        left = float(b["grid"][0, first])
        right = float(b["grid"][0, last])
        anchors = {}
        openings = [FAR] * 4
        for t, lane, e in fixed:
            if t >= left:
                openings[lane] = min(openings[lane], t - GAP)
            if left-ROW_GAP <= t <= right+ROW_GAP:
                anchors[t] = anchors.get(t, 0) + 1
            if left-ROW_GAP <= e <= right+ROW_GAP:
                anchors.setdefault(e, 0)
        if anchors:
            marks = sorted(anchors)
            t = times.new_tensor(marks)
            nearest = torch.searchsorted(b["grid"][0], t).clamp(1, length-1)
            diff = (b["grid"][0,nearest]-t).abs()
            nearest -= (diff > (b["grid"][0,nearest-1]-t).abs()).long()
            # Snap coincident generated events to the retained event's actual timestamp.
            times[:,nearest] = t
            close = torch.searchsorted(t, times.contiguous()).clamp_max(len(t)-1)
            gap = torch.minimum((times - t[close]).abs(), (times - t[(close-1).clamp_min(0)]).abs())
            capacity.masked_fill_((gap > 0) & (gap < ROW_GAP), 0)
            capacity[:,nearest] -= capacity.new_tensor([anchors[x] for x in marks])
        slots = torch.arange(length, device=self.device)[None]
        valid = (slots >= first) & (slots <= last) & (times >= left) & (times <= right) & (capacity > 0)
        if not bool(valid.any(-1).all()):
            raise ValueError("No unreserved edit ticks")
        capacity.masked_fill_(~valid, 0)
        self.end.copy_(torch.where(valid, slots+1, 0).amax(1, keepdim=True))
        before = times.unsqueeze(-1) <= times.new_tensor(openings)
        deadlines = torch.where(before & valid.unsqueeze(-1), times.unsqueeze(-1), -FAR).amax(1)
        # Close nearby lanes together so their last two releases can never deadlock.
        ordered, order = deadlines.sort(dim=1)
        for k in range(1, 4):
            ordered[:, k] = torch.where(ordered[:, k] < ordered[:, k-1] + ROW_GAP,
                                        ordered[:, k-1], ordered[:, k])
        self.deadlines[:, 0].scatter_(1, order, ordered)

    def _prefill(self, prefix):
        size = prefix["prev"].shape[1]
        if size == 0:
            return 0
        pos = self.axis[:size]
        phase = tuple(a[:size] for a in self.phase)
        inputs = [prefix[k].expand(self.group, -1, -1) for k in ("prev", "down", "ready")]
        mem_in = (dict(beat=self.mem["beat"].float(), detail=self.mem["detail"].float())
                  if self.mem["beat"].dtype != torch.float32 else self.mem)
        h = self.policy.history_input(mem_in, *inputs, prefix["last"].expand(self.group, -1), self.clock)
        if self._use_triton and not self.record_replay and self.cache.dtype == torch.float16:
            from .kernels_v7 import qkv_rope_split, swiglu_split
            b, t, d = h.shape
            heads = d // HEAD
            cos16, sin16 = phase[0].half().contiguous(), phase[1].half().contiguous()
            for layer, cache in zip(self.policy.decoder, self.cache.unbind()):
                c = cache[:, :, :, :size]
                x1 = layer.norm1(h).half()
                qkv = F.linear(x1, layer.qkv.weight.half())
                q, k, v = qkv_rope_split(qkv, cos16, sin16, heads, HEAD)
                attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                c[0].copy_(k)
                c[1].copy_(v)
                h = h + F.linear(attn.transpose(1, 2).reshape(b, t, d), layer.project.weight.half()).float()
                up = F.linear(layer.norm2(h).half(), layer.up.weight.half())
                h = h + F.linear(swiglu_split(up), layer.down.weight.half()).float()
        else:
            for layer, cache in zip(self.policy.decoder, self.cache.unbind()):
                h = layer(h, phase, causal=True, cache=cache[:, :, :, :size], position=pos)
        self.pos.fill_(size)
        self.prev[..., 1:].copy_(prefix["last_action"])
        self.last.copy_(prefix["last_time"])
        if self.dynamic_params or self.params.rapid_cost:
            tokens = torch.cat((prefix["prev"][..., 2], prefix["last_action"][..., 1]), 1)
            last = torch.cat((prefix["last"], prefix["last_time"]), 1)
            recent, prior, chain = self.policy.grammar.motion(tokens, last)
            self.strike.copy_(recent[:, -1:])
            self.prior.copy_(prior[:, -1:])
            self.chain.copy_(chain[:, -1:])
        return size

    @torch.no_grad()
    def load_mem_slice(self, b_grid, mem, start, stop, *, row_bias=None, articulation=None):
        """Copy one conditioned sub-batch directly into preallocated sampler memory."""
        l = mem["beat"].shape[1]
        for key in ("beat", "detail", "motif"):
            self.mem[key][start:stop, :mem[key].shape[1]].copy_(mem[key])
        row = mem["row"] if row_bias is None else mem["row"] + row_bias
        self.mem["row"][start:stop, :row.shape[1]].copy_(row)
        if "articulation" in self.mem:
            art = articulation if articulation is not None else mem["articulation"]
            self.mem["articulation"][start:stop, :art.shape[1]].copy_(art)
        length = l * TICKS
        self.clock[start:stop, :length].copy_(predicted_clock(b_grid, mem["offset"]))
        return l

    @torch.no_grad()
    def sample(self, b, mem, seed, *, initial_ready=None, prefix=None, fixed=None,
               item_params=None, rng_events=None, beats=None):
        """Return the sampled actions and their exact pre-action states for replay."""
        if self.policy.training:
            raise RuntimeError("Sampling requires eval mode")
        if item_params is not None:
            self._set_params(item_params)
        if mem is not None:
            n, l = mem["beat"].shape[:2]
            if n not in (1, self.group) or l > self.max_beats:
                raise ValueError(f"batch {(n,l)} outside sampler capacity {(self.group, self.max_beats)}")
            for key, dst in self.mem.items():
                src = mem[key]
                dst[:, :src.shape[1]].copy_(src)
            length = l*TICKS
            clock = predicted_clock(b["grid"], mem["offset"])
            self.clock[:, :length].copy_(clock)
        else:
            l = int(beats)
            if l > self.max_beats:
                raise ValueError(f"beats {l} outside sampler capacity {self.max_beats}")
            length = l * TICKS
        self.recall[:, :l].copy_(b["recall"])
        self.grid[:, :length].copy_(b["known"].flatten(1).remainder(256))
        self.end.copy_(b["end"][:, None])
        self.deadline[:, :length].copy_(b["deadline"])
        self.last_event.copy_(b["first"][:, None])
        self.cap.copy_(b["cap"][:, None])
        self.editing = fixed is not None
        if self.editing:
            self._reserve(b, fixed, length)
        self.pos.zero_()
        self.prev[..., 0].copy_(b["first"][:, None]-1)
        self.prev[..., 1].fill_(BOS)
        self.prev[..., 2].zero_()
        self.down.zero_()
        self.ready.fill_(-FAR)
        if initial_ready is not None:
            self.ready.copy_(initial_ready.view(-1, 1, 4))
        self.last.fill_(-FAR)
        self.strike.fill_(-FAR)
        self.prior.fill_(-FAR)
        self.chain.zero_()
        self.stopped.zero_()
        self.valid.zero_()
        offset = 0 if prefix is None else self._prefill(prefix)
        full_events = self.max_events if rng_events is None else rng_events
        if isinstance(seed, (tuple, list)):
            step = self.group // len(seed)
            if full_events == self.max_events:
                for idx, s in enumerate(seed):
                    gen = torch.Generator(device=self.device).manual_seed(s)
                    self.random[idx * step:(idx + 1) * step].exponential_(generator=gen).log_().neg_()
            else:
                tmp = torch.empty((step, full_events, STOP + 1 + 256), device=self.device, dtype=torch.float32)
                for idx, s in enumerate(seed):
                    gen = torch.Generator(device=self.device).manual_seed(s)
                    tmp.exponential_(generator=gen).log_().neg_()
                    self.random[idx * step:(idx + 1) * step].copy_(tmp[:, :self.max_events])
        else:
            gen = torch.Generator(device=self.device).manual_seed(seed)
            if full_events == self.max_events:
                self.random.exponential_(generator=gen).log_().neg_()
            else:
                tmp = torch.empty((self.group, full_events, STOP + 1 + 256), device=self.device, dtype=torch.float32)
                tmp.exponential_(generator=gen).log_().neg_()
                self.random.copy_(tmp[:, :self.max_events])
        chunk = 16 if not self.record_replay else 64
        if self.compiled and self._use_triton:
            multi = 4 if (not self.record_replay and self.max_events - offset >= 4) else 1
            if multi > 1:
                if (0, self.editing, multi) not in self.graphs_multi:
                    self._compile(0, steps=multi)
                graph = self.graphs_multi[0, self.editing, multi]
                for start in range(offset, self.max_events, chunk):
                    rem = min(start + chunk, self.max_events) - start
                    while rem >= multi:
                        graph.replay()
                        rem -= multi
                    for _ in range(rem):
                        self._step(0)
                    if bool(self.stopped.all()):
                        break
            else:
                if (0, self.editing) not in self.graphs:
                    self._compile(0)
                graph = self.graphs[0, self.editing]
                for start in range(offset, self.max_events, chunk):
                    stop = min(start + chunk, self.max_events)
                    for _ in range(start, stop):
                        graph.replay()
                    if bool(self.stopped.all()):
                        break
        else:
            for start in range(offset, self.max_events, chunk):
                stop = min(start + chunk, self.max_events)
                limit = 0 if self._use_triton else min(self.max_events, max(256, 1 << (stop-1).bit_length()))
                if self.compiled and (limit, self.editing) not in self.graphs:
                    self._compile(limit)
                for _ in range(start, stop):
                    if self.compiled:
                        self.graphs[limit, self.editing].replay()
                    else:
                        self._step(limit)
                if bool(self.stopped.all()):
                    break
        if not bool(self.stopped.all()):
            raise RolloutLimit(f"Rollout did not reach STOP in {self.max_events} events")
        size = int(self.valid.sum(-1).max())
        if not self.record_replay:
            return dict(seq=self.seq[:, offset:offset+size].clone(),
                        truth=self.grid[:, :length].clone().view(self.group, l, TICKS))
        result = {k: a[:, offset:offset+size].clone() for k, a in (
            ("seq", self.seq), ("prev", self.entry), ("target", self.valid),
            ("down", self.held), ("ready", self.times), ("last", self.recent), ("logp", self.logp))}
        result.update(truth=self.grid[:, :length].clone().view(self.group, l, TICKS),
                      true_clock=self.clock[:, :length].clone(), end=self.end[:, 0].clone(),
                      cap=self.cap[:, 0].clone(), recall=self.recall[:, :l].clone(),
                      first=b["first"].expand(self.group).clone(), deadline=self.deadline[:, :length].clone())
        return result


def events_from_rollout(rollout):
    result = []
    for seq in rollout["seq"].cpu().numpy():
        actions = seq[seq[:, 2] != 0]
        result.append(Events(actions[:, 0], actions[:, 2], actions[:, 3]))
    return result
