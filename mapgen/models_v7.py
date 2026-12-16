"""Hierarchical full-song acoustic encoder, bidirectional planner and causal four-finger policy."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .analysis_v7 import PLAN, SECTIONS, STYLE, STYLE_SCALE
from .events_v7 import BOS, GRID_POS_WEIGHTS, MIRROR, SKIP, STOP
from .policy_v7 import Grammar, Sampling, gather_rows, selected, state_features
from .listener import Listener, SECTION_WIDTH, SUB
from .timing_v7 import TICKS

SCHEMA = 8
HEAD = 64
CLOCK_DIM = 64
STRUCT_DIM = len(SECTIONS) + 4 + 5


@dataclass(frozen=True)
class Config:
    width: int
    audio_layers: int
    plan_layers: int
    decoder: int
    depth: int
    local: int
    dropout: float = .08


CONFIGS = {
    "test": Config(128, 2, 1, 128, 2, 32),
    "control": Config(1024, 12, 5, 512, 6, 128),
    "xl": Config(1536, 17, 7, 704, 8, 192),
    "xxl": Config(2048, 16, 6, 832, 9, 224),
}


def rotary(positions, dtype):
    freq = torch.exp(torch.arange(0, HEAD, 2, device=positions.device) * (-math.log(10000.) / HEAD))
    phase = positions.float()[:, None] * freq
    return phase.cos().to(dtype), phase.sin().to(dtype)


def rotate(x, phase):
    c, s = phase
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a*c - b*s, a*s + b*c), dim=-1)


class RMSNorm(nn.RMSNorm):
    def forward(self, x):
        # A float32 parameter paired with a bf16 activation disables fused RMSNorm.
        w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
        return F.rms_norm(x, self.normalized_shape, w, self.eps)


class Block(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.heads = width // HEAD
        self.norm1 = RMSNorm(width, eps=1e-5)
        self.qkv = nn.Linear(width, width*3, bias=False)
        self.project = nn.Linear(width, width, bias=False)
        self.norm2 = RMSNorm(width, eps=1e-5)
        hidden = math.ceil(width * 8 / 3 / 128) * 128
        self.up = nn.Linear(width, hidden*2, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, phase, mask=None, causal=False, cache=None, position=None):
        b, t, d = x.shape
        x1 = self.norm1(x)
        if self.qkv.weight.dtype == torch.bfloat16 and x1.dtype == torch.float32:
            q, k, v = F.linear(x1, self.qkv.weight.float()).view(b, t, 3, self.heads, HEAD).permute(2, 0, 3, 1, 4).unbind()
            q, k = rotate(q, phase), rotate(k, phase)
            if cache is not None:
                cache[0].index_copy_(2, position, k.to(cache.dtype))
                cache[1].index_copy_(2, position, v.to(cache.dtype))
                k, v = cache[0].to(q.dtype), cache[1].to(q.dtype)
            h = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
            x = x + self.drop(F.linear(h.transpose(1, 2).reshape(b, t, d), self.project.weight.float()))
            gate, value = F.linear(self.norm2(x), self.up.weight.float()).chunk(2, dim=-1)
            return x + self.drop(F.linear(F.silu(gate) * value, self.down.weight.float()))
        if not self.training and x1.is_cuda and cache is None:
            from .kernels_v7 import qkv_rope_split, swiglu_split
            qkv = self.qkv(x1)
            q, k, v = qkv_rope_split(qkv, phase[0].contiguous(), phase[1].contiguous(), self.heads, HEAD)
            h = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
            x = x + self.project(h.transpose(1, 2).reshape(b, t, d))
            return x + self.down(swiglu_split(self.up(self.norm2(x))))
        q, k, v = self.qkv(x1).view(b, t, 3, self.heads, HEAD).permute(2, 0, 3, 1, 4).unbind()
        q, k = rotate(q, phase), rotate(k, phase)
        if cache is not None:
            cache[0].index_copy_(2, position, k)
            cache[1].index_copy_(2, position, v)
            k, v = cache[0], cache[1]
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
        x = x + self.drop(self.project(h.transpose(1, 2).reshape(b, t, d)))
        gate, value = self.up(self.norm2(x)).chunk(2, dim=-1)
        return x + self.drop(self.down(F.silu(gate) * value))


def run_block(layer, x, phase, mask=None, *, causal=False):
    # Recompute unusually long training windows instead of dropping late events or beats.
    if layer.training and x.shape[1] > (4096 if causal else 1600):
        return checkpoint(layer, x, phase, mask, causal, use_reentrant=False)
    return layer(x, phase, mask, causal)


class ClockBlock(nn.Module):
    def __init__(self, d, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.conv = nn.Conv1d(d, d, 5, padding=2*dilation, dilation=dilation, groups=d)
        self.mix = nn.Linear(d, 2*d)

    def forward(self, x, valid):
        h = self.norm(x)
        h = self.conv((h * valid).transpose(1, 2)).transpose(1, 2)
        return x + F.glu(self.mix(h), dim=-1)


class Clock(nn.Module):
    """Before any tempo grid is supplied, locate beats, downbeats and tempo changes."""
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(82, CLOCK_DIM)
        self.blocks = nn.ModuleList(ClockBlock(CLOCK_DIM, d) for d in (1, 2, 4, 8, 16, 32, 64, 128, 1))
        self.out = nn.Sequential(nn.LayerNorm(CLOCK_DIM), nn.Linear(CLOCK_DIM, 6))

    def forward(self, fast, flux, lengths):
        raw = torch.cat((fast.float()/24, flux.float().clamp_max(25)/5), -1)
        h = self.input(raw)
        valid = (torch.arange(h.shape[1], device=h.device)[None, :] < lengths[:, None]).unsqueeze(-1)
        for block in self.blocks:
            h = block(h, valid)
        return h, self.out(h).float()

    def activations(self, fast, flux, lengths):
        _, logits = self(fast, flux, lengths)
        return torch.cat((logits[..., :3].sigmoid(), logits[..., 3:4], logits[..., 4:].sigmoid()), -1)


class MapPolicy(nn.Module):
    def __init__(self, config: Config, *, init: bool = True):
        super().__init__()
        self.config = c = config
        d, w, l = c.width, c.decoder, c.local
        self.grammar = Grammar()
        self.register_buffer("mirror", torch.tensor(MIRROR), persistent=False)
        self.register_buffer("scale_style", torch.tensor(STYLE_SCALE), persistent=False)
        self.clock = Clock()
        self.listener = Listener(l)
        self.clock_detail = nn.Sequential(nn.LayerNorm(CLOCK_DIM), nn.Linear(CLOCK_DIM, l))
        self.beats = nn.Linear(l*SUB, d)
        self.phrase = nn.Linear(SECTION_WIDTH, d)
        self.position = nn.Sequential(nn.Linear(6, 128), nn.SiLU(), nn.Linear(128, d))
        self.encoder = nn.ModuleList(Block(d, c.dropout) for _ in range(c.audio_layers))
        self.audio_norm = RMSNorm(d, eps=1e-5)
        self.structure = nn.Linear(d, STRUCT_DIM)
        self.prior = nn.Sequential(nn.Linear(d + 2, 384), nn.SiLU(), nn.Linear(384, 2 * len(STYLE)))
        self.style = nn.Sequential(nn.Linear(len(STYLE) + 3, 384), nn.SiLU(), nn.Linear(384, d))
        self.visible = nn.Embedding(257, 16)
        self.context = nn.Linear(TICKS * 16, d, bias=False)
        self.recurrent = nn.Linear(d, d, bias=False)
        self.form = nn.Linear(STRUCT_DIM, d, bias=False)
        self.planner = nn.ModuleList(Block(d, c.dropout) for _ in range(c.plan_layers))
        self.plan_norm = RMSNorm(d, eps=1e-5)
        self.plan = nn.Linear(d, len(PLAN))
        self.motif = nn.Linear(d, 4)
        self.detail = nn.Linear(d, l*SUB)
        self.refine = nn.Sequential(nn.LayerNorm(l), nn.Linear(l, l), nn.SiLU())
        self.ticks = nn.Linear(l, (TICKS//SUB)*5)
        self.beat_memory = nn.Linear(d + len(PLAN), w)
        self.phase = nn.Embedding(TICKS, w)
        self.gap = nn.Embedding(BOS+1, w)
        self.action = nn.Embedding(257, w)
        self.previous = nn.Linear(l + 13, w)
        self.input_norm = RMSNorm(w, eps=1e-5)
        self.decoder = nn.ModuleList(Block(w, c.dropout) for _ in range(c.depth))
        self.out_norm = RMSNorm(w, eps=1e-5)
        self.jump = nn.Linear(w, STOP+1)
        self.now = nn.Linear(l + 13, w)
        self.reuse = nn.Linear(w, w, bias=False)
        self.lanes = nn.Sequential(RMSNorm(w, eps=1e-5), nn.Linear(w, w*2), nn.SiLU(),
                                   nn.Linear(w*2, 256))
        if init:
            for module in self.modules():
                if isinstance(module, Block):
                    with torch.no_grad():
                        module.down.weight.mul_(.5)
                        module.project.weight.mul_(.5)

    def freeze_for_inference(self, *, decoder_bf16=False):
        """Share one precision policy between generation and the frozen GRPO backbone."""
        self.eval().requires_grad_(False)
        if self.gap.weight.is_cuda:
            # The encoder and planner projections run under bfloat16 autocast.
            # Store them once at bundle precision. Keep normalization, the
            # causal decoder activations and behavior replay in float32;
            # generation may also keep decoder linear weights in bfloat16 for
            # exact-FP32 weight-only decoding.
            stacks = (self.encoder, self.planner, self.decoder) if decoder_bf16 else (self.encoder, self.planner)
            for stack in stacks:
                for layer in stack.modules():
                    if isinstance(layer, nn.Linear):
                        layer.bfloat16()
            if decoder_bf16:
                for head in (self.previous, self.jump, self.now, self.reuse, self.lanes[1], self.lanes[3]):
                    head.weight.data = head.weight.data.to(torch.bfloat16)
        return self

    def acoustic(self, b):
        g = b["grid"]
        count = b["pulse"].shape[1]
        at = torch.round(g[:, ::TICKS//SUB] / 10).long().clamp_min(0)
        at = torch.minimum(at, b["nframe"][:, None]-1)
        clock, timing = self.clock(b["fast"], b["flux"], b["nframe"])
        local, context = self.listener(b)
        local = local + self.clock_detail(gather_rows(clock, at))
        beat = self.beats(local.reshape(len(g), count, -1)) + self.phrase(context)
        return beat, local, timing

    def encode(self, b):
        g = b["grid"]
        batch, beats = b["pulse"].shape[:2]
        ids = torch.arange(beats, device=g.device)
        valid = ids[None] < b["nbeat"][:, None]
        pos = (ids[None, :] / b["nbeat"][:, None]).unsqueeze(-1)
        pulse = self.position(torch.cat((b["pulse"], pos, 1-pos), dim=-1))
        if "fast" in b:
            # Discard intermediate 100 Hz and subdivision activations while
            # the full-song transformer and decoder are resident.
            if self.training:
                x, local, timing = checkpoint(self.acoustic, b, use_reentrant=False)
            else:
                x, local, timing = self.acoustic(b)
            x = x + pulse
        else:
            x, timing = pulse, None
            local = x.new_zeros(batch, beats*SUB, self.config.local)
        mask = None if (not self.training and bool(valid.all())) else valid[:, None, None, :]
        phase = rotary(ids, x.dtype)
        for block in self.encoder:
            x = run_block(block, x, phase, mask)
        x = self.audio_norm(x)
        structure = self.structure(x)
        q = torch.stack((b["q"]/20, torch.log1p(b["q"])/3), dim=1)
        pooled = (x.float() * valid[..., None]).sum(1) / b["nbeat"][:, None]
        stats = self.prior(torch.cat((pooled, q), -1)).float()
        mu, log_s = stats.chunk(2, dim=-1)
        return dict(x=x, local=local, timing=timing, valid=valid, structure=structure, q=q,
                    mu=F.softplus(mu), log_s=log_s.clamp(-4, 1.5))

    def condition(self, b, audio, override=None):
        x, local, valid = audio["x"], audio["local"], audio["valid"]
        batch, beats, _ = x.shape
        style = b["style"] / self.scale_style if override is None else override / self.scale_style
        observed = torch.isfinite(style)
        if self.training:
            observed = observed & (torch.rand(batch, 1, device=x.device) > .25)
        style = torch.where(observed, style, audio["mu"].detach())
        goal = self.style(torch.cat((audio["q"], b["cap"][:, None].float()/4, style), -1))
        if "known_emb" in b:
            known = b["known_emb"]
        else:
            known = self.context(self.visible(b["known"].long()).flatten(-2))
        if "song_bias" in audio:
            song_bias = audio["song_bias"]
        else:
            recall = b["recall"]
            past = gather_rows(x, recall) * (recall >= 0).unsqueeze(-1)
            song_bias = self.form(audio["structure"]) + self.recurrent(past)
        x = x + goal[:, None] + known + song_bias
        ids = torch.arange(beats, device=x.device)
        phase = rotary(ids, x.dtype)
        mask = None if (not self.training and bool(valid.all())) else valid[:, None, None, :]
        for block in self.planner:
            x = run_block(block, x, phase, mask)
        x = self.plan_norm(x)
        plan = F.softplus(self.plan(x).float())
        motif = self.motif(x).float()
        detail = self.refine(local + self.detail(x).reshape(batch, beats*SUB, -1))
        grid = self.ticks(detail).float().view(batch, beats*TICKS, 5)
        offset = .5 * torch.tanh(grid[..., 4])
        beat = self.beat_memory(torch.cat((x, plan.to(x.dtype)), -1))
        return dict(beat=beat, detail=detail, grid=grid, row=grid[..., 0], offset=offset,
                    motif=motif, plan=plan, style=style * self.scale_style)

    def history_input(self, mem, prev, down, ready, last, clock):
        tick, dt, token = prev.long().unbind(-1)
        t = tick.clamp_min(0)
        state = state_features(down, ready, last, gather_rows(clock, t))
        local = gather_rows(mem["detail"], t // (TICKS//SUB))
        prev_in = torch.cat((local, state), dim=-1)
        prev_out = (F.linear(prev_in, self.previous.weight.to(prev_in.dtype), self.previous.bias)
                    if self.previous.weight.dtype != prev_in.dtype else self.previous(prev_in))
        x = (self.phase(tick % TICKS) + self.gap(dt) + self.action(token)
             + gather_rows(mem["beat"], t // TICKS) + prev_out)
        return self.input_norm(x).to(local.dtype)

    def decode(self, h):
        phase = rotary(torch.arange(h.shape[1], device=h.device), h.dtype)
        for layer in self.decoder:
            h = run_block(layer, h, phase, causal=True)
        return self.out_norm(h)

    def action_logits(self, h, mem, tick, dt, now, down, ready, last, recall, grid_tokens):
        tick = tick.long().clamp_min(0)
        beat = tick // TICKS
        phase = tick % TICKS
        state = state_features(down, ready, last, now)
        local = gather_rows(mem["detail"], tick // (TICKS//SUB))
        past = gather_rows(recall, beat).long()
        key = past * TICKS + phase
        remembered = torch.where(past >= 0, gather_rows(grid_tokens, key).long(), 256)
        motif = gather_rows(mem["motif"], beat).softmax(-1)
        flip = self.mirror[remembered.clamp_max(255)]
        recall_emb = (self.action(remembered) * motif[..., :1] + self.action(flip) * motif[..., 1:2])
        now_in = torch.cat((local, state), dim=-1)
        now_out = (F.linear(now_in, self.now.weight.to(now_in.dtype), self.now.bias)
                   if self.now.weight.dtype != now_in.dtype else self.now(now_in))
        reuse_out = (F.linear(recall_emb, self.reuse.weight.to(recall_emb.dtype))
                     if self.reuse.weight.dtype != recall_emb.dtype else self.reuse(recall_emb))
        x = (h + self.gap(dt.long()) + self.phase(phase) + gather_rows(mem["beat"], beat)
             + now_out + reuse_out)
        if self.lanes[1].weight.dtype != x.dtype:
            y = self.lanes[0](x)
            y = F.silu(F.linear(y, self.lanes[1].weight.to(y.dtype), self.lanes[1].bias))
            return F.linear(y, self.lanes[3].weight.to(y.dtype), self.lanes[3].bias)
        return self.lanes(x)

    def replay(self, b, mem, clock, params, *, hidden=None):
        prev, seq = b["prev"], b["seq"]
        tick, delta, token, _ = seq.unbind(-1)
        down, ready, last = b["down"], b["ready"], b["last"]
        end = b["end"][:, None]
        if hidden is None:
            hidden = self.decode(self.history_input(mem, prev, down, ready, last, clock))
        horizon = None
        if "deadline" in b:
            prior_tick = torch.where(prev[..., 2]>0,prev[..., 0],b["first"][:,None])
            horizon = gather_rows(b["deadline"], prior_tick.cummax(1).values)
        prior = chain = None
        if params.rapid_cost:
            _, prior, chain = self.grammar.motion(prev[..., 2], last)
        ld = self.grammar.deltas(self.jump(hidden), mem["row"], clock, prev[..., 0],
                                 down, ready, last, end, params, horizon=horizon, chain=chain)
        now = gather_rows(clock, tick)
        actions = self.action_logits(hidden, mem, tick, delta, now, down, ready, last,
                                     b["recall"], b["truth"].flatten(1))
        cue = gather_rows(mem["articulation"], tick) if params.articulation else None
        la = self.grammar.tokens(actions, now, down, ready, gather_rows(clock, end-1),
                                 b["cap"][:, None], delta, params, prior=prior, articulation=cue)
        return ld, la

    def forward(self, b):
        audio = self.encode(b)
        mem = self.condition(b, audio)
        ld, la = self.replay(b, mem, b["true_clock"], Sampling(1., 0.))
        return loss_v7(self, b, audio, mem, ld, la)


def masked_mean(x, mask):
    return torch.where(mask, x, 0.).sum() / mask.sum().clamp_min(1)


def labels_loss(logits, targets, positive):
    return F.binary_cross_entropy_with_logits(
        logits, targets, reduction="none", pos_weight=logits.new_tensor(positive))


def loss_v7(model, b, audio, mem, ld, la):
    seq = b["seq"]
    mask = b["target"]
    step = mask & (seq[..., 1] < SKIP)
    ltime = masked_mean(-selected(ld, seq[..., 1]), mask)
    laction = masked_mean(-selected(la, seq[..., 2]), step)
    valid = audio["valid"]
    hidden = valid & b["mask"]
    full = b["truth"].flatten(1).long()
    g = model.grammar
    tag = torch.stack((full > 0, g.press[full]>0, g.hold[full]>0, g.release[full]>0), dim=-1)
    pred = mem["grid"]
    grid_loss = labels_loss(pred[..., :4], tag.float(), GRID_POS_WEIGHTS).mean(-1)
    grid_mask = hidden.repeat_interleave(TICKS, dim=1)
    grid_loss = masked_mean(grid_loss, grid_mask)
    offset = masked_mean((mem["offset"] - b["offset"]).abs(), grid_mask & (full > 0))
    plan_loss = masked_mean((mem["plan"] - b["plan"].float()).abs().mean(-1), hidden)
    scale = audio["log_s"]
    z = ((b["style"]/model.scale_style) - audio["mu"]) * torch.exp(-scale)
    style_loss = (.5*z.square() + scale).mean()
    total = ltime + laction + 1.8*grid_loss + .4*offset + .55*plan_loss + .12*style_loss
    metrics = dict(time=ltime, action=laction, grid=grid_loss, offset=offset,
                   plan=plan_loss, style=style_loss)
    if audio["timing"] is not None:
        p = audio["timing"]
        t = b["clock_target"].float()
        frame = torch.arange(p.shape[1], device=p.device)[None] < b["nframe"][:, None]
        beat = labels_loss(p[..., :3], t[..., :3], [4., 9., 2.]).mean(-1)
        bpm = F.smooth_l1_loss(p[..., 3], t[..., 3], beta=.08, reduction="none")
        meter = labels_loss(p[..., 4:], t[..., 4:], [3., 1.]).mean(-1)
        timing = masked_mean(beat + bpm + .25*meter, frame)
        f = audio["structure"].float()
        y = b["structure"]
        section = F.cross_entropy(f[..., :7].transpose(1, 2), y[..., 0].long(), reduction="none")
        instrument = F.cross_entropy(f[..., 7:11].transpose(1, 2), y[..., 1].long(), reduction="none")
        intensity = F.smooth_l1_loss(f[..., 11:], y[..., 2:], reduction="none").mean(-1)
        structure = masked_mean(section + instrument + intensity, valid)
        motif = F.cross_entropy(mem["motif"].transpose(1, 2), b["motif"].long(),
                                reduction="none", ignore_index=-1)
        motif = masked_mean(motif, hidden & (b["motif"] >= 0))
        total = total + .7*timing + .12*structure + .08*motif
        metrics.update(timing=timing, structure=structure, motif=motif)
    with torch.no_grad():
        true = seq[..., 2].long()
        best = la.argmax(-1)
        metrics.update(dt_acc=masked_mean((ld.argmax(-1) == seq[..., 1]).float(), mask),
                       action_acc=masked_mean((true == best).float(), step),
                       down_recall=masked_mean(((g.hold[true] & g.hold[best]) != 0).float(),
                                               step & (g.hold[true] != 0)),
                       up_recall=masked_mean(((g.release[true] & g.release[best]) != 0).float(),
                                             step & (g.release[true] != 0)))
    return total, {k: v.detach() for k, v in metrics.items()}
