"""Two-scale audio encoder. Inputs are measured sound and a proposed beat grid only."""
from __future__ import annotations

import torch
from torch import nn

from .policy_v7 import gather_rows
from .timing_v7 import TICKS
from .train_layers_v7 import TemporalBlock

SUB = 12
SECTION_WIDTH = 384


class Listener(nn.Module):
    """Hear the attack around each subdivision and the phrase that contains it."""

    def __init__(self, width):
        super().__init__()
        self.register_buffer("neighbours", torch.tensor([-2, 0, 2]), persistent=False)
        self.project = nn.Linear(3 * (80 + 2) + 204 + 176, width)
        self.phase = nn.Parameter(torch.randn(SUB, width) * .1)
        self.pulse = nn.Linear(4, width)
        self.attacks = nn.ModuleList(TemporalBlock(width, d, .06) for d in (1, 2, 3, 6, 12, 24, 1))
        self.local_norm = nn.LayerNorm(width)
        self.reduce = nn.Linear(width * SUB, SECTION_WIDTH)
        self.sections = nn.ModuleList(TemporalBlock(SECTION_WIDTH, d, .08) for d in (1, 2, 4, 8, 16, 32, 2, 1))
        self.section_norm = nn.LayerNorm(SECTION_WIDTH)

    def inputs(self, b):
        # Keep the neighbouring frames in temporal order. The rise, peak and
        # decay are distinct even when they fall inside one 40 ms pitch frame.
        at = torch.round(b["grid"][:, ::TICKS//SUB] / 10).long()
        samples = (at[..., None] + self.neighbours).clamp_min(0)
        samples = torch.minimum(samples, b["nframe"][:, None, None] - 1)
        mid = samples[..., 1] // 4
        return torch.cat((
            gather_rows(b["fast"], samples).flatten(2).float() / 24,
            gather_rows(b["flux"], samples).flatten(2).float().clamp_max(25) / 5,
            gather_rows(b["mid"], mid).float() / 24,
            gather_rows(b["piano"], mid).float() / 85,
        ), -1)

    def forward(self, b):
        batch, beats = b["pulse"].shape[:2]
        x = self.project(self.inputs(b))
        phase = self.phase.to(x.dtype)[None, None]
        pulse = self.pulse(b["pulse"]).unsqueeze(2)
        x = (x.reshape(batch, beats, SUB, -1) + (pulse + phase)).flatten(1, 2)
        valid = torch.arange(beats, device=x.device)[None] < b["nbeat"][:, None]
        mask = valid[..., None].to(x.dtype)
        local_mask = mask.repeat_interleave(SUB, 1)
        for block in self.attacks:
            x = block(x, local_mask)
        local = self.local_norm(x).to(x.dtype) * local_mask
        y = self.reduce(local.reshape(batch, beats, -1))
        for block in self.sections:
            y = block(y, mask)
        return local, self.section_norm(y).to(y.dtype) * mask
