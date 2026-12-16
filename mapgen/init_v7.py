"""Fast weight-only module construction without random parameter initialization."""
from __future__ import annotations

import contextlib
import threading

import torch

_LOCK = threading.Lock()
_MODULES = (
    torch.nn.Linear,
    torch.nn.Conv1d,
    torch.nn.Conv2d,
    torch.nn.ConvTranspose1d,
    torch.nn.ConvTranspose2d,
    torch.nn.Embedding,
    torch.nn.LayerNorm,
    torch.nn.GroupNorm,
    torch.nn.RMSNorm,
    torch.nn.MultiheadAttention,
)


def _noop(self):
    return None


@contextlib.contextmanager
def skip_param_init():
    """Skip reset_parameters when weights are immediately replaced by load_state_dict(..., assign=True)."""
    with _LOCK:
        saved = {cls: cls.reset_parameters for cls in _MODULES if hasattr(cls, "reset_parameters")}
        for cls in saved:
            cls.reset_parameters = _noop
        try:
            yield
        finally:
            for cls, fn in saved.items():
                cls.reset_parameters = fn
