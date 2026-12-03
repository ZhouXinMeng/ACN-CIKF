from __future__ import annotations

from contextlib import contextmanager


@contextmanager
def freeze_momentum_update(combined_model, enabled: bool):
    if not enabled:
        yield
        return
    old_ratio = combined_model.momentum_ratio
    old_momentum = None
    if getattr(combined_model, "momentum_A", None) is not None:
        old_momentum = combined_model.momentum_A.detach().clone()
    combined_model.momentum_ratio = 1.0
    try:
        yield
    finally:
        combined_model.momentum_ratio = old_ratio
        if old_momentum is not None:
            combined_model.momentum_A = old_momentum

