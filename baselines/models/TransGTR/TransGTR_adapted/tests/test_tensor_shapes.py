from __future__ import annotations

import torch

from TransGTR_adapted.models.output_adapter import OutputAdapter


def test_output_mapping_horizon_major() -> None:
    adapter = OutputAdapter(24, 4)
    flat = torch.arange(96, dtype=torch.float32).reshape(1, 1, 96)
    restored = adapter(flat)
    assert restored.shape == (1, 1, 24, 4)
    assert int(restored[0, 0, 7, 2].item()) == 7 * 4 + 2

