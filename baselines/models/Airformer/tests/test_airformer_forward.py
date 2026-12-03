import tempfile
from pathlib import Path

import numpy as np
import torch

from Airformer.adapters.airformer_adapter import AirFormerAdapter
from Airformer.preprocess.build_airformer_features import (
    CATEGORICAL_FEATURE_NAMES,
    RAW_FEATURE_NAMES,
    build_official_view_tensor,
)
from Airformer.preprocess.build_local_partition import build_paper_dartboard_partition
from Airformer.trainers.airformer_official_loss import AirFormerOfficialLoss, AirFormerOfficialLossConfig


def _adapter():
    tmp = tempfile.TemporaryDirectory()
    path = Path(tmp.name)
    coords = np.array([[116.0, 39.0], [116.1, 39.0], [116.0, 39.1]], dtype=np.float32)
    partition = build_paper_dartboard_partition(coords, dartboard="50_200")
    np.save(path / "assignment.npy", partition["assignment"])
    np.save(path / "mask.npy", partition["mask"])
    np.save(path / "region_index.npy", partition["region_index"])
    adapter = AirFormerAdapter(
        path,
        device="cpu",
        model_kwargs={"hidden_channels": 4, "end_channels": 8, "blocks": 1, "num_heads": 1},
    )
    return tmp, adapter


def test_airformer_adapter_forward_backward():
    tmp, adapter = _adapter()
    try:
        raw = np.random.default_rng(2026).normal(size=(2, 24, 3, len(RAW_FEATURE_NAMES))).astype(np.float32)
        cat = np.zeros((2, 24, 3, len(CATEGORICAL_FEATURE_NAMES)), dtype=np.float32)
        cat[..., 0] = 1
        cat[..., 1] = 0
        cat[..., 2] = np.arange(24)[None, :, None]
        cat[..., 3] = 2
        official = build_official_view_tensor(raw, cat)
        batch = {
            "official_raw_input": torch.from_numpy(official),
            "history_input": torch.from_numpy(official),
            "target": torch.randn(2, 3, 4, 24),
        }
        out = adapter(batch)
        assert out["prediction"].shape == (2, 3, 4, 24)
        assert out["reconstruction"].shape[-1] == 28
        assert torch.isfinite(out["kl_loss"])
        loss_fn = AirFormerOfficialLoss(AirFormerOfficialLossConfig(reconstructed_feature_count=4))
        terms = loss_fn(out["prediction"], batch["target"], out["reconstruction"], batch["history_input"], out["kl_loss"])
        assert torch.isfinite(terms["total_loss"])
        terms["total_loss"].backward()
        grads = [p.grad for p in adapter.parameters() if p.grad is not None]
        assert grads
        assert all(torch.isfinite(grad).all() for grad in grads)
    finally:
        tmp.cleanup()

