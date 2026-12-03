import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from Airformer.adapters.airformer_adapter import AirFormerAdapter
from Airformer.preprocess.build_airformer_features import (
    CATEGORICAL_FEATURE_NAMES,
    RAW_FEATURE_NAMES,
    air_embedding_contract,
    build_official_view_tensor,
    weather_categories_from_frame,
)
from Airformer.preprocess.build_local_partition import build_paper_dartboard_partition


def _artifact_dir():
    tmp = tempfile.TemporaryDirectory()
    path = Path(tmp.name)
    coords = np.array([[116.0, 39.0], [116.1, 39.0], [116.0, 39.1]], dtype=np.float32)
    partition = build_paper_dartboard_partition(coords, dartboard="50_200")
    for name in ("assignment", "mask", "region_index"):
        np.save(path / f"{name}.npy", partition[name])
    return tmp, path


def test_airformer_feature_contract_is_adapted():
    contract = air_embedding_contract()
    assert contract["slice"] == "inputs[..., 11:15]"
    assert contract["status"] == "supported_adapted_multisource_pretrain_finetune"
    assert contract["embedding_dims"]["weather_category"] == 4


def test_sentinel_official_view_preserves_raw_features():
    raw = np.zeros((1, 24, 3, len(RAW_FEATURE_NAMES)), dtype=np.float32)
    for i in range(len(RAW_FEATURE_NAMES)):
        raw[..., i] = 101 + i
    cat = np.zeros((1, 24, 3, len(CATEGORICAL_FEATURE_NAMES)), dtype=np.float32)
    cat[..., 0] = 7
    cat[..., 1] = 0
    cat[..., 2] = 23
    cat[..., 3] = 6
    official = build_official_view_tensor(raw, cat)
    assert official.shape[-1] == 17
    np.testing.assert_array_equal(official[..., :11], raw[..., :11])
    np.testing.assert_array_equal(official[..., 11:15], cat)
    np.testing.assert_array_equal(official[..., 15], raw[..., 11])
    np.testing.assert_array_equal(official[..., 16], raw[..., 12])
    assert np.isfinite(official).all()


def test_weather_unknown_constant_does_not_use_pollutants():
    import pandas as pd

    frame = pd.DataFrame({"PM2.5": [1, 100], "O3": [2, 200]})
    weather, meta = weather_categories_from_frame(frame, shape=(1, 2))
    assert meta["weather_category_mode"] == "constant_available_unknown"
    assert meta["weather_information_available"] is False
    np.testing.assert_array_equal(weather, np.zeros((1, 2), dtype=np.int64))


def test_start_conv_receives_28_channels():
    tmp, path = _artifact_dir()
    try:
        adapter = AirFormerAdapter(
            path,
            device="cpu",
            model_kwargs={"hidden_channels": 4, "end_channels": 8, "blocks": 1, "num_heads": 1},
        )
        captured = {}

        def hook(module, args):
            captured["shape"] = tuple(args[0].shape)

        handle = adapter.official_model.start_conv.register_forward_pre_hook(hook)
        raw = np.zeros((1, 24, 3, len(RAW_FEATURE_NAMES)), dtype=np.float32)
        cat = np.zeros((1, 24, 3, len(CATEGORICAL_FEATURE_NAMES)), dtype=np.float32)
        cat[..., 2] = np.arange(24)[:, None]
        official = build_official_view_tensor(raw, cat)
        batch = {"official_raw_input": torch.from_numpy(official)}
        adapter(batch)
        handle.remove()
        assert captured["shape"][1] == 28
    finally:
        tmp.cleanup()

