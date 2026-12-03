import json
from pathlib import Path

import numpy as np
import pandas as pd
from Airformer.core.checkpoint import load_checkpoint


def test_smoke_artifacts_are_complete_for_v2_run():
    run_dir = Path(__file__).resolve().parents[1] / "results" / "SMOKE_AIRFORMER_ADAPTED_V2" / "airformer"
    if not run_dir.exists():
        raise AssertionError(f"Smoke result directory does not exist: {run_dir}")

    required = [
        "pretrain_best_model.pth",
        "finetune_best_model.pth",
        "train_history.csv",
        "predictions.npz",
        "transfer_report.json",
        "run_metadata.json",
        "aligned_summary.csv",
        "train.log",
    ]
    for name in required:
        assert (run_dir / name).exists(), name

    summary = pd.read_csv(run_dir / "aligned_summary.csv")
    assert list(summary["pollutant"]) == ["PM2.5", "PM10", "O3", "NO2", "AVG"]
    for col in ["MAE", "RMSE", "MAPE", "R2"]:
        assert col in summary.columns
    assert np.isfinite(summary[["MAE", "RMSE", "MAPE"]].to_numpy()).all()

    pred = np.load(run_dir / "predictions.npz", allow_pickle=True)
    for key in ["prediction", "target", "station_mask", "station_order", "raw_timestamps", "local_timestamps"]:
        assert key in pred.files
    assert pred["prediction"].shape == pred["target"].shape
    assert pred["prediction"].shape[2] == 4
    assert pred["prediction"].shape[3] == 24

    load_checkpoint(run_dir / "pretrain_best_model.pth", map_location="cpu")
    load_checkpoint(run_dir / "finetune_best_model.pth", map_location="cpu")

    metadata = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert metadata["display_name"] == "AirFormer-Adapted"
    assert metadata["is_smoke_run"] is True
    assert metadata["exact_official_preprocessing"] is False
    assert metadata["official_source_modified"] is False
