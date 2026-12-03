import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from Airformer.core.checkpoint import load_checkpoint


def _repo_root() -> "Path":
    """Locate the repository root (the folder that contains repo_paths.py)."""
    _here = Path(__file__).resolve()
    for _cand in _here.parents:
        if (_cand / "repo_paths.py").is_file():
            return _cand
    raise RuntimeError("repository root not found above %s" % _here)


ROOT = _repo_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_tag", required=True)
    args = parser.parse_args()
    run_dir = Path(__file__).resolve().parents[1] / "results" / args.run_tag / "airformer"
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
        if not (run_dir / name).exists():
            raise AssertionError(f"Missing smoke artifact: {name}")
    summary = pd.read_csv(run_dir / "aligned_summary.csv")
    if list(summary["pollutant"]) != ["PM2.5", "PM10", "O3", "NO2", "AVG"]:
        raise AssertionError("aligned_summary.csv must contain exactly PM2.5, PM10, O3, NO2, AVG")
    if not np.isfinite(summary[["MAE", "RMSE", "MAPE"]].to_numpy()).all():
        raise AssertionError("Smoke metrics contain non-finite values.")
    pred = np.load(run_dir / "predictions.npz", allow_pickle=True)
    for key in ["prediction", "target", "station_mask", "station_order", "raw_timestamps", "local_timestamps"]:
        if key not in pred.files:
            raise AssertionError(f"Missing predictions key: {key}")
    if pred["prediction"].shape != pred["target"].shape:
        raise AssertionError("Prediction and target shapes differ.")
    if pred["prediction"].shape[2] != 4 or pred["prediction"].shape[3] != 24:
        raise AssertionError("Prediction must have 4 pollutants and horizon 24.")
    load_checkpoint(run_dir / "pretrain_best_model.pth", map_location="cpu")
    load_checkpoint(run_dir / "finetune_best_model.pth", map_location="cpu")
    metadata = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    if metadata["is_smoke_run"] is not True:
        raise AssertionError("Smoke metadata must set is_smoke_run=true.")
    if metadata["official_source_modified"] is not False:
        raise AssertionError("Official source hash changed.")
    print(f"PASS smoke artifacts for {args.run_tag}", flush=True)


if __name__ == "__main__":
    main()
