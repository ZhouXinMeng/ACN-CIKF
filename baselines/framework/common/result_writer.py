from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def write_results(run_dir: Path, summary: pd.DataFrame, predictions: dict, metadata: dict, transfer_report: dict, history: list[dict]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(run_dir / "aligned_summary.csv", index=False, encoding="utf-8")
    np.savez_compressed(run_dir / "predictions.npz", **predictions)
    (run_dir / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "transfer_report.json").write_text(json.dumps(transfer_report, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(history).to_csv(run_dir / "train_history.csv", index=False, encoding="utf-8")

