from __future__ import annotations

import numpy as np
import pandas as pd


def compute_metrics(pred: np.ndarray, target: np.ndarray, mask: np.ndarray, pollutant_names=("PM2.5", "PM10", "O3", "NO2")) -> pd.DataFrame:
    rows = []
    valid_all = mask > 0
    for i, name in enumerate(pollutant_names):
        valid = valid_all[..., i]
        rows.append(_metric_row(name, pred[..., i][valid], target[..., i][valid]))
    rows.append(_metric_row("AVG", pred[valid_all], target[valid_all]))
    return pd.DataFrame(rows)


def _metric_row(name: str, pred: np.ndarray, target: np.ndarray) -> dict:
    if pred.size == 0:
        return {"pollutant": name, "MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan, "R2": np.nan}
    err = pred - target
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    denom = np.maximum(np.abs(target), 1e-6)
    mape = float(np.mean(np.abs(err) / denom) * 100.0)
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((target - np.mean(target)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else np.nan
    return {"pollutant": name, "MAE": mae, "RMSE": rmse, "MAPE": mape, "R2": r2}

