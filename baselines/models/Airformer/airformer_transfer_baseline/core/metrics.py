import csv
from pathlib import Path

import numpy as np


def pollutant_metrics(pred, target, mask, pollutant_names):
    mask = mask.astype(bool)
    rows = []
    for i, name in enumerate(pollutant_names):
        if mask.ndim == target.ndim:
            valid = mask[:, :, i, :]
        else:
            valid = np.broadcast_to(mask[:, :, None], target[:, :, i, :].shape)
        yp = pred[:, :, i, :][valid]
        yt = target[:, :, i, :][valid]
        err = yp - yt
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
        rows.append({
            "pollutant": name,
            "MAE": float(np.mean(np.abs(err))),
            "RMSE": float(np.sqrt(np.mean(err ** 2))),
            "MAPE": float(np.mean(np.abs(err) / np.maximum(np.abs(yt), 1e-6)) * 100.0),
            "R2": float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else float("nan"),
        })
    valid_all = mask if mask.ndim == target.ndim else np.broadcast_to(mask[:, :, None, None], target.shape)
    yp = pred[valid_all]
    yt = target[valid_all]
    err = yp - yt
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    rows.append({
        "pollutant": "AVG",
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAPE": float(np.mean(np.abs(err) / np.maximum(np.abs(yt), 1e-6)) * 100.0),
        "R2": float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else float("nan"),
    })
    return rows


def write_summary(path, run_info, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(run_info.keys()) + ["pollutant", "MAE", "RMSE", "MAPE", "R2"]
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({**run_info, **row})
