from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


POLLUTANTS = ("PM2.5", "PM10", "O3", "NO2")


def _as_nthv(array: np.ndarray, *, name: str) -> np.ndarray:
    arr = np.asarray(array)
    if arr.ndim != 4:
        raise ValueError(f"{name} must be 4D, got shape={arr.shape}")
    if arr.shape[-1] == 4:
        return arr
    if arr.shape[2] == 4:
        return np.transpose(arr, (0, 1, 3, 2))
    raise ValueError(f"{name} does not expose a 4-pollutant axis: shape={arr.shape}")


def _mask_as_nthv(mask: np.ndarray, reference: np.ndarray) -> np.ndarray:
    m = np.asarray(mask)
    if m.ndim == 4:
        return _as_nthv(m, name="target_mask") > 0
    if m.ndim == 2:
        return np.broadcast_to(m[:, :, None, None] > 0, reference.shape)
    if m.ndim == 3 and m.shape[-1] == reference.shape[2]:
        return np.broadcast_to(m[:, :, :, None] > 0, reference.shape)
    raise ValueError(f"Unsupported mask shape={m.shape} for reference={reference.shape}")


def _metric_row(name: str, pred: np.ndarray, target: np.ndarray) -> dict:
    if pred.size == 0:
        return {"pollutant": name, "MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan, "R2": np.nan}
    err = pred - target
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((target - np.mean(target)) ** 2))
    return {
        "pollutant": name,
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAPE": float(np.mean(np.abs(err) / np.maximum(np.abs(target), 1e-6)) * 100.0),
        "R2": float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else np.nan,
    }


def compute_pollutant_metrics(prediction: np.ndarray, target: np.ndarray, target_mask: np.ndarray, pollutant_names: Iterable[str] = POLLUTANTS) -> pd.DataFrame:
    pred = _as_nthv(prediction, name="prediction")
    tgt = _as_nthv(target, name="target")
    mask = _mask_as_nthv(target_mask, tgt)
    rows = []
    for i, name in enumerate(pollutant_names):
        valid = mask[..., i]
        rows.append(_metric_row(name, pred[..., i][valid], tgt[..., i][valid]))
    rows.append(_metric_row("AVG", pred[mask], tgt[mask]))
    return pd.DataFrame(rows)


def compute_horizon_metrics(prediction: np.ndarray, target: np.ndarray, target_mask: np.ndarray) -> pd.DataFrame:
    pred = _as_nthv(prediction, name="prediction")
    tgt = _as_nthv(target, name="target")
    mask = _mask_as_nthv(target_mask, tgt)
    rows = []
    for h in range(pred.shape[2]):
        valid = mask[:, :, h, :]
        row = _metric_row(str(h + 1), pred[:, :, h, :][valid], tgt[:, :, h, :][valid])
        row["horizon"] = h + 1
        rows.append(row)
    return pd.DataFrame(rows)[["horizon", "MAE", "RMSE", "MAPE", "R2"]]


def compute_prediction_distribution(prediction: np.ndarray, target: np.ndarray, target_mask: np.ndarray, pollutant_names: Iterable[str] = POLLUTANTS) -> pd.DataFrame:
    pred = _as_nthv(prediction, name="prediction")
    tgt = _as_nthv(target, name="target")
    mask = _mask_as_nthv(target_mask, tgt)
    rows = []
    for i, name in enumerate(pollutant_names):
        valid = mask[..., i]
        p = pred[..., i][valid]
        y = tgt[..., i][valid]
        rows.append({
            "pollutant": name,
            "pred_mean": float(np.mean(p)) if p.size else np.nan,
            "pred_std": float(np.std(p)) if p.size else np.nan,
            "pred_min": float(np.min(p)) if p.size else np.nan,
            "pred_max": float(np.max(p)) if p.size else np.nan,
            "target_mean": float(np.mean(y)) if y.size else np.nan,
            "target_std": float(np.std(y)) if y.size else np.nan,
            "target_min": float(np.min(y)) if y.size else np.nan,
            "target_max": float(np.max(y)) if y.size else np.nan,
            "valid_count": int(p.size),
        })
    return pd.DataFrame(rows)


def write_metric_artifacts(
    run_dir: str | Path,
    prediction: np.ndarray,
    target: np.ndarray,
    target_mask: np.ndarray,
    *,
    aligned_summary_path: str | Path | None = None,
) -> dict:
    out = Path(run_dir)
    out.mkdir(parents=True, exist_ok=True)
    pollutant = compute_pollutant_metrics(prediction, target, target_mask)
    horizon = compute_horizon_metrics(prediction, target, target_mask)
    distribution = compute_prediction_distribution(prediction, target, target_mask)
    pollutant.to_csv(out / "metric_by_pollutant.csv", index=False, encoding="utf-8")
    horizon.to_csv(out / "metric_by_horizon.csv", index=False, encoding="utf-8")
    distribution.to_csv(out / "prediction_distribution.csv", index=False, encoding="utf-8")
    comparison = {"unified_metric_source": "phase5_canonical_artifacts", "max_abs_metric_difference": None}
    if aligned_summary_path is not None and Path(aligned_summary_path).exists():
        old = pd.read_csv(aligned_summary_path)
        diffs = []
        for _, row in pollutant.iterrows():
            old_row = old[old["pollutant"] == row["pollutant"]]
            if old_row.empty:
                continue
            for metric in ("MAE", "RMSE", "MAPE", "R2"):
                diffs.append(abs(float(old_row.iloc[-1][metric]) - float(row[metric])))
        comparison["max_abs_metric_difference"] = float(max(diffs)) if diffs else None
    (out / "unified_metric_comparison.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {
        "pollutant_rows": pollutant.to_dict(orient="records"),
        "horizon_rows": horizon.to_dict(orient="records"),
        "distribution_rows": distribution.to_dict(orient="records"),
        "comparison": comparison,
    }


def write_checkpoint_info(run_dir: str | Path, paths: dict[str, str | Path | None]) -> dict:
    out = Path(run_dir)
    rows = {}
    for name, path in paths.items():
        if path is None:
            rows[name] = {"path": None, "exists": False, "size_bytes": 0}
            continue
        p = Path(path)
        rows[name] = {
            "path": str(p),
            "exists": p.exists(),
            "size_bytes": int(p.stat().st_size) if p.exists() else 0,
        }
    (out / "checkpoint_info.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows


def write_checkpoint_reload_report(
    run_dir: str | Path,
    *,
    checkpoint_path: str | Path,
    loaded_before_test: bool,
    prediction_max_abs_diff: float | None = None,
    details: dict | None = None,
) -> dict:
    out = Path(run_dir)
    checkpoint = Path(checkpoint_path)
    report = {
        "checkpoint_path": str(checkpoint),
        "checkpoint_exists": checkpoint.exists(),
        "loaded_before_test": bool(loaded_before_test),
        "prediction_max_abs_diff": prediction_max_abs_diff,
        "passed": bool(checkpoint.exists() and loaded_before_test and (prediction_max_abs_diff is None or prediction_max_abs_diff <= 1e-5)),
    }
    if details:
        report.update(details)
    (out / "checkpoint_reload_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
