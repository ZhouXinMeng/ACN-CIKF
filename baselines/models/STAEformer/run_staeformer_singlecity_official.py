from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _repo_root() -> "Path":
    """Locate the repository root (the folder that contains repo_paths.py)."""
    _here = Path(__file__).resolve()
    for _cand in _here.parents:
        if (_cand / "repo_paths.py").is_file():
            return _cand
    raise RuntimeError("repository root not found above %s" % _here)


_torch_load = torch.load


def _torch_load_compat(*args, **kwargs):
    kwargs.pop("weights_only", None)
    return _torch_load(*args, **kwargs)


torch.load = _torch_load_compat

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
MTPB_RUNTIME_ROOT = _repo_root() / "framework"
if str(MTPB_RUNTIME_ROOT) not in sys.path:
    sys.path.insert(0, str(MTPB_RUNTIME_ROOT))

try:
    import zoneinfo  # noqa: F401
except ModuleNotFoundError:
    import types
    from datetime import timezone

    shim = types.ModuleType("zoneinfo")

    def _zone_info(_name):
        return timezone.utc

    shim.ZoneInfo = _zone_info
    sys.modules["zoneinfo"] = shim

from canonical_mainmodel_runtime import validate_feature_schema, validate_station_order, validate_window_counts  # noqa: E402
from common.canonical_protocol import canonical_file_hashes, load_mainmodel_manifest  # noqa: E402
from spatiotemporal_baselines.adapters.staeformer_adapter import STAEformerAdapter  # noqa: E402
from spatiotemporal_baselines.core.city_loader import build_city_bundle, make_city_loader  # noqa: E402
from spatiotemporal_baselines.core.data_protocol import SpatiotemporalProtocol  # noqa: E402
from spatiotemporal_baselines.official_integrity import check_official_integrity  # noqa: E402
from spatiotemporal_baselines.trainers._transfer_utils import pollutant_metrics  # noqa: E402


class Logger:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("w", encoding="utf-8")

    def log(self, msg: str):
        print(msg, flush=True)
        self.file.write(str(msg) + "\n")
        self.file.flush()

    def close(self):
        self.file.close()


def parse_args():
    p = argparse.ArgumentParser(description="Official-style single-city STAEformer runner for Beijing.")
    p.add_argument("--mode", choices=["dry_run", "smoke", "train_validate", "aggregate_validation", "final_test"], required=True)
    p.add_argument("--run_tag", default="STAEFORMER_SINGLECITY_BEIJING_SEED2026")
    p.add_argument("--output_dir", default=str(ROOT / "outputs" / "STAEFORMER_SINGLECITY_BEIJING_SEED2026"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--target_city", default="北京")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--lag", type=int, default=24)
    p.add_argument("--pre_len", type=int, default=24)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--early_stop_patience", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--learning_rate", type=float, default=0.001)
    p.add_argument("--weight_decay", type=float, default=0.0005)
    p.add_argument("--eps", type=float, default=1e-8)
    p.add_argument("--milestones", default="15,30,50")
    p.add_argument("--lr_decay_rate", type=float, default=0.1)
    p.add_argument("--clip_grad", type=float, default=5.0)
    p.add_argument("--loss", choices=["huber", "masked_mae"], default="huber")
    p.add_argument("--huber_delta", type=float, default=0.5)
    p.add_argument("--timestamp_semantics", default="local")
    p.add_argument("--max_epochs_override", type=int, default=0)
    p.add_argument("--train_max_batches", type=int, default=0)
    p.add_argument("--val_max_batches", type=int, default=0)
    p.add_argument("--test_max_batches", type=int, default=0)
    p.add_argument("--require_best_locked", action="store_true")
    return p.parse_args()


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def atomic_write_json(data: Any, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    tmp.write_text(json.dumps(to_jsonable(data), ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_csv(rows: list[dict[str, Any]], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: to_jsonable(v) for k, v in row.items()})
    os.replace(tmp, path)


def file_sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_singlecity_evidence(path: Path, args, bundle, history: list[dict[str, Any]], best_epoch: int, best_val_loss: float) -> dict[str, Any]:
    raw = {args.target_city: bundle}
    window_report = validate_window_counts(raw)
    schema_report = validate_feature_schema()
    station_report = validate_station_order(raw)
    manifest = load_mainmodel_manifest()
    target_splits = manifest["cities"][args.target_city]["splits"]
    evidence = {
        "model": "staeformer_singlecity_official",
        "formal_stage": "train_validate",
        "training_mode": "singlecity_official",
        "source_cities_used": [],
        "target_city": args.target_city,
        "beijing_test_metrics_computed": False,
        "train_split": "1-8",
        "val_split": "9",
        "test_split": "10-12",
        "target_window_counts": {
            "target_train": int(target_splits["target_train"]["valid_window_count"]),
            "target_val": int(target_splits["target_val"]["valid_window_count"]),
            "target_test": int(target_splits["target_test"]["valid_window_count"]),
        },
        "canonical_file_hashes": canonical_file_hashes(),
        "window_preflight_pass": bool(window_report["passed"]),
        "feature_preflight_pass": bool(schema_report["passed"]),
        "station_preflight_pass": bool(station_report["passed"]),
        "preflight_reports": {
            "window_counts": window_report,
            "feature_schema": schema_report,
            "station_order": station_report,
        },
        "scaler_protocol": "target_train_only",
        "scaler_fit_city": args.target_city,
        "scaler_fit_split": "target_train",
        "scaler_fit_called": True,
        "private_split_logic_called": False,
        "normalization": "target_train",
        "loss": args.loss,
        "optimizer": "Adam",
        "scheduler": "MultiStepLR",
        "best_epoch": int(best_epoch),
        "actual_epochs": int(len(history)),
        "best_val_loss": float(best_val_loss),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(evidence), ensure_ascii=False, indent=2), encoding="utf-8")
    return evidence


def iter_loader(loader, max_batches: int):
    for i, batch in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        yield i, batch


def batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def inverse_pollutants(tensor: torch.Tensor, scaler, var_dim: int) -> torch.Tensor:
    mean = torch.tensor(scaler.mean[:var_dim], dtype=torch.float32, device=tensor.device).view(1, 1, var_dim, 1)
    std = torch.tensor(scaler.std[:var_dim], dtype=torch.float32, device=tensor.device).view(1, 1, var_dim, 1)
    return tensor * std + mean


def masked_mae_loss(pred_real: torch.Tensor, target_real: torch.Tensor, station_mask: torch.Tensor) -> torch.Tensor:
    valid = station_mask.view(station_mask.shape[0], station_mask.shape[1], 1, 1).to(pred_real)
    denom = valid.sum().clamp_min(1.0) * pred_real.shape[2] * pred_real.shape[3]
    return (torch.abs(pred_real - target_real) * valid).sum() / (denom + 1e-8)


def huber_loss(pred_real: torch.Tensor, target_real: torch.Tensor, station_mask: torch.Tensor, delta: float) -> torch.Tensor:
    raw = torch.nn.functional.huber_loss(pred_real, target_real, delta=delta, reduction="none")
    valid = station_mask.view(station_mask.shape[0], station_mask.shape[1], 1, 1).to(raw)
    denom = valid.sum().clamp_min(1.0) * pred_real.shape[2] * pred_real.shape[3]
    return (raw * valid).sum() / (denom + 1e-8)


def compute_loss(args, pred_real: torch.Tensor, target_real: torch.Tensor, station_mask: torch.Tensor) -> torch.Tensor:
    if args.loss == "masked_mae":
        return masked_mae_loss(pred_real, target_real, station_mask)
    return huber_loss(pred_real, target_real, station_mask, args.huber_delta)


def evaluate(model, loader, bundle, args, device, save_path: Path | None = None) -> tuple[list[dict[str, Any]], float, int]:
    model.eval()
    pred_chunks, target_chunks, mask_chunks, timestamps = [], [], [], []
    total_loss = 0.0
    total_count = 0
    with torch.no_grad():
        for _, batch in iter_loader(loader, int(getattr(args, "val_max_batches", 0) or 0) if save_path is None else int(getattr(args, "test_max_batches", 0) or 0)):
            batch = batch_to_device(batch, device)
            out = model(batch)
            pred_real = inverse_pollutants(out["prediction"], bundle["scaler"], args.var_dim)
            target_real = inverse_pollutants(batch["target"], bundle["scaler"], args.var_dim)
            loss = compute_loss(args, pred_real, target_real, batch["station_mask"])
            valid_count = int(batch["station_mask"].sum().item()) * args.var_dim * args.pre_len
            total_loss += float(loss.cpu()) * valid_count
            total_count += valid_count
            pred_chunks.append(pred_real.cpu().numpy())
            target_chunks.append(target_real.cpu().numpy())
            mask_chunks.append(batch["station_mask"].cpu().numpy())
            timestamps.extend(batch["future_timestamps"])
    pred_metric = np.concatenate(pred_chunks, axis=0)
    target_metric = np.concatenate(target_chunks, axis=0)
    mask = np.concatenate(mask_chunks, axis=0)
    rows = pollutant_metrics(pred_metric, target_metric, mask, list(args.pollutants))
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        pred_save = np.transpose(pred_metric, (0, 1, 3, 2))
        target_save = np.transpose(target_metric, (0, 1, 3, 2))
        target_mask = np.broadcast_to(mask[:, :, None, None] > 0, target_save.shape).astype(np.float32)
        np.savez_compressed(save_path, prediction=pred_save, target=target_save, target_mask=target_mask, station_mask=mask, timestamps=np.asarray(timestamps, dtype=object), station_order=np.asarray(bundle["station_order"], dtype=object))
    return rows, total_loss / max(total_count, 1), int(pred_metric.shape[0])


def make_protocol(args):
    protocol = SpatiotemporalProtocol(
        source_cities=(),
        target_city=args.target_city,
        lag=args.lag,
        pre_len=args.pre_len,
        seed=args.seed,
        pretrain_epochs=0,
        finetune_epochs=args.epochs,
        early_stop_patience=args.early_stop_patience,
        batch_size=args.batch_size,
        ft_batch_size=args.batch_size,
        normalization="target_train",
        timestamp_semantics=args.timestamp_semantics,
        huber_delta=args.huber_delta,
    )
    return protocol


def prepare(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    check_official_integrity(["STAEformer"])
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    protocol = make_protocol(args)
    bundle = build_city_bundle(protocol, args.target_city, scaler=None)
    args.var_dim = protocol.var_dim
    args.pollutants = protocol.pollutants
    model = STAEformerAdapter(bundle["data"].shape[1], len(protocol.features), protocol.var_dim, protocol.lag, protocol.pre_len).to(device)
    loaders = {
        "train": make_city_loader(bundle["train"], args.batch_size, True),
        "val": make_city_loader(bundle["val"], args.batch_size, False),
        "test": make_city_loader(bundle["test"], args.batch_size, False),
    }
    return protocol, bundle, model, loaders, device


def train_validate(args):
    out_dir = Path(args.output_dir)
    logger = Logger(out_dir / "train.log")
    try:
        protocol, bundle, model, loaders, device = prepare(args)
        logger.log(f"[Data] city={args.target_city} nodes={bundle['data'].shape[1]} train={len(bundle['train'])} val={len(bundle['val'])} test={len(bundle['test'])}")
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay, eps=args.eps)
        milestones = [int(x) for x in args.milestones.split(",") if x.strip()]
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=args.lr_decay_rate)
        epochs = min(args.epochs, args.max_epochs_override) if args.max_epochs_override else args.epochs
        best_val = float("inf")
        best_epoch = 0
        patience = 0
        history = []
        ckpt = out_dir / "checkpoints" / "best_model.pth"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        for epoch in range(1, epochs + 1):
            model.train()
            train_losses = []
            for _, batch in iter_loader(loaders["train"], args.train_max_batches):
                batch = batch_to_device(batch, device)
                optimizer.zero_grad(set_to_none=True)
                out = model(batch)
                pred_real = inverse_pollutants(out["prediction"], bundle["scaler"], protocol.var_dim)
                target_real = inverse_pollutants(batch["target"], bundle["scaler"], protocol.var_dim)
                loss = compute_loss(args, pred_real, target_real, batch["station_mask"])
                loss.backward()
                if args.clip_grad:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
                optimizer.step()
                train_losses.append(float(loss.detach().cpu()))
            scheduler.step()
            val_rows, val_loss, val_windows = evaluate(model, loaders["val"], bundle, args, device)
            is_best = val_loss < best_val - 1e-8
            if is_best:
                best_val = val_loss
                best_epoch = epoch
                patience = 0
                torch.save({"model_state_dict": model.state_dict(), "best_epoch": epoch, "best_val_loss": best_val, "args": vars(args)}, ckpt)
            else:
                patience += 1
            train_loss = float(np.mean(train_losses)) if train_losses else float("nan")
            history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "is_best": is_best, "early_stop_counter": patience, "learning_rate": optimizer.param_groups[0]["lr"], "val_windows": val_windows})
            logger.log(f"[Train] epoch={epoch} train_loss={train_loss:.6f} val_loss={val_loss:.6f} best_epoch={best_epoch}")
            if patience >= args.early_stop_patience:
                break
        payload = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(payload["model_state_dict"])
        val_rows, val_loss, val_windows = evaluate(model, loaders["val"], bundle, args, device, out_dir / "predictions" / "validation_best_staeformer_singlecity.npz")
        metric_rows = [{"model": "STAEformer", "training_mode": "singlecity_official", "best_checkpoint": str(ckpt), "beijing_test_used": False, "validation_windows": val_windows, **row} for row in val_rows]
        atomic_write_csv(metric_rows, out_dir / "metrics" / "aggregate_validation" / "validation_metrics_staeformer_singlecity_best.csv")
        atomic_write_csv(history, out_dir / "metrics" / "train_history.csv")
        evidence = write_singlecity_evidence(out_dir / "runtime_protocol_evidence.json", args, bundle, history, best_epoch, best_val)
        report = {
            "train_validate_complete": True,
            "model": "STAEformer",
            "training_mode": "singlecity_official",
            "run_tag": args.run_tag,
            "best_epoch": best_epoch,
            "actual_epochs": len(history),
            "best_val_loss": best_val,
            "validation": metric_rows,
            "canonical_evidence": evidence,
            "beijing_test_metrics_computed": False,
        }
        atomic_write_json(report, out_dir / "metrics" / "experiment_result.json")
        atomic_write_json({"model": "STAEformer", "training_mode": "singlecity_official", "run_tag": args.run_tag, "train_validate_complete": True, "final_test_complete": False, "beijing_test_metrics_computed": False, "best_checkpoint": str(ckpt), "aggregate_validation": str(out_dir / "metrics" / "aggregate_validation" / "validation_metrics_staeformer_singlecity_best.csv"), "canonical_evidence": evidence}, out_dir / "state" / "formal_run_state.json")
        return report
    finally:
        logger.close()


def aggregate_validation(args):
    out_dir = Path(args.output_dir)
    report = json.loads((out_dir / "metrics" / "experiment_result.json").read_text(encoding="utf-8"))
    atomic_write_csv(report["validation"], out_dir / "metrics" / "aggregate_validation" / "validation_metrics_staeformer_singlecity_best.csv")
    return {"aggregate_validation_complete": True, "rows": report["validation"]}


def final_test(args):
    if not args.require_best_locked:
        raise RuntimeError("final_test requires --require_best_locked.")
    out_dir = Path(args.output_dir)
    protocol, bundle, model, loaders, device = prepare(args)
    ckpt = out_dir / "checkpoints" / "best_model.pth"
    payload = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    rows, test_loss, test_windows = evaluate(model, loaders["test"], bundle, args, device, out_dir / "predictions" / "test_predictions_staeformer_singlecity_final.npz")
    metric_rows = [{"model": "STAEformer", "training_mode": "singlecity_official", "best_checkpoint": str(ckpt), "checkpoint_sha256": file_sha256(ckpt), "beijing_test_used": True, "test_windows": test_windows, **row} for row in rows]
    atomic_write_csv(metric_rows, out_dir / "metrics" / "aggregate_test" / "test_metrics_staeformer_singlecity_final.csv")
    state_path = out_dir / "state" / "formal_run_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    state["final_test_complete"] = True
    state["beijing_test_metrics_computed"] = True
    state["aggregate_test"] = str(out_dir / "metrics" / "aggregate_test" / "test_metrics_staeformer_singlecity_final.csv")
    state["test_loss"] = test_loss
    atomic_write_json(state, state_path)
    return {"final_test_complete": True, "test_loss": test_loss, "metrics": metric_rows}


def dry_run(args):
    args.max_epochs_override = 1
    args.train_max_batches = 1
    args.val_max_batches = 1
    return train_validate(args)


def smoke(args):
    return dry_run(args)


def main():
    args = parse_args()
    if args.mode == "dry_run":
        report = dry_run(args)
    elif args.mode == "smoke":
        report = smoke(args)
    elif args.mode == "train_validate":
        report = train_validate(args)
    elif args.mode == "aggregate_validation":
        report = aggregate_validation(args)
    elif args.mode == "final_test":
        report = final_test(args)
    else:
        raise RuntimeError(args.mode)
    print(json.dumps(to_jsonable(report), ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
