from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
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


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = _repo_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Airformer.adapters.airformer_adapter import AirFormerAdapter  # noqa: E402
from Airformer.core.checkpoint import load_checkpoint  # noqa: E402
from Airformer.core.city_loader import (  # noqa: E402
    AirFormerWindowDataset,
    fit_target_train_scaler,
    inverse_pollutants_tensor,
    load_city_arrays,
    make_loader,
)
from Airformer.core.data_protocol import AirFormerProtocol  # noqa: E402
from Airformer.core.logger import EarlyStopping, TrainLogger  # noqa: E402
from Airformer.core.losses import finite_gradients  # noqa: E402
from Airformer.core.metrics import pollutant_metrics  # noqa: E402
from Airformer.official_integrity import check_official_integrity  # noqa: E402
from Airformer.preprocess.audit_official_contract import audit_contract  # noqa: E402
from Airformer.trainers.airformer_official_loss import AirFormerOfficialLoss, AirFormerOfficialLossConfig  # noqa: E402
from canonical_mainmodel_runtime import (  # noqa: E402
    validate_feature_schema,
    validate_station_order,
    validate_window_counts,
)
from common.canonical_protocol import canonical_file_hashes, load_mainmodel_manifest  # noqa: E402
from phase5_canonical_artifacts import write_checkpoint_info, write_checkpoint_reload_report, write_metric_artifacts  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Official-style single-city AirFormer runner for Beijing.")
    p.add_argument("--mode", choices=["dry_run", "smoke", "train_validate", "aggregate_validation", "final_test"], required=True)
    p.add_argument("--run_tag", default="AIRFORMER_SINGLECITY_BEIJING_SEED2026")
    p.add_argument("--output_dir", default=str(ROOT / "outputs" / "AIRFORMER_SINGLECITY_BEIJING_SEED2026"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--target_city", default="北京")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--lag", type=int, default=24)
    p.add_argument("--pre_len", type=int, default=24)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--early_stop_patience", type=int, default=10)
    p.add_argument("--early_stop_min_delta", type=float, default=0.0)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--learning_rate", type=float, default=5e-4)
    p.add_argument("--dartboard", default="50_200")
    p.add_argument("--weather_category_mode", default="constant_available_unknown")
    p.add_argument("--timestamp_semantics", default="local")
    p.add_argument("--eval_mc_samples", type=int, default=10)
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
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_protocol(args):
    return AirFormerProtocol(
        lag=args.lag,
        pre_len=args.pre_len,
        batch_size=args.batch_size,
        ft_batch_size=args.batch_size,
        seed=args.seed,
        normalization="target_train",
    )


def prepare(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    integrity = check_official_integrity()
    contract = audit_contract(write_files=True)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    protocol = build_protocol(args)
    arrays = {
        args.target_city: load_city_arrays(
            args.target_city,
            dartboard=args.dartboard,
            weather_category_mode=args.weather_category_mode,
            timestamp_semantics=args.timestamp_semantics,
            force_rebuild=False,
        )
    }
    scaler = fit_target_train_scaler(arrays[args.target_city], protocol)
    datasets = {
        split: AirFormerWindowDataset(arrays[args.target_city], scaler, split, protocol, allow_history_cross_split=False)
        for split in ("train", "val", "test")
    }
    loaders = {split: make_loader(ds, args.batch_size, shuffle=(split == "train")) for split, ds in datasets.items()}
    model = AirFormerAdapter(
        arrays[args.target_city]["artifact_dir"],
        device=device,
        seq_len=args.lag,
        horizon=args.pre_len,
        output_dim=4,
    )
    return protocol, arrays, scaler, loaders, model, device, integrity, contract


def move_batch(batch, device):
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


def iter_loader(loader, max_batches: int):
    for i, batch in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        yield batch


def loss_terms(loss_fn, model, batch, scaler):
    out = model(batch)
    return loss_fn(
        out["prediction"],
        batch["target"],
        out["reconstruction"],
        batch["history_input"],
        out["kl_loss"],
        scaler=scaler,
        target_mask=batch["target_mask"],
        history_observation_mask=batch["history_observation_mask"],
    )


def train_epoch(model, loader, optimizer, loss_fn, scaler, device, max_batches=0):
    model.train()
    sums: dict[str, float] = {}
    steps = 0
    for batch in iter_loader(loader, max_batches):
        batch = move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        terms = loss_terms(loss_fn, model, batch, scaler)
        terms["total_loss"].backward()
        if not finite_gradients(model):
            raise FloatingPointError("AirFormer gradient contains NaN/Inf.")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        steps += 1
        for key, value in terms.items():
            if key == "valid_prediction_count":
                continue
            sums[key] = sums.get(key, 0.0) + float(value.detach().cpu())
    return {key: value / max(steps, 1) for key, value in sums.items()} if steps else {"total_loss": float("nan")}


@torch.no_grad()
def validate(model, loader, loss_fn, scaler, device, max_batches=0):
    model.eval()
    weighted = {"prediction": 0.0, "total": 0.0, "reconstruction": 0.0, "kl": 0.0}
    valid_count = 0.0
    for batch in iter_loader(loader, max_batches):
        batch = move_batch(batch, device)
        terms = loss_terms(loss_fn, model, batch, scaler)
        count = float(terms["valid_prediction_count"].detach().cpu().item())
        if count <= 0:
            continue
        valid_count += count
        weighted["prediction"] += float(terms["prediction_loss_real_scale"].detach().cpu()) * count
        weighted["total"] += float(terms["total_loss"].detach().cpu()) * count
        weighted["reconstruction"] += float(terms["reconstruction_loss_normalized_scale"].detach().cpu()) * count
        weighted["kl"] += float(terms["kl_loss"].detach().cpu()) * count
    return {
        "prediction_mae": weighted["prediction"] / max(valid_count, 1.0),
        "total_objective": weighted["total"] / max(valid_count, 1.0),
        "reconstruction_loss": weighted["reconstruction"] / max(valid_count, 1.0),
        "kl_loss": weighted["kl"] / max(valid_count, 1.0),
        "valid_count": int(valid_count),
    }


@torch.no_grad()
def evaluate(model, loader, scaler, args, device, save_path: Path | None):
    model.eval()
    preds, targets, masks, raw_ts, local_ts = [], [], [], [], []
    samples = max(1, int(args.eval_mc_samples))
    max_batches = args.test_max_batches if save_path and "test" in save_path.name else args.val_max_batches
    for batch in iter_loader(loader, max_batches):
        batch = move_batch(batch, device)
        mc = [model(batch)["prediction"] for _ in range(samples)]
        pred_norm = torch.stack(mc, dim=0).mean(dim=0)
        pred = inverse_pollutants_tensor(pred_norm, scaler, 4, variable_dim=2).cpu().numpy()
        target = inverse_pollutants_tensor(batch["target"], scaler, 4, variable_dim=2).cpu().numpy()
        target_mask = batch["target_mask"].cpu().numpy()
        preds.append(pred)
        targets.append(target)
        masks.append(target_mask)
        raw_ts.extend(batch["raw_future_timestamps"])
        local_ts.extend(batch["local_future_timestamps"])
    pred = np.concatenate(preds, axis=0)
    target = np.concatenate(targets, axis=0)
    target_mask = np.concatenate(masks, axis=0)
    rows = pollutant_metrics(pred, target, target_mask, ["PM2.5", "PM10", "O3", "NO2"])
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        pred_saved = np.transpose(pred, (0, 1, 3, 2))
        target_saved = np.transpose(target, (0, 1, 3, 2))
        mask_saved = np.transpose(target_mask, (0, 1, 3, 2))
        np.savez_compressed(
            save_path,
            prediction=pred_saved,
            target=target_saved,
            target_mask=mask_saved,
            station_mask=np.ones((pred.shape[0], pred.shape[1]), dtype=np.float32),
            raw_timestamps=np.asarray(raw_ts, dtype=object),
            local_timestamps=np.asarray(local_ts, dtype=object),
            timestamps=np.asarray(local_ts, dtype=object),
            timestamps_future=np.asarray(local_ts, dtype=object),
        )
    return rows, int(pred.shape[0])


def write_evidence(path, args, arrays, scaler, history, best_epoch, best_val, integrity, contract):
    raw = arrays
    window_report = validate_window_counts(raw)
    schema_report = validate_feature_schema()
    station_report = validate_station_order(raw)
    manifest = load_mainmodel_manifest()
    splits = manifest["cities"][args.target_city]["splits"]
    evidence = {
        "model": "airformer_singlecity_official",
        "formal_stage": "train_validate",
        "training_mode": "singlecity_official",
        "source_cities_used": [],
        "target_city": args.target_city,
        "beijing_test_metrics_computed": False,
        "train_split": "1-8",
        "val_split": "9",
        "test_split": "10-12",
        "target_window_counts": {
            "target_train": int(splits["target_train"]["valid_window_count"]),
            "target_val": int(splits["target_val"]["valid_window_count"]),
            "target_test": int(splits["target_test"]["valid_window_count"]),
        },
        "canonical_file_hashes": canonical_file_hashes(),
        "window_preflight_pass": bool(window_report["passed"]),
        "feature_preflight_pass": bool(schema_report["passed"]),
        "station_preflight_pass": bool(station_report["passed"]),
        "preflight_reports": {"window_counts": window_report, "feature_schema": schema_report, "station_order": station_report},
        "scaler_protocol": "target_train_only",
        "scaler_fit_city": args.target_city,
        "scaler_fit_split": "target_train",
        "normalization": "target_train",
        "scaler": scaler.state_dict(),
        "official_source_modified": bool(integrity["modified"]),
        "official_source_file": contract["official_model_entry"],
        "official_loss": "AirFormer pred_loss + reconstruction_loss + kl_loss",
        "optimizer": "Adam",
        "scheduler": "MultiStepLR",
        "best_epoch": int(best_epoch),
        "actual_epochs": int(len(history)),
        "best_val_loss": float(best_val),
        "early_stop_patience": int(args.early_stop_patience),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(evidence), ensure_ascii=False, indent=2), encoding="utf-8")
    return evidence


def train_validate(args):
    out_dir = Path(args.output_dir)
    logger = TrainLogger(out_dir / "train.log")
    try:
        protocol, arrays, scaler, loaders, model, device, integrity, contract = prepare(args)
        logger.log(f"[Data] city={args.target_city} train={len(loaders['train'].dataset)} val={len(loaders['val'].dataset)} test={len(loaders['test'].dataset)}")
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[3, 6, 9], gamma=0.5)
        loss_fn = AirFormerOfficialLoss(AirFormerOfficialLossConfig(reconstructed_feature_count=4))
        stop = EarlyStopping(args.early_stop_patience, args.early_stop_min_delta)
        epochs = min(args.epochs, args.max_epochs_override) if args.max_epochs_override else args.epochs
        history = []
        ckpt = out_dir / "checkpoints" / "best_model.pth"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        for epoch in range(1, epochs + 1):
            train_terms = train_epoch(model, loaders["train"], optimizer, loss_fn, scaler, device, args.train_max_batches)
            val = validate(model, loaders["val"], loss_fn, scaler, device, args.val_max_batches)
            is_best = stop.step(val["prediction_mae"], epoch)
            if is_best:
                torch.save({"model_state_dict": model.state_dict(), "best_epoch": epoch, "best_val_loss": stop.best, "scaler": scaler.state_dict(), "args": vars(args)}, ckpt)
            history.append({
                "epoch": epoch,
                "train_prediction_loss": train_terms.get("prediction_loss_real_scale"),
                "train_total_loss": train_terms.get("total_loss"),
                "validation_prediction_mae": val["prediction_mae"],
                "validation_total_objective": val["total_objective"],
                "learning_rate": optimizer.param_groups[0]["lr"],
                "is_best": is_best,
                "early_stop_counter": stop.counter,
            })
            logger.log(f"[Train] epoch={epoch} train_total_loss={train_terms.get('total_loss')} target_val_mae={val['prediction_mae']} early_stop_counter={stop.counter}")
            scheduler.step()
            if stop.stopped:
                logger.log(f"[Train] early stopping at epoch={epoch}")
                break
        payload = load_checkpoint(ckpt, map_location=device)
        model.load_state_dict(payload["model_state_dict"])
        rows, val_windows = evaluate(model, loaders["val"], scaler, args, device, out_dir / "predictions" / "validation_best_airformer_singlecity.npz")
        metric_rows = [{"model": "AirFormer", "training_mode": "singlecity_official", "best_checkpoint": str(ckpt), "beijing_test_used": False, "validation_windows": val_windows, **row} for row in rows]
        atomic_write_csv(metric_rows, out_dir / "metrics" / "aggregate_validation" / "validation_metrics_airformer_singlecity_best.csv")
        atomic_write_csv(history, out_dir / "metrics" / "train_history.csv")
        evidence = write_evidence(out_dir / "runtime_protocol_evidence.json", args, arrays, scaler, history, stop.best_epoch, stop.best, integrity, contract)
        write_checkpoint_info(out_dir, {"best_model": ckpt})
        report = {
            "train_validate_complete": True,
            "model": "AirFormer",
            "training_mode": "singlecity_official",
            "run_tag": args.run_tag,
            "best_epoch": stop.best_epoch,
            "actual_epochs": len(history),
            "best_val_loss": stop.best,
            "validation": metric_rows,
            "canonical_evidence": evidence,
            "beijing_test_metrics_computed": False,
        }
        atomic_write_json(report, out_dir / "metrics" / "experiment_result.json")
        atomic_write_json({
            "model": "AirFormer",
            "training_mode": "singlecity_official",
            "run_tag": args.run_tag,
            "train_validate_complete": True,
            "final_test_complete": False,
            "beijing_test_metrics_computed": False,
            "best_checkpoint": str(ckpt),
            "aggregate_validation": str(out_dir / "metrics" / "aggregate_validation" / "validation_metrics_airformer_singlecity_best.csv"),
            "canonical_evidence": evidence,
        }, out_dir / "state" / "formal_run_state.json")
        return report
    finally:
        logger.close()


def aggregate_validation(args):
    out_dir = Path(args.output_dir)
    report = json.loads((out_dir / "metrics" / "experiment_result.json").read_text(encoding="utf-8"))
    atomic_write_csv(report["validation"], out_dir / "metrics" / "aggregate_validation" / "validation_metrics_airformer_singlecity_best.csv")
    return {"aggregate_validation_complete": True, "rows": report["validation"]}


def final_test(args):
    if not args.require_best_locked:
        raise RuntimeError("final_test requires --require_best_locked.")
    out_dir = Path(args.output_dir)
    protocol, arrays, scaler, loaders, model, device, _integrity, _contract = prepare(args)
    ckpt = out_dir / "checkpoints" / "best_model.pth"
    payload = load_checkpoint(ckpt, map_location=device)
    model.load_state_dict(payload["model_state_dict"])
    rows, test_windows = evaluate(model, loaders["test"], scaler, args, device, out_dir / "predictions" / "test_predictions_airformer_singlecity_final.npz")
    metric_rows = [{"model": "AirFormer", "training_mode": "singlecity_official", "best_checkpoint": str(ckpt), "checkpoint_sha256": file_sha256(ckpt), "beijing_test_used": True, "test_windows": test_windows, **row} for row in rows]
    atomic_write_csv(metric_rows, out_dir / "metrics" / "aggregate_test" / "test_metrics_airformer_singlecity_final.csv")
    pred_pack = np.load(out_dir / "predictions" / "test_predictions_airformer_singlecity_final.npz", allow_pickle=True)
    write_metric_artifacts(out_dir / "metrics" / "unified_test", pred_pack["prediction"], pred_pack["target"], pred_pack["target_mask"])
    write_checkpoint_reload_report(out_dir, checkpoint_path=ckpt, loaded_before_test=True, details={"verification_scope": "best_model_loaded_before_singlecity_test"})
    state_path = out_dir / "state" / "formal_run_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    state["final_test_complete"] = True
    state["beijing_test_metrics_computed"] = True
    state["aggregate_test"] = str(out_dir / "metrics" / "aggregate_test" / "test_metrics_airformer_singlecity_final.csv")
    atomic_write_json(state, state_path)
    return {"final_test_complete": True, "metrics": metric_rows}


def dry_run(args):
    args.max_epochs_override = 1
    args.train_max_batches = 1
    args.val_max_batches = 1
    args.test_max_batches = 1
    return train_validate(args)


def main():
    args = parse_args()
    if args.mode in {"dry_run", "smoke"}:
        report = dry_run(args)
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
