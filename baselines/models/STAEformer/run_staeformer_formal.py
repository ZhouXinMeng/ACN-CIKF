from __future__ import annotations


def _repo_root() -> "Path":
    """Locate the repository root (the folder that contains repo_paths.py)."""
    _here = Path(__file__).resolve()
    for _cand in _here.parents:
        if (_cand / "repo_paths.py").is_file():
            return _cand
    raise RuntimeError("repository root not found above %s" % _here)


# --- repository bootstrap (keeps model/framework imports working) ---
import sys as _sys
from pathlib import Path as _Path

_root_dir = next((_c for _c in _Path(__file__).resolve().parents
                  if (_c / "repo_paths.py").is_file()), None)
if _root_dir is not None:
    if str(_root_dir) not in _sys.path:
        _sys.path.append(str(_root_dir))
    import repo_paths as _repo_paths

    _repo_paths.bootstrap()
# --- end bootstrap ---

import argparse
import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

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

from spatiotemporal_baselines.model_registry import MODEL_REGISTRY  # noqa: E402
from spatiotemporal_baselines.official_integrity import check_official_integrity  # noqa: E402
from spatiotemporal_baselines.trainers._transfer_utils import _loader_iter, _max_batches, _save_predictions_npz, pollutant_metrics  # noqa: E402
from canonical_mainmodel_runtime import save_runtime_protocol_evidence  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="STAEformer formal comparison runner.")
    p.add_argument("--mode", choices=["dry_run", "smoke", "train_validate", "aggregate_validation", "final_test"], required=True)
    p.add_argument("--run_tag", default="STAEFORMER_4P_FORMAL_SEED2026")
    p.add_argument("--output_dir", default=str(ROOT / "outputs" / "STAEFORMER_4P_FORMAL_SEED2026"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--source_cities", default="宜宾,伦敦,武汉")
    p.add_argument("--target_city", default="北京")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--lag", type=int, default=24)
    p.add_argument("--pre_len", type=int, default=24)
    p.add_argument("--pretrain_epochs", type=int, default=50)
    p.add_argument("--finetune_epochs", type=int, default=50)
    p.add_argument("--early_stop_patience", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--ft_batch_size", type=int, default=8)
    p.add_argument("--normalization", default="source_global")
    p.add_argument("--timestamp_semantics", default="local")
    p.add_argument("--finetune_trainable", default="all")
    p.add_argument("--pretrain_max_batches", type=int, default=0)
    p.add_argument("--finetune_max_batches", type=int, default=0)
    p.add_argument("--val_max_batches", type=int, default=0)
    p.add_argument("--test_max_batches", type=int, default=0)
    p.add_argument("--max_epochs_override", type=int, default=0)
    p.add_argument("--require_all_best_locked", action="store_true")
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


def make_trainer(args):
    entry = MODEL_REGISTRY["staeformer"]
    check_official_integrity(["STAEformer"])
    cli_args = argparse.Namespace(**vars(args))
    cli_args.models = "staeformer"
    cli_args.experiment_mode = "multisource_pretrain_finetune"
    trainer = entry["trainer"](cli_args, entry)
    return trainer


def copy_run_dir(src: Path, dst: Path):
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        target = dst / item.name
        if item.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)


def validation_metrics_from_trainer(trainer, out_dir: Path) -> list[dict[str, Any]]:
    trainer.load_best_finetune_checkpoint()
    trainer.target_model.eval()
    pred_chunks, target_chunks, mask_chunks, timestamps = [], [], [], []
    with torch.no_grad():
        for _, batch in _loader_iter(trainer.loaders["target_val"], _max_batches(trainer.args, "val_max_batches")):
            batch = trainer.batch_to_device(batch)
            out = trainer.target_model(batch)
            pred_real = trainer.inverse_pollutants(out["prediction"], trainer.target_bundle["scaler"])
            target_real = trainer.inverse_pollutants(batch["target"], trainer.target_bundle["scaler"])
            pred_chunks.append(pred_real.cpu().numpy())
            target_chunks.append(target_real.cpu().numpy())
            mask_chunks.append(batch["station_mask"].cpu().numpy())
            timestamps.extend(batch["future_timestamps"])
    pred_metric = np.concatenate(pred_chunks, axis=0)
    target_metric = np.concatenate(target_chunks, axis=0)
    mask = np.concatenate(mask_chunks, axis=0)
    rows = pollutant_metrics(pred_metric, target_metric, mask, list(trainer.protocol.pollutants))

    pred_save = np.transpose(pred_metric, (0, 1, 3, 2))
    target_save = np.transpose(target_metric, (0, 1, 3, 2))
    target_mask = np.broadcast_to(mask[:, :, None, None] > 0, target_save.shape).astype(np.float32)
    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(pred_dir / "validation_best_staeformer.npz", prediction=pred_save, target=target_save, target_mask=target_mask, station_mask=mask, timestamps=np.asarray(timestamps, dtype=object), station_order=np.asarray(trainer.target_bundle["station_order"], dtype=object))
    return [{"model": "STAEformer", "training_mode": "transfer", "best_checkpoint": str(out_dir / "checkpoints" / "finetune_best_model.pth"), "beijing_test_used": False, "validation_windows": int(pred_metric.shape[0]), **row} for row in rows]


def write_train_validate_evidence(trainer, out_dir: Path, transfer_report: dict[str, Any]) -> dict[str, Any]:
    raw = {**trainer.source_bundles, trainer.protocol.target_city: trainer.target_bundle}
    evidence = save_runtime_protocol_evidence(
        out_dir / "runtime_protocol_evidence.json",
        model="staeformer",
        raw=raw,
        scaler_fit_called=False,
        private_split_logic_called=False,
        extra={
            "formal_stage": "train_validate",
            "beijing_test_metrics_computed": False,
            "source_cities": list(trainer.protocol.source_cities),
            "target_city": trainer.protocol.target_city,
            "train_split": "1-8",
            "val_split": "9",
            "test_split": "10-12",
            "requested_pretrain_epochs": int(trainer.protocol.pretrain_epochs),
            "actual_pretrain_epochs": int(getattr(trainer, "actual_pretrain_epochs", 0)),
            "best_pretrain_epoch": int(getattr(trainer, "best_pretrain_epoch", 0)),
            "requested_finetune_epochs": int(trainer.protocol.finetune_epochs),
            "actual_finetune_epochs": int(getattr(trainer, "actual_finetune_epochs", 0)),
            "best_finetune_epoch": int(getattr(trainer, "best_finetune_epoch", 0)),
            "best_target_val_mae": float(getattr(trainer, "best_target_val_mae", 0.0)),
            "transfer_loaded_shared_parameter_count": int(transfer_report.get("loaded_shared_parameter_count", 0)),
            "city_specific_parameter_count": int(transfer_report.get("city_specific_parameter_count", 0)),
        },
    )
    return evidence


def train_validate(args):
    trainer = make_trainer(args)
    out_dir = Path(args.output_dir)
    try:
        trainer.set_seed()
        trainer.prepare_city_data()
        trainer.build_source_models()
        trainer.identify_parameter_groups()
        trainer.tie_source_shared_parameters()
        trainer.pretrain_sources()
        trainer.load_best_pretrain_checkpoint()
        trainer.build_target_model()
        transfer_report = trainer.transfer_to_target()
        trainer.finetune_target()
        copy_run_dir(trainer.run_dir, out_dir)
        (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_dir / "pretrain_best_model.pth", out_dir / "checkpoints" / "pretrain_best_model.pth")
        shutil.copy2(out_dir / "finetune_best_model.pth", out_dir / "checkpoints" / "finetune_best_model.pth")
        val_rows = validation_metrics_from_trainer(trainer, out_dir)
        atomic_write_csv(val_rows, out_dir / "metrics" / "aggregate_validation" / "validation_metrics_staeformer_four_pollutants_best.csv")
        evidence = write_train_validate_evidence(trainer, out_dir, transfer_report)
        report = {
            "train_validate_complete": True,
            "model": "STAEformer",
            "run_tag": args.run_tag,
            "transfer_report": transfer_report,
            "best_pretrain_epoch": getattr(trainer, "best_pretrain_epoch", None),
            "actual_pretrain_epochs": getattr(trainer, "actual_pretrain_epochs", None),
            "best_finetune_epoch": getattr(trainer, "best_finetune_epoch", None),
            "actual_finetune_epochs": getattr(trainer, "actual_finetune_epochs", None),
            "best_target_val_mae": getattr(trainer, "best_target_val_mae", None),
            "validation": val_rows,
            "canonical_evidence": evidence,
            "beijing_test_metrics_computed": False,
        }
        atomic_write_json(report, out_dir / "metrics" / "experiment_result.json")
        atomic_write_json({"model": "STAEformer", "run_tag": args.run_tag, "train_validate_complete": True, "final_test_complete": False, "beijing_test_metrics_computed": False, "aggregate_validation": str(out_dir / "metrics" / "aggregate_validation" / "validation_metrics_staeformer_four_pollutants_best.csv"), "canonical_evidence": evidence}, out_dir / "state" / "formal_run_state.json")
        return report
    finally:
        try:
            trainer.logger.close()
        except Exception:
            pass


def aggregate_validation(args):
    out_dir = Path(args.output_dir)
    report = json.loads((out_dir / "metrics" / "experiment_result.json").read_text(encoding="utf-8"))
    rows = report["validation"]
    atomic_write_csv(rows, out_dir / "metrics" / "aggregate_validation" / "validation_metrics_staeformer_four_pollutants_best.csv")
    return {"aggregate_validation_complete": True, "rows": rows}


def final_test(args):
    if not args.require_all_best_locked:
        raise RuntimeError("final_test requires --require_all_best_locked.")
    trainer = make_trainer(args)
    out_dir = Path(args.output_dir)
    try:
        trainer.set_seed()
        trainer.prepare_city_data()
        trainer.build_target_model()
        ckpt = out_dir / "checkpoints" / "finetune_best_model.pth"
        payload = torch.load(ckpt, map_location=trainer.device, weights_only=False)
        trainer.target_model.load_state_dict(payload["model_state_dict"])
        rows = trainer.evaluate_target()
        pred_src = trainer.run_dir / "predictions.npz"
        pred_dst = out_dir / "predictions" / "test_predictions_staeformer_four_pollutants_final.npz"
        pred_dst.parent.mkdir(parents=True, exist_ok=True)
        if pred_src.exists():
            shutil.copy2(pred_src, pred_dst)
        test_windows = 0
        if pred_dst.exists():
            with np.load(pred_dst, allow_pickle=True) as data:
                test_windows = int(data["prediction"].shape[0])
        metric_rows = [{"model": "STAEformer", "training_mode": "transfer", "best_checkpoint": str(ckpt), "checkpoint_sha256": file_sha256(ckpt), "beijing_test_used": True, "test_windows": test_windows, **row} for row in rows]
        atomic_write_csv(metric_rows, out_dir / "metrics" / "aggregate_test" / "test_metrics_staeformer_four_pollutants_final.csv")
        state_path = out_dir / "state" / "formal_run_state.json"
        state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
        state["final_test_complete"] = True
        state["beijing_test_metrics_computed"] = True
        state["aggregate_test"] = str(out_dir / "metrics" / "aggregate_test" / "test_metrics_staeformer_four_pollutants_final.csv")
        atomic_write_json(state, state_path)
        return {"final_test_complete": True, "metrics": metric_rows}
    finally:
        try:
            trainer.logger.close()
        except Exception:
            pass


def dry_run(args):
    args.max_epochs_override = 1
    args.pretrain_max_batches = 1
    args.finetune_max_batches = 1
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
