from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import torch

from .checkpoint import save_checkpoint, load_checkpoint
from .city_batch_sampler import MultiCityRoundRobinLoader
from .city_loader import CrossCityWindowDataset, load_city_raw, make_loader
from .data_protocol import CrossCityProtocol
from .graph_artifacts import build_graph_artifacts
from .masks import masked_mse, masked_mae
from .metrics import compute_metrics
from .result_writer import write_results
from .canonical_protocol import (
    canonical_file_hashes,
    load_mainmodel_scaler,
    validate_mainmodel_preflight,
)
from .artifact_version import (
    IMPLEMENTATION_VERSION,
    compute_adapter_tree_sha256,
    compute_current_implementation_hash,
)
try:
    from ..official_integrity import check_official_integrity
except ImportError:  # `common` is a top-level package: fall back to the transfer package
    try:
        from crosscity_transfer_baselines.official_integrity import check_official_integrity
    except ImportError:
        check_official_integrity = None
from canonical_mainmodel_runtime import save_runtime_protocol_evidence
from phase5_canonical_artifacts import write_checkpoint_info, write_checkpoint_reload_report, write_metric_artifacts


OFFICIAL_MODEL_NAME = {
    "mtpb": "MTPB",
    "fepcross": "FEPCross",
    "stgfsl": "ST-GFSL",
}


def build_protocol_from_args(args: Namespace) -> CrossCityProtocol:
    def parse_months(text: str) -> tuple[int, ...]:
        return tuple(int(x) for x in str(text).split(",") if str(x).strip())

    return CrossCityProtocol(
        source_cities=tuple(x.strip() for x in args.source_cities.split(",") if x.strip()),
        target_city=args.target_city,
        lag=args.lag,
        pre_len=args.pre_len,
        source_train_months=parse_months(args.source_train_months),
        source_val_months=parse_months(args.source_val_months),
        target_train_months=parse_months(args.target_train_months),
        target_val_months=parse_months(args.target_val_months),
        target_test_months=parse_months(args.target_test_months),
        normalization=args.normalization,
        graph_mode=args.graph_mode,
        graph_k=args.graph_k,
        seed=args.seed,
    )


def prepare_data(protocol: CrossCityProtocol) -> tuple[dict, object]:
    raw = {}
    for city in list(protocol.source_cities) + [protocol.target_city]:
        raw[city] = build_graph_artifacts(load_city_raw(city, protocol), protocol)
    preflight = validate_mainmodel_preflight(raw)
    if not preflight["passed"]:
        failed = [item for item in preflight["checks"] if not item["passed"]]
        raise RuntimeError(f"Canonical main-model preflight failed: {failed[:5]}")
    scaler = load_mainmodel_scaler()
    return raw, scaler


def build_datasets(raw: dict, scaler, protocol: CrossCityProtocol) -> dict[tuple[str, str], CrossCityWindowDataset]:
    datasets = {}
    for city in protocol.source_cities:
        datasets[(city, "train")] = CrossCityWindowDataset(raw[city], scaler, "train", protocol, is_target=False)
        datasets[(city, "val")] = CrossCityWindowDataset(raw[city], scaler, "val", protocol, is_target=False)
    tgt = protocol.target_city
    for split in ("train", "val", "test"):
        datasets[(tgt, split)] = CrossCityWindowDataset(raw[tgt], scaler, split, protocol, is_target=True)
    return datasets


def batch_to_device(batch: dict, device: torch.device) -> dict:
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device) if torch.is_tensor(v) else v
    return out


def adjacency_tensor(raw_city: dict, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(raw_city["normalized_adjacency"], dtype=torch.float32, device=device)


def prediction_loss(pred: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return masked_mse(pred, y, mask)


def real_scale_mae(pred: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, scaler) -> tuple[float, int]:
    pred_real = scaler.inverse_pollutants_tensor(pred, variable_dim=-1)
    y_real = scaler.inverse_pollutants_tensor(y, variable_dim=-1)
    mae = masked_mae(pred_real, y_real, mask)
    return float(mae.detach().cpu()), int(mask.sum().detach().cpu().item())


def train_epoch(model, loaders: dict, raw: dict, scaler, optimizer, device, loss_fn, max_batches: int = 0) -> dict:
    model.train()
    total = 0.0
    count = 0
    for city, batch in MultiCityRoundRobinLoader(loaders, max_batches=max_batches):
        batch = batch_to_device(batch, device)
        adj = adjacency_tensor(raw[city], device)
        optimizer.zero_grad(set_to_none=True)
        output = model(batch, adj, city=city, train_mode=True)
        loss_dict = loss_fn(output, batch, adj)
        loss = loss_dict["total_loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        total += float(loss.detach().cpu())
        count += 1
    return {"train_loss": total / max(count, 1), "batches": count}


@torch.no_grad()
def validate_model(model, loaders: dict, raw: dict, scaler, device, max_batches: int = 0) -> dict:
    model.eval()
    city_results = {}
    weighted = 0.0
    total_count = 0
    for city, loader in loaders.items():
        vals = []
        counts = []
        for idx, batch in enumerate(loader):
            if max_batches and idx >= max_batches:
                break
            batch = batch_to_device(batch, device)
            pred = model(batch, adjacency_tensor(raw[city], device), city=city, train_mode=False)["prediction"]
            mae, valid = real_scale_mae(pred, batch["y"], batch["y_target_mask"], scaler)
            vals.append(mae)
            counts.append(valid)
        city_count = int(sum(counts))
        city_mae = float(np.average(vals, weights=np.maximum(counts, 1))) if vals else float("inf")
        city_results[city] = {"mae": city_mae, "valid_count": city_count}
        weighted += city_mae * city_count
        total_count += city_count
    return {"aggregate_mae": weighted / max(total_count, 1), "cities": city_results, "valid_count": total_count}


@torch.no_grad()
def evaluate_test(model, loader, raw_city: dict, scaler, device, max_batches: int = 0) -> dict:
    model.eval()
    preds, targets, masks, ts_future = [], [], [], []
    for idx, batch in enumerate(loader):
        if max_batches and idx >= max_batches:
            break
        batch = batch_to_device(batch, device)
        pred = model(batch, adjacency_tensor(raw_city, device), city=raw_city["city"], train_mode=False)["prediction"]
        preds.append(scaler.inverse_pollutants_tensor(pred, variable_dim=-1).cpu().numpy())
        targets.append(scaler.inverse_pollutants_tensor(batch["y"], variable_dim=-1).cpu().numpy())
        masks.append(batch["y_target_mask"].cpu().numpy())
        ts_future.append(batch["timestamps_future"].cpu().numpy())
    pred_np = np.concatenate(preds, axis=0)
    target_np = np.concatenate(targets, axis=0)
    mask_np = np.concatenate(masks, axis=0)
    summary = compute_metrics(pred_np, target_np, mask_np)
    return {"prediction": pred_np, "target": target_np, "target_mask": mask_np, "timestamps_future": np.concatenate(ts_future, axis=0), "summary": summary}


def _select_best_epoch_rows(history: list[dict]) -> tuple[dict, dict]:
    source_rows = [row for row in history if str(row.get("stage", "")).startswith(("source", "patch"))]
    target_rows = [row for row in history if str(row.get("stage", "")).startswith("target")]
    source_best_rows = [row for row in source_rows if bool(row.get("is_best"))]
    target_best_rows = [row for row in target_rows if bool(row.get("is_best"))]
    if source_rows and not source_best_rows:
        raise RuntimeError("No source best epoch was recorded.")
    if target_rows and not target_best_rows:
        raise RuntimeError("No target best epoch was recorded.")
    return (
        source_best_rows[-1] if source_best_rows else {},
        target_best_rows[-1] if target_best_rows else {},
    )


def save_standard_outputs(run_dir: Path, model_name: str, display_name: str, args: Namespace, protocol: CrossCityProtocol, scaler, raw, eval_result: dict, history: list[dict], transfer_report: dict, extra_metadata: dict) -> None:
    summary = eval_result["summary"].copy()
    summary.insert(0, "display_name", display_name)
    summary.insert(0, "model", model_name)
    summary.insert(0, "run_tag", args.run_tag)
    source_rows = [row for row in history if str(row.get("stage", "")).startswith(("source", "patch"))]
    target_rows = [row for row in history if str(row.get("stage", "")).startswith("target")]
    best_source, best_target = _select_best_epoch_rows(history)
    metadata = {
        "implementation_version": IMPLEMENTATION_VERSION,
        "implementation_hash": compute_current_implementation_hash(),
        "adapter_tree_sha256": compute_adapter_tree_sha256(),
        "official_python_tree_sha256": "",
        "run_tag": args.run_tag,
        "model_name": model_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": model_name,
        "display_name": display_name,
        "source_cities": list(protocol.source_cities),
        "target_city": protocol.target_city,
        "lag": protocol.lag,
        "pre_len": protocol.pre_len,
        "normalization": protocol.normalization,
        "canonical_protocol": "canonical_mainmodel",
        "canonical_protocol_file_hashes": canonical_file_hashes(),
        "scaler_fit_scope": "canonical_mainmodel_source_train_rows_only",
        "source_global_scaler": scaler.state_dict(),
        "graph_mode": protocol.graph_mode,
        "graph_k": protocol.graph_k,
        "seed": protocol.seed,
        "external_pretraining_used": False,
        "is_smoke_run": any(getattr(args, key, 0) for key in ["max_epochs_override", "source_max_batches", "target_max_batches", "val_max_batches", "test_max_batches"]),
        "actual_source_epochs": len(source_rows),
        "actual_target_epochs": len(target_rows),
        "best_source_epoch": int(best_source.get("epoch", 0) or 0),
        "best_target_epoch": int(best_target.get("epoch", 0) or 0),
        "best_source_validation_metric": best_source.get("validation_mae", best_source.get("validation_objective")),
        "best_target_validation_mae": best_target.get("validation_mae"),
    }
    official_name = OFFICIAL_MODEL_NAME.get(model_name)
    if official_name and check_official_integrity is not None:
        integrity = check_official_integrity([official_name])[0]
        metadata["official_python_tree_sha256"] = integrity["python_tree_sha256"]
    metadata.update(extra_metadata)
    preflight_report = validate_mainmodel_preflight(raw)
    predictions = {
        "prediction": eval_result["prediction"],
        "target": eval_result["target"],
        "target_mask": eval_result["target_mask"],
        "station_mask": np.ones((eval_result["prediction"].shape[0], len(raw[protocol.target_city]["station_order"])), dtype=np.float32),
        "station_order": np.asarray(raw[protocol.target_city]["station_order"], dtype=object),
        "timestamps_future": eval_result["timestamps_future"],
    }
    write_results(run_dir, summary, predictions, metadata, transfer_report, history)
    save_runtime_protocol_evidence(
        run_dir / "runtime_protocol_evidence.json",
        model=model_name,
        raw=raw,
        scaler_fit_called=False,
        private_split_logic_called=False,
    )
    write_metric_artifacts(
        run_dir,
        predictions["prediction"],
        predictions["target"],
        predictions["target_mask"],
        aligned_summary_path=run_dir / "aligned_summary.csv",
    )
    write_checkpoint_info(
        run_dir,
        {
            "source_best_model": run_dir / "source_best_model.pth",
            "target_best_model": run_dir / "target_best_model.pth",
            "pretrain_best_model": run_dir / "pretrain_best_model.pth",
            "meta_best_model": run_dir / "meta_best_model.pth",
        },
    )
    write_checkpoint_reload_report(
        run_dir,
        checkpoint_path=run_dir / "target_best_model.pth",
        loaded_before_test=True,
        details={"verification_scope": "trainer-loaded-best-target-checkpoint-before-evaluate_test"},
    )
    (run_dir / "protocol_preflight_report.json").write_text(
        json.dumps(preflight_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
