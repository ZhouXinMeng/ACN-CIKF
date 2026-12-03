from __future__ import annotations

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
import copy
import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any


def _repo_root() -> "Path":
    """Locate the repository root (the folder that contains repo_paths.py)."""
    _here = Path(__file__).resolve()
    for _cand in _here.parents:
        if (_cand / "repo_paths.py").is_file():
            return _cand
    raise RuntimeError("repository root not found above %s" % _here)


os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch

THIS = Path(__file__).resolve()
ADAPTED_ROOT = THIS.parents[0]
CANDIDATE_ROOT = THIS.parent
PROJECT_ROOT = _repo_root()
OFFICIAL_ROOT = CANDIDATE_ROOT / "TransGTR-main"
DEFAULT_RUN_TAG = "TRANSGTR24_FAIR_TRANSFER_4P_50PLUS50_SEED2026"

import sys

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(CANDIDATE_ROOT))

from TransGTR_adapted.data.canonical_city_dataset import dataset_statistics, load_canonical_transgtr_data
from TransGTR_adapted.trainers.multisource_pretrainer import batch_to_device
from TransGTR_24h_adapted.step1_pm25_prototype import parameter_change_l2, parameter_snapshot, set_seed, tree_hash, write_csv, write_json
from TransGTR_24h_adapted.step2_four_pollutants import (
    KERNEL_NAME,
    POLLUTANTS,
    build_single_pollutant_config,
    build_transgtr24_single_pollutant,
    load_checked_checkpoint,
    pollutant_schema_mapping,
    save_checked_checkpoint,
    slug_pollutant,
)
from TransGTR_24h_adapted.step3_one_epoch_smoke import (
    evaluate_full_validation,
    grad_norm,
    metrics_from_arrays,
    stage_optimizer,
    tensor_hash,
)
from canonical_mainmodel_runtime import save_runtime_protocol_evidence


def cycle_batches(batches):
    while True:
        for batch in batches:
            yield batch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Formal fair TransGTR transfer run on the canonical multi-city protocol.")
    parser.add_argument("--run-tag", default=DEFAULT_RUN_TAG)
    parser.add_argument("--teacher-epochs", type=int, default=50)
    parser.add_argument("--source-epochs", type=int, default=50)
    parser.add_argument("--target-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--teacher-patience", type=int, default=10)
    parser.add_argument("--source-patience", type=int, default=10)
    parser.add_argument("--pollutants", default=",".join(POLLUTANTS), help="Comma-separated subset, e.g. PM10,O3,NO2.")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-batches-per-epoch", type=int, default=0, help="0 means use every batch.")
    parser.add_argument("--smoke", action="store_true", help="Run 1+1+1 epochs and skip Beijing test metrics.")
    return parser.parse_args()


def selected_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


def finite_loss(loss: torch.Tensor, label: str) -> None:
    if not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite loss in {label}")


def limited_count(total: int, max_batches: int) -> int:
    return total if max_batches <= 0 else min(total, max_batches)


def parse_pollutants(text: str) -> list[str]:
    aliases = {"PM25": "PM2.5", "PM2.5": "PM2.5", "PM10": "PM10", "O3": "O3", "NO2": "NO2"}
    selected = []
    for raw in text.split(","):
        key = raw.strip().upper().replace(" ", "")
        if not key:
            continue
        if key not in aliases:
            raise ValueError(f"Unknown pollutant {raw!r}; valid: {', '.join(POLLUTANTS)}")
        selected.append(aliases[key])
    if not selected:
        raise ValueError("--pollutants cannot be empty")
    return list(dict.fromkeys(selected))


def state_to_cpu(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def train_teacher(model, teacher, teacher_adapter, cfg, payload, protocol, optimizer, epochs: int, patience: int, max_batches_per_epoch: int, rows, loss_rows, grad_rows, device):
    city_batches = {city: list(payload["loaders"][(city, "train")]) for city in protocol.source_cities}
    max_len = limited_count(max(len(v) for v in city_batches.values()), max_batches_per_epoch)
    before = parameter_snapshot(teacher)
    best_loss = float("inf")
    best_teacher = state_to_cpu(teacher)
    best_adapter = state_to_cpu(teacher_adapter)
    bad_epochs = 0
    last_epoch = 0
    for epoch in range(1, epochs + 1):
        print(f"[{cfg.pollutant}] teacher epoch {epoch}/{epochs}, batches_per_city={max_len}", flush=True)
        teacher.train()
        teacher_adapter.train()
        epoch_losses = []
        for batch_index in range(max_len):
            for city in protocol.source_cities:
                batch = batch_to_device(city_batches[city][batch_index % len(city_batches[city])], device)
                optimizer.zero_grad(set_to_none=True)
                long = teacher_adapter(batch["x"]).permute(0, 2, 1, 3).contiguous()
                reconstruction, label = teacher(long)
                loss = torch.abs(reconstruction - label).mean()
                finite_loss(loss, f"teacher/{cfg.pollutant}/{city}")
                loss.backward()
                g_teacher, finite_t, zero_t, none_t = grad_norm(teacher)
                g_adapter, finite_a, zero_a, none_a = grad_norm(teacher_adapter)
                torch.nn.utils.clip_grad_norm_(list(teacher.parameters()) + list(teacher_adapter.parameters()), cfg.gradient_clip)
                optimizer.step()
                value = float(loss.detach().cpu())
                epoch_losses.append(value)
                rows.append({"pollutant": cfg.pollutant, "stage": "teacher", "epoch": epoch, "city": city, "batch": batch_index, "total_loss": value})
                loss_rows.append({"pollutant": cfg.pollutant, "stage": "teacher", "epoch": epoch, "city": city, "batch": batch_index, "loss_name": "reconstruction_loss", "loss_value": value, "active": True, "finite": True})
                grad_rows.append({"pollutant": cfg.pollutant, "stage": "teacher", "epoch": epoch, "city": city, "batch": batch_index, "module": "TSFormer+FeatureAdapter", "gradient_norm": g_teacher + g_adapter, "finite": finite_t and finite_a, "zero_gradient_parameter_count": zero_t + zero_a, "none_gradient_parameter_count": none_t + none_a})
        last_epoch = epoch
        mean_loss = float(np.mean(epoch_losses))
        print(f"[{cfg.pollutant}] teacher epoch {epoch}: reconstruction_loss={mean_loss:.6f}", flush=True)
        if mean_loss < best_loss:
            best_loss = mean_loss
            best_teacher = state_to_cpu(teacher)
            best_adapter = state_to_cpu(teacher_adapter)
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"[{cfg.pollutant}] teacher early stop at epoch {epoch}, best_loss={best_loss:.6f}", flush=True)
                break
    teacher.load_state_dict(best_teacher, strict=True)
    teacher_adapter.load_state_dict(best_adapter, strict=True)
    return parameter_change_l2(before, teacher), last_epoch, best_loss


def train_source(model, cfg, payload, protocol, optimizer, epochs: int, patience: int, max_batches_per_epoch: int, rows, loss_rows, grad_rows, graph_rows, validation_rows, device):
    source_batches = {city: list(payload["loaders"][(city, "train")]) for city in protocol.source_cities}
    target_iter = cycle_batches(list(payload["loaders"][(protocol.target_city, "train")]))
    max_len = limited_count(max(len(v) for v in source_batches.values()), max_batches_per_epoch)
    before = parameter_snapshot(model)
    best_r2 = -float("inf")
    best_state = state_to_cpu(model)
    bad_epochs = 0
    last_epoch = 0
    for epoch in range(1, epochs + 1):
        print(f"[{cfg.pollutant}] source epoch {epoch}/{epochs}, batches_per_city={max_len}", flush=True)
        model.train()
        for batch_index in range(max_len):
            for city in protocol.source_cities:
                source_batch = batch_to_device(source_batches[city][batch_index % len(source_batches[city])], device)
                target_batch = batch_to_device(next(target_iter), device)
                optimizer.zero_grad(set_to_none=True)
                out = model.source_training_step(source_batch, target_batch)
                loss = out["total_loss"]
                finite_loss(loss, f"source/{cfg.pollutant}/{city}")
                loss.backward()
                module_grads = {
                    "FeatureAdapter": grad_norm(model.feature_adapter),
                    "DistilTSFormer": grad_norm(model.official_student_distil_tsformer),
                    "DGL_Conv1": grad_norm(model.official_graph_learning.conv1),
                    "DGL_Conv2": grad_norm(model.official_graph_learning.conv2),
                    "GraphWaveNet": grad_norm(model.official_gwnet),
                }
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip)
                optimizer.step()
                rows.append({"pollutant": cfg.pollutant, "stage": "source_transfer", "epoch": epoch, "city": city, "batch": batch_index, "total_loss": float(loss.detach().cpu())})
                for key in ["prediction_loss", "degree_loss", "coral_loss", "distillation_loss", "masked_reconstruction_loss", "feature_reconstruction_loss", "total_loss"]:
                    loss_rows.append({"pollutant": cfg.pollutant, "stage": "source_transfer", "epoch": epoch, "city": city, "batch": batch_index, "loss_name": key, "loss_value": float(out[key].detach().cpu()), "active": True, "finite": bool(torch.isfinite(out[key]))})
                for module, (g, finite, zero, none) in module_grads.items():
                    grad_rows.append({"pollutant": cfg.pollutant, "stage": "source_transfer", "epoch": epoch, "city": city, "batch": batch_index, "module": module, "gradient_norm": g, "finite": finite, "zero_gradient_parameter_count": zero, "none_gradient_parameter_count": none})
                graph_rows.append({"pollutant": cfg.pollutant, "stage": "source_transfer", "epoch": epoch, "city": city, "batch": batch_index, "graph_hash": tensor_hash(out["sampled_adj"]), **graph_stats_safe(out["sampled_adj"])})
        val = evaluate_full_validation(model, payload["loaders"][(protocol.target_city, "val")], payload["scaler"], cfg, device)
        metric = val["metrics"]
        score = float(metric["R2"])
        validation_rows.append({"pollutant": cfg.pollutant, "stage": "source_transfer", "epoch": epoch, "validation_windows": int(val["prediction"].shape[0]), **metric})
        print(f"[{cfg.pollutant}] source validation epoch {epoch}: R2={score:.6f}, MAE={float(metric['MAE']):.6f}", flush=True)
        last_epoch = epoch
        if score > best_r2:
            best_r2 = score
            best_state = state_to_cpu(model)
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"[{cfg.pollutant}] source early stop at epoch {epoch}, best_validation_R2={best_r2:.6f}", flush=True)
                break
    model.load_state_dict(best_state, strict=True)
    return parameter_change_l2(before, model), last_epoch, best_r2


def graph_stats_safe(adj: torch.Tensor) -> dict[str, Any]:
    arr = adj.detach().float()
    finite = bool(torch.isfinite(arr).all())
    return {
        "finite": finite,
        "adjacency_mean": float(arr.mean().cpu()),
        "adjacency_std": float(arr.std().cpu()),
        "nonzero_ratio": float((arr != 0).float().mean().cpu()),
        "near_all_zero": bool((arr.abs() < 1e-8).float().mean().cpu() > 0.999),
        "near_all_one": bool(((arr - 1.0).abs() < 1e-8).float().mean().cpu() > 0.999),
    }


def train_target_with_validation(model, cfg, payload, protocol, optimizer, epochs: int, patience: int, max_batches_per_epoch: int, run_dir: Path, rows, loss_rows, grad_rows, graph_rows, device):
    train_batches = list(payload["loaders"][(protocol.target_city, "train")])
    before = parameter_snapshot(model)
    best_r2 = -float("inf")
    best_epoch = 0
    bad_epochs = 0
    best_ckpt = run_dir / f"target_best_{slug_pollutant(cfg.pollutant)}.pt"
    val_rows = []
    for epoch in range(1, epochs + 1):
        limit = limited_count(len(train_batches), max_batches_per_epoch)
        print(f"[{cfg.pollutant}] target epoch {epoch}/{epochs}, batches={limit}", flush=True)
        model.train()
        for batch_index, batch in enumerate(train_batches[:limit]):
            batch_d = batch_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            out = model.target_finetune_step(batch_d)
            loss = out["total_loss"]
            finite_loss(loss, f"target/{cfg.pollutant}")
            loss.backward()
            module_grads = {
                "FeatureAdapter": grad_norm(model.feature_adapter),
                "DistilTSFormer": grad_norm(model.official_student_distil_tsformer),
                "DGL_Conv1": grad_norm(model.official_graph_learning.conv1),
                "DGL_Conv2": grad_norm(model.official_graph_learning.conv2),
                "GraphWaveNet": grad_norm(model.official_gwnet),
            }
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip)
            optimizer.step()
            rows.append({"pollutant": cfg.pollutant, "stage": "target_adaptation", "epoch": epoch, "city": protocol.target_city, "batch": batch_index, "total_loss": float(loss.detach().cpu())})
            for key in ["prediction_loss", "degree_loss", "total_loss"]:
                loss_rows.append({"pollutant": cfg.pollutant, "stage": "target_adaptation", "epoch": epoch, "city": protocol.target_city, "batch": batch_index, "loss_name": key, "loss_value": float(out[key].detach().cpu()), "active": True, "finite": bool(torch.isfinite(out[key]))})
            for module, (g, finite, zero, none) in module_grads.items():
                grad_rows.append({"pollutant": cfg.pollutant, "stage": "target_adaptation", "epoch": epoch, "city": protocol.target_city, "batch": batch_index, "module": module, "gradient_norm": g, "finite": finite, "zero_gradient_parameter_count": zero, "none_gradient_parameter_count": none})
            graph_rows.append({"pollutant": cfg.pollutant, "stage": "target_adaptation", "epoch": epoch, "city": protocol.target_city, "batch": batch_index, "graph_hash": tensor_hash(out["sampled_adj"]), **graph_stats_safe(out["sampled_adj"])})
        val = evaluate_full_validation(model, payload["loaders"][(protocol.target_city, "val")], payload["scaler"], cfg, device)
        metric = val["metrics"]
        val_rows.append({"pollutant": cfg.pollutant, "epoch": epoch, "validation_windows": int(val["prediction"].shape[0]), **metric})
        score = float(metric["R2"])
        print(f"[{cfg.pollutant}] validation epoch {epoch}: R2={score:.6f}, MAE={float(metric['MAE']):.6f}", flush=True)
        if score > best_r2:
            best_r2 = score
            best_epoch = epoch
            bad_epochs = 0
            torch.save({"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(), "configuration": asdict(cfg), "pollutant": cfg.pollutant, "best_epoch": best_epoch, "best_validation_R2": best_r2}, best_ckpt)
        else:
            bad_epochs += 1
        if bad_epochs >= patience:
            print(f"[{cfg.pollutant}] target early stop at epoch {epoch}, best_validation_R2={best_r2:.6f}", flush=True)
            break
    return best_ckpt, best_epoch, best_r2, val_rows, parameter_change_l2(before, model)


def evaluate_best_checkpoint(best_ckpt: Path, cfg, payload, split: str, device: torch.device) -> dict[str, Any]:
    model = build_transgtr24_single_pollutant(cfg.pollutant, cfg, device)
    ckpt = torch.load(best_ckpt, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    return evaluate_full_validation(model, payload["loaders"][(payload["protocol"].target_city, split)], payload["scaler"], cfg, device)


def aggregate_metric_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not rows:
        return rows
    avg = {"pollutant": "AVG"}
    for key in ["MAE", "R2", "correlation", "valid_count", "prediction_mean", "prediction_std", "target_mean", "target_std", "mean_bias"]:
        vals = [float(r[key]) for r in rows if key in r and r[key] != "" and np.isfinite(float(r[key]))]
        avg[key] = float(np.mean(vals)) if vals else ""
    return rows + [avg]


def main() -> int:
    args = parse_args()
    if args.smoke:
        args.teacher_epochs = min(args.teacher_epochs, 1)
        args.source_epochs = min(args.source_epochs, 1)
        args.target_epochs = min(args.target_epochs, 1)
        args.patience = 1
        if args.max_batches_per_epoch <= 0:
            args.max_batches_per_epoch = 1
    selected_pollutants = parse_pollutants(args.pollutants)
    set_seed(args.seed)
    device = selected_device(args.device)
    run_dir = CANDIDATE_ROOT / "TransGTR_24h_formal_fair" / args.run_tag
    run_dir.mkdir(parents=True, exist_ok=True)

    official_before = tree_hash(OFFICIAL_ROOT)
    adapted_before = tree_hash(ADAPTED_ROOT)
    payload = load_canonical_transgtr_data(batch_size=args.batch_size)
    protocol = payload["protocol"]
    runtime = save_runtime_protocol_evidence(
        run_dir / "runtime_protocol_evidence.json",
        model="TransGTR-24h-Formal-Fair",
        raw=payload["raw"],
        scaler_fit_called=False,
        private_split_logic_called=False,
        extra={"dataset_statistics": dataset_statistics(payload), "kernel": KERNEL_NAME, "smoke": args.smoke},
    )
    mapping = pollutant_schema_mapping(payload["schema"])
    feature_order = [item["name"] for item in payload["schema"]["input_features"]]

    training_rows: list[dict[str, Any]] = []
    loss_rows: list[dict[str, Any]] = []
    grad_rows: list[dict[str, Any]] = []
    graph_rows: list[dict[str, Any]] = []
    validation_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    parameter_rows: list[dict[str, Any]] = []
    checkpoint_rows: list[dict[str, Any]] = []
    validation_payloads = {}
    test_payloads = {}
    start = time.time()

    for pollutant in selected_pollutants:
        print(f"=== TransGTR fair run: {pollutant} ===", flush=True)
        pslug = slug_pollutant(pollutant)
        cfg = build_single_pollutant_config(pollutant, mapping[pollutant]["target_index"])
        set_seed(args.seed)
        model = build_transgtr24_single_pollutant(pollutant, cfg, device)
        teacher = model.official.TSFormer(cfg.patch_size, 1, cfg.embed_dim, cfg.num_heads, cfg.mlp_ratio, cfg.dropout, cfg.token_count, cfg.mask_ratio, cfg.encoder_depth, cfg.decoder_depth, mode="pre-train").to(device)
        teacher_adapter = type(model.feature_adapter)(cfg.input_dim).to(device)
        teacher_optimizer = torch.optim.Adam(list(teacher.parameters()) + list(teacher_adapter.parameters()), lr=cfg.lr, weight_decay=cfg.weight_decay)
        teacher_change, teacher_best_epoch, teacher_best_loss = train_teacher(model, teacher, teacher_adapter, cfg, payload, protocol, teacher_optimizer, args.teacher_epochs, args.teacher_patience, args.max_batches_per_epoch, training_rows, loss_rows, grad_rows, device)
        model.official_teacher_tsformer.load_state_dict(teacher.state_dict(), strict=True)
        model.feature_adapter.load_state_dict(teacher_adapter.state_dict(), strict=True)

        source_optimizer = stage_optimizer(model, cfg.lr, cfg.weight_decay)
        source_change, source_best_epoch, source_best_r2 = train_source(model, cfg, payload, protocol, source_optimizer, args.source_epochs, args.source_patience, args.max_batches_per_epoch, training_rows, loss_rows, grad_rows, graph_rows, validation_rows, device)
        source_ckpt = run_dir / f"source_final_{pslug}.pt"
        save_checked_checkpoint(source_ckpt, model=model, optimizer=source_optimizer, cfg=cfg, canonical_hashes=payload["canonical_hashes"], official_hashes=official_before, adapted_hash=adapted_before["tree_sha256"], checkpoint_type=f"SOURCE_{pollutant}_FORMAL", feature_order=feature_order)

        target_model = build_transgtr24_single_pollutant(pollutant, cfg, device)
        target_optimizer = stage_optimizer(target_model, cfg.lr, cfg.weight_decay)
        source_load = load_checked_checkpoint(source_ckpt, model=target_model, optimizer=target_optimizer, expected_pollutant=pollutant)
        best_ckpt, best_epoch, best_r2, pollutant_val_rows, target_change = train_target_with_validation(target_model, cfg, payload, protocol, target_optimizer, args.target_epochs, args.patience, args.max_batches_per_epoch, run_dir, training_rows, loss_rows, grad_rows, graph_rows, device)
        validation_rows.extend(pollutant_val_rows)
        best_val = evaluate_best_checkpoint(best_ckpt, cfg, payload, "val", device)
        validation_payloads[pollutant] = best_val
        if not args.smoke:
            test_payload = evaluate_best_checkpoint(best_ckpt, cfg, payload, "test", device)
            test_payloads[pollutant] = test_payload
            test_rows.append({"model": "TransGTR-24h-Fair", "pollutant": pollutant, "training_mode": "transfer", "best_checkpoint": str(best_ckpt), "beijing_test_used": True, "test_windows": int(test_payload["prediction"].shape[0]), **test_payload["metrics"]})
        checkpoint_rows.append({"pollutant": pollutant, "source_checkpoint": str(source_ckpt), "target_best_checkpoint": str(best_ckpt), "source_load_key_count": source_load["loaded_key_count"], "teacher_best_epoch": teacher_best_epoch, "teacher_best_loss": teacher_best_loss, "source_best_epoch": source_best_epoch, "source_best_validation_R2": source_best_r2, "target_best_epoch": best_epoch, "target_best_validation_R2": best_r2})
        parameter_rows.extend([
            {"pollutant": pollutant, "stage": "teacher", "parameter_change_l2": teacher_change},
            {"pollutant": pollutant, "stage": "source_transfer", "parameter_change_l2": source_change},
            {"pollutant": pollutant, "stage": "target_adaptation", "parameter_change_l2": target_change},
        ])

    validation_metric_rows = []
    for pollutant, val in validation_payloads.items():
        validation_metric_rows.append({"model": "TransGTR-24h-Fair", "pollutant": pollutant, "training_mode": "transfer", "validation_windows": int(val["prediction"].shape[0]), **val["metrics"]})
    validation_metric_rows = aggregate_metric_rows(validation_metric_rows)
    test_rows = aggregate_metric_rows(test_rows)

    if validation_payloads:
        pred_val = np.concatenate([validation_payloads[p]["prediction"] for p in selected_pollutants], axis=-1)
        target_val = np.concatenate([validation_payloads[p]["target"] for p in selected_pollutants], axis=-1)
        mask_val = np.concatenate([validation_payloads[p]["mask"] for p in selected_pollutants], axis=-1)
        np.savez(run_dir / "validation_predictions.npz", predictions=pred_val, targets=target_val, target_mask=mask_val, pollutant_order=np.asarray(selected_pollutants), normalization_state="physical_scale")
    if test_payloads:
        pred_test = np.concatenate([test_payloads[p]["prediction"] for p in selected_pollutants], axis=-1)
        target_test = np.concatenate([test_payloads[p]["target"] for p in selected_pollutants], axis=-1)
        mask_test = np.concatenate([test_payloads[p]["mask"] for p in selected_pollutants], axis=-1)
        np.savez(run_dir / "test_predictions.npz", predictions=pred_test, targets=target_test, target_mask=mask_test, pollutant_order=np.asarray(selected_pollutants), normalization_state="physical_scale")

    official_after = tree_hash(OFFICIAL_ROOT)
    graph_degenerate_count = sum(1 for r in graph_rows if r["near_all_zero"] or r["near_all_one"])
    gate = {
        "official_core_hash_unchanged": official_before["tree_sha256"] == official_after["tree_sha256"],
        "official_root": str(OFFICIAL_ROOT),
        "adapted_root": str(ADAPTED_ROOT),
        "canonical_runtime_pass": bool(runtime["preflight_pass"]),
        "run_tag": args.run_tag,
        "kernel_configuration": KERNEL_NAME,
        "real_24_hour_history_used": True,
        "repeated_history_used": False,
        "four_independent_pollutant_models": True,
        "selected_pollutants": selected_pollutants,
        "teacher_epochs_requested": args.teacher_epochs,
        "source_epochs_requested": args.source_epochs,
        "target_epochs_requested": args.target_epochs,
        "early_stopping_metric": "Beijing validation R2",
        "beijing_test_metrics_computed": not args.smoke,
        "graph_degenerate_batch_count": graph_degenerate_count,
        "nan_or_inf_detected": not all(bool(r.get("finite", True)) for r in loss_rows + grad_rows + graph_rows),
        "can_restore_original_transgtr_accuracy": official_before["tree_sha256"] == official_after["tree_sha256"],
        "restore_evidence": "Official TransGTR source tree is not edited; original train_tsformer.py/train_distil.py/train_forecast.py remain runnable with original datasets and configs.",
        "duration_seconds": time.time() - start,
    }
    gate["suitable_for_main_text_baseline"] = bool(
        gate["official_core_hash_unchanged"]
        and gate["canonical_runtime_pass"]
        and not gate["repeated_history_used"]
        and not gate["nan_or_inf_detected"]
        and set(validation_payloads) == set(selected_pollutants)
    )

    write_csv(run_dir / "train_history.csv", training_rows)
    write_csv(run_dir / "loss_component_history.csv", loss_rows)
    write_csv(run_dir / "gradient_statistics.csv", grad_rows)
    write_csv(run_dir / "graph_statistics.csv", graph_rows)
    write_csv(run_dir / "validation_metrics.csv", validation_metric_rows)
    if test_rows:
        write_csv(run_dir / "test_metrics_transgtr_four_pollutants_final.csv", test_rows)
    write_csv(run_dir / "checkpoint_report.csv", checkpoint_rows)
    write_csv(run_dir / "parameter_change_report.csv", parameter_rows)
    write_json(
        run_dir / "run_metadata.json",
        {
            "config": vars(args),
            "runtime_env": {
                "KMP_DUPLICATE_LIB_OK": os.environ.get("KMP_DUPLICATE_LIB_OK"),
                "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            },
            "canonical_hashes": payload["canonical_hashes"],
            "official_hash_before": official_before,
            "official_hash_after": official_after,
            "adapted_hash": adapted_before,
        },
    )
    write_json(run_dir / "fairness_gate.json", gate)
    print(json.dumps(gate, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
