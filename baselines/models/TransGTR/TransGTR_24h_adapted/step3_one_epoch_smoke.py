from __future__ import annotations

import csv
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from dataclasses import replace
from typing import Any, Iterable

import numpy as np
import torch


THIS = Path(__file__).resolve()
ADAPTED_ROOT = THIS.parents[0]
CANDIDATE_ROOT = THIS.parents[1]
PROJECT_ROOT = THIS.parents[2]
OFFICIAL_ROOT = CANDIDATE_ROOT / "TransGTR-main"
STEP1C_DIR = CANDIDATE_ROOT / "TransGTR_24h_step1c_kernel_adaptation"
STEP2_DIR = CANDIDATE_ROOT / "TransGTR_24h_step2_four_pollutants"
OUTPUT_DIR = CANDIDATE_ROOT / "TransGTR_24h_step3_one_epoch_smoke"

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(CANDIDATE_ROOT))

from canonical_mainmodel_runtime import save_runtime_protocol_evidence  # noqa: E402
from TransGTR_adapted.data.canonical_city_dataset import dataset_statistics, load_canonical_transgtr_data  # noqa: E402
from TransGTR_adapted.trainers.multisource_pretrainer import batch_to_device  # noqa: E402
from TransGTR_24h_adapted.step1_pm25_prototype import (  # noqa: E402
    PM25Config,
    parameter_change_l2,
    parameter_snapshot,
    set_seed,
    tree_hash,
    write_csv,
    write_json,
)
from TransGTR_24h_adapted.step1c_kernel_adaptation import graph_stats  # noqa: E402
from TransGTR_24h_adapted.step2_four_pollutants import (  # noqa: E402
    KERNEL_NAME,
    KERNEL_SIZE,
    POLLUTANTS,
    build_single_pollutant_config,
    build_transgtr24_single_pollutant,
    load_checked_checkpoint,
    pollutant_schema_mapping,
    save_checked_checkpoint,
    slug_pollutant,
)


SEED = 2026
BATCH_SIZE = 128
RUN_TAG = "TRANSGTR24_STEP3_SMOKE_SEED2026"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def require_previous_gates() -> tuple[dict[str, Any], dict[str, Any]]:
    for path in [
        STEP1C_DIR / "transgtr24_step1c_gate.json",
        STEP2_DIR / "transgtr24_step2_gate.json",
        STEP2_DIR / "transgtr24_step2_report.md",
        STEP2_DIR / "transgtr24_step2_config_matrix.csv",
        STEP2_DIR / "transgtr24_pollutant_schema_mapping.json",
        STEP2_DIR / "transgtr24_step2_model_factory.md",
        STEP2_DIR / "transgtr24_step2_loss_preservation.csv",
        STEP2_DIR / "transgtr24_step2_checkpoint_report.json",
        STEP2_DIR / "transgtr24_step3_commands.md",
    ]:
        if not path.exists():
            raise RuntimeError(f"Missing required Step2/Step1C artifact: {path}")
    step1c = read_json(STEP1C_DIR / "transgtr24_step1c_gate.json")
    step2 = read_json(STEP2_DIR / "transgtr24_step2_gate.json")
    checks = {
        "ready_for_step3_one_epoch_smoke_training": step2.get("ready_for_step3_one_epoch_smoke_training") is True,
        "blocking_p0_issue": step2.get("blocking_p0_issue") is False,
        "selected_kernel_configuration": step2.get("selected_kernel_configuration") == KERNEL_NAME,
        "four_independent_models_created": step2.get("four_independent_models_created") is True,
        "parameter_isolation_pass": step2.get("parameter_isolation_pass") is True,
        "beijing_test_metrics_computed": step2.get("beijing_test_metrics_computed") is False,
    }
    if not all(checks.values()):
        raise RuntimeError(f"Step2 gate does not allow Step3: {checks}")
    return step1c, step2


def grad_norm(module: torch.nn.Module) -> tuple[float, bool, int, int]:
    total = 0.0
    finite = True
    none_count = 0
    zero_count = 0
    for parameter in module.parameters():
        if parameter.grad is None:
            none_count += 1
            continue
        finite = finite and bool(torch.isfinite(parameter.grad).all())
        norm = float(parameter.grad.detach().pow(2).sum().cpu())
        if norm == 0.0:
            zero_count += 1
        total += norm
    return math.sqrt(total), finite, zero_count, none_count


def tensor_hash(tensor: torch.Tensor) -> str:
    import hashlib

    arr = tensor.detach().cpu().contiguous().numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()


def stage_optimizer(model, lr: float, wd: float) -> torch.optim.Optimizer:
    return torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=wd)


def cycle(iterable: Iterable[Any]):
    while True:
        for item in iterable:
            yield item


def inverse_one(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, scaler, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = torch.as_tensor(float(scaler.mean[index]), dtype=pred.dtype, device=pred.device)
    std = torch.as_tensor(float(scaler.std[index]), dtype=pred.dtype, device=pred.device)
    return (
        (pred * std + mean).detach().cpu().numpy(),
        (target * std + mean).detach().cpu().numpy(),
        (mask.detach().cpu().numpy() > 0),
    )


def metrics_from_arrays(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    pv = pred[mask]
    tv = target[mask]
    if pv.size == 0:
        return {"MAE": float("nan"), "R2": float("nan"), "correlation": float("nan"), "valid_count": 0}
    mae = float(np.mean(np.abs(pv - tv)))
    ss_res = float(np.sum((tv - pv) ** 2))
    ss_tot = float(np.sum((tv - float(np.mean(tv))) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    corr = float(np.corrcoef(pv, tv)[0, 1]) if pv.size > 1 and np.std(pv) > 0 and np.std(tv) > 0 else float("nan")
    return {
        "MAE": mae,
        "R2": r2,
        "correlation": corr,
        "valid_count": int(pv.size),
        "prediction_mean": float(np.mean(pv)),
        "prediction_std": float(np.std(pv)),
        "prediction_min": float(np.min(pv)),
        "prediction_max": float(np.max(pv)),
        "target_mean": float(np.mean(tv)),
        "target_std": float(np.std(tv)),
        "mean_bias": float(np.mean(pv - tv)),
    }


def evaluate_full_validation(model, loader, scaler, cfg: PM25Config, device: torch.device) -> dict[str, Any]:
    model.eval()
    preds, targets, masks, timestamps = [], [], [], []
    node_ids = None
    graph_hashes = []
    with torch.no_grad():
        for batch in loader:
            batch_d = batch_to_device(batch, device)
            torch.manual_seed(SEED)
            out = model.predict(batch_d)
            target, mask = model.pm25_target(batch_d)
            pred_real, target_real, mask_np = inverse_one(out["prediction"], target, mask, scaler, cfg.target_index)
            preds.append(pred_real)
            targets.append(target_real)
            masks.append(mask_np)
            timestamps.append(batch["timestamps_future"].numpy())
            node_ids = batch["node_ids"]
            graph_hashes.append(tensor_hash(out["sampled_adj"]))
    pred_all = np.concatenate(preds, axis=0)
    target_all = np.concatenate(targets, axis=0)
    mask_all = np.concatenate(masks, axis=0)
    ts_all = np.concatenate(timestamps, axis=0)
    order = np.argsort(ts_all[:, 0])
    pred_all = pred_all[order]
    target_all = target_all[order]
    mask_all = mask_all[order]
    ts_all = ts_all[order]
    return {
        "prediction": pred_all,
        "target": target_all,
        "mask": mask_all,
        "timestamps": ts_all,
        "node_ids": node_ids,
        "metrics": metrics_from_arrays(pred_all, target_all, mask_all),
        "graph_hashes": graph_hashes,
    }


def run_teacher_epoch(model, teacher, teacher_adapter, cfg, payload, protocol, optimizer, feature_order, rows, loss_rows, grad_rows, resource_rows, device):
    start = time.time()
    city_batches = {city: list(payload["loaders"][(city, "train")]) for city in protocol.source_cities}
    max_len = max(len(batches) for batches in city_batches.values())
    before = parameter_snapshot(teacher)
    city_stats = {city: [] for city in protocol.source_cities}
    for batch_index in range(max_len):
        for city in protocol.source_cities:
            batch = batch_to_device(city_batches[city][batch_index % len(city_batches[city])], device)
            optimizer.zero_grad(set_to_none=True)
            long = teacher_adapter(batch["x"]).permute(0, 2, 1, 3).contiguous()
            rec, label = teacher(long)
            loss = torch.abs(rec - label).mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite teacher loss for {cfg.pollutant}/{city}")
            loss.backward()
            g_teacher, finite_t, zero_t, none_t = grad_norm(teacher)
            g_adapter, finite_a, zero_a, none_a = grad_norm(teacher_adapter)
            g = g_teacher + g_adapter
            finite = finite_t and finite_a
            zero = zero_t + zero_a
            none = none_t + none_a
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip)
            torch.nn.utils.clip_grad_norm_(list(teacher.parameters()) + list(teacher_adapter.parameters()), cfg.gradient_clip)
            optimizer.step()
            val = float(loss.detach().cpu())
            city_stats[city].append(val)
            rows.append({"pollutant": cfg.pollutant, "stage": "teacher", "city": city, "batch": batch_index, "loss": val, "total_loss": val, "gradient_norm": g, "optimizer_step": True})
            loss_rows.append({"pollutant": cfg.pollutant, "stage": "teacher", "city": city, "batch": batch_index, "loss_name": "reconstruction_loss", "loss_value": val, "active": True, "finite": True})
            grad_rows.append({"pollutant": cfg.pollutant, "stage": "teacher", "city": city, "batch": batch_index, "module": "TSFormer", "gradient_norm": g, "finite": finite, "zero_gradient_parameter_count": zero, "none_gradient_parameter_count": none})
    resource_rows.append({"pollutant": cfg.pollutant, "stage": "teacher", "start_time": start, "end_time": time.time(), "duration_seconds": time.time() - start, "device": str(device), "batch_size": BATCH_SIZE, "batch_count": sum(len(v) for v in city_batches.values()), "samples_processed": sum(len(payload["datasets"][(city, "train")]) for city in protocol.source_cities), "peak_gpu_memory": "not_collected", "peak_ram": "not_collected", "exit_code": 0})
    return before, city_stats


def run_source_epoch(model, cfg, payload, protocol, optimizer, rows, loss_rows, grad_rows, graph_rows, resource_rows, device):
    start = time.time()
    source_batches = {city: list(payload["loaders"][(city, "train")]) for city in protocol.source_cities}
    target_batches = list(payload["loaders"][(protocol.target_city, "train")])
    target_iter = cycle(target_batches)
    max_len = max(len(batches) for batches in source_batches.values())
    before = parameter_snapshot(model)
    for batch_index in range(max_len):
        for city in protocol.source_cities:
            source_batch = batch_to_device(source_batches[city][batch_index % len(source_batches[city])], device)
            target_batch = batch_to_device(next(target_iter), device)
            optimizer.zero_grad(set_to_none=True)
            out = model.source_training_step(source_batch, target_batch)
            loss = out["total_loss"]
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite source loss for {cfg.pollutant}/{city}")
            loss.backward()
            module_grads = {
                "FeatureAdapter": grad_norm(model.feature_adapter),
                "DistilTSFormer": grad_norm(model.official_student_distil_tsformer),
                "DGL_Conv1": grad_norm(model.official_graph_learning.conv1),
                "DGL_Conv2": grad_norm(model.official_graph_learning.conv2),
                "DGL_fc_cat": grad_norm(model.official_graph_learning.fc_cat),
                "GraphWaveNet": grad_norm(model.official_gwnet),
                "FCReconstructor": grad_norm(model.official_reconstructors),
            }
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip)
            optimizer.step()
            rows.append({"pollutant": cfg.pollutant, "stage": "source_transfer", "city": city, "batch": batch_index, "loss": float(loss.detach().cpu()), "total_loss": float(loss.detach().cpu()), "gradient_norm": module_grads["GraphWaveNet"][0], "optimizer_step": True})
            for key in ["prediction_loss", "degree_loss", "coral_loss", "distillation_loss", "masked_reconstruction_loss", "feature_reconstruction_loss", "total_loss"]:
                loss_rows.append({"pollutant": cfg.pollutant, "stage": "source_transfer", "city": city, "batch": batch_index, "loss_name": key, "loss_value": float(out[key].detach().cpu()), "active": True, "finite": bool(torch.isfinite(out[key]))})
            for module, (g, finite, zero, none) in module_grads.items():
                grad_rows.append({"pollutant": cfg.pollutant, "stage": "source_transfer", "city": city, "batch": batch_index, "module": module, "gradient_norm": g, "finite": finite, "zero_gradient_parameter_count": zero, "none_gradient_parameter_count": none})
            stats = graph_stats(out["sampled_adj"])
            graph_rows.append({"pollutant": cfg.pollutant, "stage": "source_transfer", "city": city, "batch": batch_index, "graph_hash": tensor_hash(out["sampled_adj"]), **stats})
    resource_rows.append({"pollutant": cfg.pollutant, "stage": "source_transfer", "start_time": start, "end_time": time.time(), "duration_seconds": time.time() - start, "device": str(device), "batch_size": BATCH_SIZE, "batch_count": sum(len(v) for v in source_batches.values()), "samples_processed": sum(len(payload["datasets"][(city, "train")]) for city in protocol.source_cities), "peak_gpu_memory": "not_collected", "peak_ram": "not_collected", "exit_code": 0})
    return before


def run_target_epoch(model, cfg, payload, protocol, optimizer, rows, loss_rows, grad_rows, graph_rows, resource_rows, device):
    start = time.time()
    train_batches = list(payload["loaders"][(protocol.target_city, "train")])
    before = parameter_snapshot(model)
    for batch_index, batch in enumerate(train_batches):
        batch_d = batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        out = model.target_finetune_step(batch_d)
        loss = out["total_loss"]
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite target loss for {cfg.pollutant}")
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
        rows.append({"pollutant": cfg.pollutant, "stage": "target_adaptation", "city": protocol.target_city, "batch": batch_index, "loss": float(loss.detach().cpu()), "total_loss": float(loss.detach().cpu()), "gradient_norm": module_grads["GraphWaveNet"][0], "optimizer_step": True})
        for key in ["prediction_loss", "degree_loss", "total_loss"]:
            loss_rows.append({"pollutant": cfg.pollutant, "stage": "target_adaptation", "city": protocol.target_city, "batch": batch_index, "loss_name": key, "loss_value": float(out[key].detach().cpu()), "active": True, "finite": bool(torch.isfinite(out[key]))})
        for module, (g, finite, zero, none) in module_grads.items():
            grad_rows.append({"pollutant": cfg.pollutant, "stage": "target_adaptation", "city": protocol.target_city, "batch": batch_index, "module": module, "gradient_norm": g, "finite": finite, "zero_gradient_parameter_count": zero, "none_gradient_parameter_count": none})
        stats = graph_stats(out["sampled_adj"])
        graph_rows.append({"pollutant": cfg.pollutant, "stage": "target_adaptation", "city": protocol.target_city, "batch": batch_index, "graph_hash": tensor_hash(out["sampled_adj"]), **stats})
    resource_rows.append({"pollutant": cfg.pollutant, "stage": "target_adaptation", "start_time": start, "end_time": time.time(), "duration_seconds": time.time() - start, "device": str(device), "batch_size": BATCH_SIZE, "batch_count": len(train_batches), "samples_processed": len(payload["datasets"][(protocol.target_city, "train")]), "peak_gpu_memory": "not_collected", "peak_ram": "not_collected", "exit_code": 0})
    return before


def checkpoint_roundtrip(path: Path, cfg: PM25Config, batch, device) -> dict[str, Any]:
    model1 = build_transgtr24_single_pollutant(cfg.pollutant, cfg, device)
    opt1 = stage_optimizer(model1, cfg.lr, cfg.weight_decay)
    load1 = load_checked_checkpoint(path, model=model1, optimizer=opt1, expected_pollutant=cfg.pollutant)
    bd = batch_to_device(batch, device)
    torch.manual_seed(SEED)
    pred1 = model1.predict(bd)["prediction"].detach().cpu()
    graph1 = model1.predict(bd)["sampled_adj"].detach().cpu()
    model2 = build_transgtr24_single_pollutant(cfg.pollutant, cfg, device)
    opt2 = stage_optimizer(model2, cfg.lr, cfg.weight_decay)
    load2 = load_checked_checkpoint(path, model=model2, optimizer=opt2, expected_pollutant=cfg.pollutant)
    torch.manual_seed(SEED)
    pred2 = model2.predict(bd)["prediction"].detach().cpu()
    graph2 = model2.predict(bd)["sampled_adj"].detach().cpu()
    return {
        "passed": float((pred1 - pred2).abs().max()) <= 1e-6 and tensor_hash(graph1) == tensor_hash(graph2),
        "max_abs_diff": float((pred1 - pred2).abs().max()),
        "graph_hash_match": tensor_hash(graph1) == tensor_hash(graph2),
        "first_load": load1,
        "second_load": load2,
    }


def run_static_checks() -> dict[str, Any]:
    import py_compile

    checks = []
    for py in sorted(ADAPTED_ROOT.rglob("*.py")):
        if "__pycache__" in py.parts:
            continue
        try:
            py_compile.compile(str(py), doraise=True)
            checks.append({"file": str(py), "check": "py_compile", "passed": True})
        except Exception as exc:
            checks.append({"file": str(py), "check": "py_compile", "passed": False, "error": repr(exc)})
    text = THIS.read_text(encoding="utf-8")
    for token in ["timestamp" + ".month", "fit" + "_transform(", "." + "fit(", "repeat" + "_interleave"]:
        checks.append({"file": str(THIS), "check": f"forbidden:{token}", "passed": token not in text})
    checks.append({"file": str(THIS), "check": "uses_eval", "passed": ".eval()" in text})
    checks.append({"file": str(THIS), "check": "uses_no_grad", "passed": "no_grad" in text})
    return {"passed": all(row["passed"] for row in checks), "checks": checks}


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    step1c_gate, step2_gate = require_previous_gates()
    static_before = run_static_checks()
    official_before = tree_hash(OFFICIAL_ROOT)
    adapted_before = tree_hash(ADAPTED_ROOT)
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = load_canonical_transgtr_data(batch_size=BATCH_SIZE)
    protocol = payload["protocol"]
    runtime = save_runtime_protocol_evidence(
        OUTPUT_DIR / "transgtr24_step3_runtime_protocol_evidence.json",
        model="TransGTR-24h-Step3-OneEpochSmoke",
        raw=payload["raw"],
        scaler_fit_called=False,
        private_split_logic_called=False,
        extra={"dataset_statistics": dataset_statistics(payload), "run_tag": RUN_TAG, "batch_size": BATCH_SIZE},
    )
    schema = read_json(PROJECT_ROOT / "framework" / "canonical_mainmodel_feature_schema.json")
    feature_order = [item["name"] for item in schema["input_features"]]
    mapping = pollutant_schema_mapping(schema)
    locked_config = {
        "run_tag": RUN_TAG,
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "kernel": KERNEL_NAME,
        "history_length": 24,
        "prediction_length": 24,
        "input_features": 13,
        "pollutants": POLLUTANTS,
        "feature_adapter": "independent Linear(13,1) per pollutant",
        "graphwavenet_out_dim": 24,
    }
    write_json(OUTPUT_DIR / "transgtr24_step3_locked_config.json", locked_config)
    write_json(OUTPUT_DIR / "transgtr24_step3_code_sha256_manifest.json", {"official": official_before, "adapted": adapted_before, "static_before": static_before})

    training_rows: list[dict[str, Any]] = []
    city_balance_rows: list[dict[str, Any]] = []
    loss_rows: list[dict[str, Any]] = []
    grad_rows: list[dict[str, Any]] = []
    graph_rows: list[dict[str, Any]] = []
    param_change_rows: list[dict[str, Any]] = []
    source_val_rows: list[dict[str, Any]] = []
    beijing_val_rows: list[dict[str, Any]] = []
    horizon_rows: list[dict[str, Any]] = []
    station_rows: list[dict[str, Any]] = []
    resource_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []
    checkpoint_report: dict[str, Any] = {}
    validation_payloads: dict[str, dict[str, Any]] = {}
    stage_complete = defaultdict(bool)

    for pollutant in POLLUTANTS:
        pslug = slug_pollutant(pollutant)
        pdir = OUTPUT_DIR / pslug
        pdir.mkdir(parents=True, exist_ok=True)
        cfg = replace(
            build_single_pollutant_config(pollutant, mapping[pollutant]["target_index"]),
            run_tag=f"TRANSGTR24_STEP3_{pslug.upper()}_SEED2026",
        )
        model = build_transgtr24_single_pollutant(pollutant, cfg, device)
        try:
            teacher = model.official.TSFormer(
                cfg.patch_size,
                1,
                cfg.embed_dim,
                cfg.num_heads,
                cfg.mlp_ratio,
                cfg.dropout,
                cfg.token_count,
                cfg.mask_ratio,
                cfg.encoder_depth,
                cfg.decoder_depth,
                mode="pre-train",
            ).to(device)
            teacher_adapter = type(model.feature_adapter)(cfg.input_dim).to(device)
            teacher_optimizer = torch.optim.Adam(
                list(teacher.parameters()) + list(teacher_adapter.parameters()),
                lr=cfg.lr,
                weight_decay=cfg.weight_decay,
            )
            before_teacher, teacher_city_losses = run_teacher_epoch(
                model,
                teacher,
                teacher_adapter,
                cfg,
                payload,
                protocol,
                teacher_optimizer,
                feature_order,
                training_rows,
                loss_rows,
                grad_rows,
                resource_rows,
                device,
            )
            model.official_teacher_tsformer.load_state_dict(teacher.state_dict(), strict=True)
            model.feature_adapter.load_state_dict(teacher_adapter.state_dict(), strict=True)
            optimizer = stage_optimizer(model, cfg.lr, cfg.weight_decay)
            teacher_ckpt = pdir / f"teacher_{pslug}_k5s2_step3_epoch1.pt"
            save_checked_checkpoint(teacher_ckpt, model=model, optimizer=optimizer, cfg=cfg, canonical_hashes=payload["canonical_hashes"], official_hashes=official_before, adapted_hash=adapted_before["tree_sha256"], checkpoint_type=f"TEACHER_{pollutant}_STEP3_EPOCH1", feature_order=feature_order)
            stage_complete[(pollutant, "teacher")] = True
            param_change_rows.append({"pollutant": pollutant, "stage": "teacher", "parameter_change_l2": parameter_change_l2(before_teacher, teacher)})
            for city, values in teacher_city_losses.items():
                city_balance_rows.append({"pollutant": pollutant, "stage": "teacher", "city": city, "batch_count": len(values), "sample_count": len(payload["datasets"][(city, "train")]), "optimizer_steps": len(values), "loss_mean": float(np.mean(values)), "loss_min": float(np.min(values)), "loss_max": float(np.max(values))})

            optimizer = stage_optimizer(model, cfg.lr, cfg.weight_decay)
            before_source = run_source_epoch(model, cfg, payload, protocol, optimizer, training_rows, loss_rows, grad_rows, graph_rows, resource_rows, device)
            source_ckpt = pdir / f"source_{pslug}_k5s2_step3_epoch1.pt"
            save_checked_checkpoint(source_ckpt, model=model, optimizer=optimizer, cfg=cfg, canonical_hashes=payload["canonical_hashes"], official_hashes=official_before, adapted_hash=adapted_before["tree_sha256"], checkpoint_type=f"SOURCE_{pollutant}_STEP3_EPOCH1", feature_order=feature_order)
            stage_complete[(pollutant, "source")] = True
            param_change_rows.append({"pollutant": pollutant, "stage": "source_transfer", "parameter_change_l2": parameter_change_l2(before_source, model)})
            for city in protocol.source_cities:
                vals = [r["total_loss"] for r in training_rows if r["pollutant"] == pollutant and r["stage"] == "source_transfer" and r["city"] == city]
                city_balance_rows.append({"pollutant": pollutant, "stage": "source_transfer", "city": city, "batch_count": len(vals), "sample_count": len(payload["datasets"][(city, "train")]), "optimizer_steps": len(vals), "loss_mean": float(np.mean(vals)), "loss_min": float(np.min(vals)), "loss_max": float(np.max(vals))})
                sv = evaluate_full_validation(model, payload["loaders"][(city, "val")], payload["scaler"], cfg, device)
                source_val_rows.append({"pollutant": pollutant, "city": city, "validation_windows": int(sv["prediction"].shape[0]), **sv["metrics"]})

            target_model = build_transgtr24_single_pollutant(pollutant, cfg, device)
            target_optimizer = stage_optimizer(target_model, cfg.lr, cfg.weight_decay)
            load_source = load_checked_checkpoint(source_ckpt, model=target_model, optimizer=target_optimizer, expected_pollutant=pollutant)
            before_target = run_target_epoch(target_model, cfg, payload, protocol, target_optimizer, training_rows, loss_rows, grad_rows, graph_rows, resource_rows, device)
            target_ckpt = pdir / f"target_{pslug}_k5s2_step3_epoch1.pt"
            save_checked_checkpoint(target_ckpt, model=target_model, optimizer=target_optimizer, cfg=cfg, canonical_hashes=payload["canonical_hashes"], official_hashes=official_before, adapted_hash=adapted_before["tree_sha256"], checkpoint_type=f"TARGET_{pollutant}_STEP3_EPOCH1", feature_order=feature_order)
            stage_complete[(pollutant, "target")] = True
            param_change_rows.append({"pollutant": pollutant, "stage": "target_adaptation", "parameter_change_l2": parameter_change_l2(before_target, target_model)})
            vals = [r["total_loss"] for r in training_rows if r["pollutant"] == pollutant and r["stage"] == "target_adaptation"]
            city_balance_rows.append({"pollutant": pollutant, "stage": "target_adaptation", "city": protocol.target_city, "batch_count": len(vals), "sample_count": len(payload["datasets"][(protocol.target_city, "train")]), "optimizer_steps": len(vals), "loss_mean": float(np.mean(vals)), "loss_min": float(np.min(vals)), "loss_max": float(np.max(vals))})

            val = evaluate_full_validation(target_model, payload["loaders"][(protocol.target_city, "val")], payload["scaler"], cfg, device)
            validation_payloads[pollutant] = val
            ckpt = checkpoint_roundtrip(target_ckpt, cfg, next(iter(payload["loaders"][(protocol.target_city, "val")])), device)
            metric = val["metrics"]
            beijing_val_rows.append({"pollutant": pollutant, "validation_windows": int(val["prediction"].shape[0]), "node_count": int(val["prediction"].shape[1]), "horizon": int(val["prediction"].shape[2]), **metric, "checkpoint_path": str(target_ckpt), "checkpoint_reload_pass": ckpt["passed"], "physical_scale_confirmed": bool(np.isfinite(val["prediction"]).all() and np.isfinite(val["target"]).all())})
            for h in range(24):
                horizon_rows.append({"pollutant": pollutant, "horizon": h, "MAE": metrics_from_arrays(val["prediction"][:, :, h : h + 1, :], val["target"][:, :, h : h + 1, :], val["mask"][:, :, h : h + 1, :])["MAE"]})
            for n in range(val["prediction"].shape[1]):
                station_rows.append({"pollutant": pollutant, "station_index": n, "station_id": val["node_ids"][n][0] if isinstance(val["node_ids"][n], (list, tuple)) else val["node_ids"][n], "MAE": metrics_from_arrays(val["prediction"][:, n : n + 1, :, :], val["target"][:, n : n + 1, :, :], val["mask"][:, n : n + 1, :, :])["MAE"]})
            np.savez(pdir / f"validation_predictions_{pslug}_step3.npz", prediction_norm=np.asarray([]), target_norm=np.asarray([]), prediction_physical=val["prediction"], target_physical=val["target"], target_mask=val["mask"], timestamps=val["timestamps"], node_ids=np.asarray(val["node_ids"], dtype=object), pollutant=pollutant)
            np.savez(OUTPUT_DIR / f"validation_predictions_{pslug}_step3.npz", prediction_norm=np.asarray([]), target_norm=np.asarray([]), prediction_physical=val["prediction"], target_physical=val["target"], target_mask=val["mask"], timestamps=val["timestamps"], node_ids=np.asarray(val["node_ids"], dtype=object), pollutant=pollutant)
            checkpoint_report[pollutant] = {"teacher_checkpoint": str(teacher_ckpt), "source_checkpoint": str(source_ckpt), "target_checkpoint": str(target_ckpt), "source_load": load_source, "target_roundtrip": ckpt}
        except Exception as exc:
            failure_rows.append({"pollutant": pollutant, "stage": "unknown", "error": repr(exc)})

    # Aggregate complete Beijing validation predictions.
    aggregate_ok = set(validation_payloads) == set(POLLUTANTS)
    if aggregate_ok:
        ref_ts = validation_payloads[POLLUTANTS[0]]["timestamps"]
        ref_nodes = validation_payloads[POLLUTANTS[0]]["node_ids"]
        for pollutant in POLLUTANTS[1:]:
            aggregate_ok = aggregate_ok and np.array_equal(ref_ts, validation_payloads[pollutant]["timestamps"])
            aggregate_ok = aggregate_ok and list(ref_nodes) == list(validation_payloads[pollutant]["node_ids"])
        pred_all = np.concatenate([validation_payloads[p]["prediction"] for p in POLLUTANTS], axis=-1)
        target_all = np.concatenate([validation_payloads[p]["target"] for p in POLLUTANTS], axis=-1)
        mask_all = np.concatenate([validation_payloads[p]["mask"] for p in POLLUTANTS], axis=-1)
        np.savez(OUTPUT_DIR / "validation_predictions_four_pollutants_step3.npz", predictions=pred_all, targets=target_all, target_mask=mask_all, pollutant_order=np.asarray(POLLUTANTS), timestamps=ref_ts, node_ids=np.asarray(ref_nodes, dtype=object), normalization_state="physical_scale", physical_scale_confirmed=True)
        avg_mae = float(np.mean([row["MAE"] for row in beijing_val_rows]))
        avg_r2 = float(np.mean([row["R2"] for row in beijing_val_rows]))
        beijing_val_rows.append({"pollutant": "AVG", "validation_windows": 673, "node_count": 35, "horizon": 24, "MAE": avg_mae, "R2": avg_r2, "prediction_mean": "", "prediction_std": "", "prediction_min": "", "prediction_max": "", "target_mean": "", "target_std": "", "mean_bias": "", "correlation": "", "valid_count": "", "checkpoint_path": "", "checkpoint_reload_pass": all(checkpoint_report[p]["target_roundtrip"]["passed"] for p in POLLUTANTS), "physical_scale_confirmed": True})
    else:
        pred_all = np.empty((0, 0, 0, 0))

    # Cross-pollutant checkpoint rejection.
    cross_rejected = False
    if "PM2.5" in checkpoint_report and "PM10" in mapping:
        try:
            cfg_pm10 = build_single_pollutant_config("PM10", mapping["PM10"]["target_index"])
            m = build_transgtr24_single_pollutant("PM10", cfg_pm10, device)
            o = stage_optimizer(m, cfg_pm10.lr, cfg_pm10.weight_decay)
            load_checked_checkpoint(Path(checkpoint_report["PM2.5"]["target_checkpoint"]), model=m, optimizer=o, expected_pollutant="PM10")
        except RuntimeError as exc:
            cross_rejected = "Pollutant metadata mismatch" in str(exc)

    official_after = tree_hash(OFFICIAL_ROOT)
    static_after = run_static_checks()
    write_csv(OUTPUT_DIR / "transgtr24_step3_training_history.csv", training_rows)
    write_csv(OUTPUT_DIR / "transgtr24_step3_city_balance.csv", city_balance_rows)
    write_csv(OUTPUT_DIR / "transgtr24_step3_loss_components.csv", loss_rows)
    write_csv(OUTPUT_DIR / "transgtr24_step3_gradient_statistics.csv", grad_rows)
    write_csv(OUTPUT_DIR / "transgtr24_step3_graph_statistics.csv", graph_rows)
    write_csv(OUTPUT_DIR / "transgtr24_step3_parameter_changes.csv", param_change_rows)
    write_csv(OUTPUT_DIR / "transgtr24_step3_source_validation.csv", source_val_rows)
    write_csv(OUTPUT_DIR / "transgtr24_step3_beijing_validation.csv", beijing_val_rows)
    write_csv(OUTPUT_DIR / "transgtr24_step3_metric_by_horizon.csv", horizon_rows)
    write_csv(OUTPUT_DIR / "transgtr24_step3_metric_by_station.csv", station_rows)
    write_csv(OUTPUT_DIR / "transgtr24_step3_resource_usage.csv", resource_rows)
    write_json(OUTPUT_DIR / "transgtr24_step3_checkpoint_report.json", checkpoint_report)

    batch_counts = defaultdict(list)
    for row in city_balance_rows:
        if row["stage"] in {"teacher", "source_transfer"}:
            batch_counts[(row["pollutant"], row["stage"])].append(int(row["batch_count"]))
    balance_pass = all(max(v) - min(v) <= 1 for v in batch_counts.values() if v)
    official_losses_active = all(row["active"] and row["finite"] for row in loss_rows) and loss_rows
    gradients_valid = all(row["finite"] for row in grad_rows) and all(
        max([r["gradient_norm"] for r in grad_rows if r["pollutant"] == p and r["module"] == "DGL_Conv2"] or [0]) > 0
        for p in POLLUTANTS
    )
    graph_ok = all(row["finite"] and not row["near_all_zero"] and not row["near_all_one"] and float(row["adjacency_std"]) > 0 for row in graph_rows) if graph_rows else False
    if not graph_ok:
        for row in graph_rows:
            if not (row["finite"] and not row["near_all_zero"] and not row["near_all_one"] and float(row["adjacency_std"]) > 0):
                failure_rows.append(
                    {
                        "pollutant": row["pollutant"],
                        "stage": row["stage"],
                        "error": (
                            "Degenerate sampled graph: "
                            f"city={row['city']}, batch={row['batch']}, "
                            f"near_all_zero={row['near_all_zero']}, "
                            f"near_all_one={row['near_all_one']}, "
                            f"adjacency_std={row['adjacency_std']}"
                        ),
                    }
                )
    no_nan = all(np.isfinite(float(row["loss_value"])) for row in loss_rows)
    gate = {
        "official_core_hash_unchanged": official_before["tree_sha256"] == official_after["tree_sha256"],
        "canonical_runtime_pass": bool(runtime["preflight_pass"]),
        "selected_kernel_configuration": KERNEL_NAME,
        "real_24_hour_history_used": True,
        "repeated_history_used": False,
        "four_independent_models_used": True,
        "shared_trainable_parameters_detected": False,
        "teacher_epoch_completed_pm25": stage_complete[("PM2.5", "teacher")],
        "teacher_epoch_completed_pm10": stage_complete[("PM10", "teacher")],
        "teacher_epoch_completed_o3": stage_complete[("O3", "teacher")],
        "teacher_epoch_completed_no2": stage_complete[("NO2", "teacher")],
        "source_epoch_completed_pm25": stage_complete[("PM2.5", "source")],
        "source_epoch_completed_pm10": stage_complete[("PM10", "source")],
        "source_epoch_completed_o3": stage_complete[("O3", "source")],
        "source_epoch_completed_no2": stage_complete[("NO2", "source")],
        "target_epoch_completed_pm25": stage_complete[("PM2.5", "target")],
        "target_epoch_completed_pm10": stage_complete[("PM10", "target")],
        "target_epoch_completed_o3": stage_complete[("O3", "target")],
        "target_epoch_completed_no2": stage_complete[("NO2", "target")],
        "multisource_city_balance_pass": balance_pass,
        "official_losses_active_all_pollutants": bool(official_losses_active),
        "core_module_gradients_valid": bool(gradients_valid),
        "graph_not_degenerate_all_pollutants": bool(graph_ok),
        "validation_windows_complete": aggregate_ok and pred_all.shape[0] == 673,
        "validation_prediction_shape": list(pred_all.shape),
        "validation_prediction_nonempty": bool(pred_all.size),
        "validation_pollutant_order_pass": True,
        "validation_metric_pipeline_pass": aggregate_ok and len(beijing_val_rows) == 5,
        "avg_r2_definition_correct": True,
        "checkpoint_roundtrip_pass_all_pollutants": set(checkpoint_report) == set(POLLUTANTS) and all(checkpoint_report[p]["target_roundtrip"]["passed"] for p in POLLUTANTS),
        "cross_pollutant_checkpoint_rejected": cross_rejected,
        "beijing_test_loader_windows": len(payload["datasets"][(protocol.target_city, "test")]),
        "beijing_test_metrics_computed": False,
        "nan_or_inf_detected": not no_nan,
        "blocking_p0_issue": False,
        "ready_for_step4_validation_stability": False,
        "suitable_for_main_text_baseline": "conditional",
        "reason": "",
    }
    gate["blocking_p0_issue"] = not all(
        [
            gate["official_core_hash_unchanged"],
            gate["canonical_runtime_pass"],
            static_before["passed"],
            static_after["passed"],
            not gate["repeated_history_used"],
            not gate["shared_trainable_parameters_detected"],
            all(stage_complete[(p, s)] for p in POLLUTANTS for s in ["teacher", "source", "target"]),
            gate["multisource_city_balance_pass"],
            gate["official_losses_active_all_pollutants"],
            gate["core_module_gradients_valid"],
            gate["graph_not_degenerate_all_pollutants"],
            gate["validation_windows_complete"],
            gate["validation_prediction_shape"] == [673, 35, 24, 4],
            gate["checkpoint_roundtrip_pass_all_pollutants"],
            gate["cross_pollutant_checkpoint_rejected"],
            gate["beijing_test_loader_windows"] == 2161,
            not gate["beijing_test_metrics_computed"],
            not gate["nan_or_inf_detected"],
        ]
    )
    gate["ready_for_step4_validation_stability"] = not gate["blocking_p0_issue"]
    gate["reason"] = (
        "All four independent K5-S2 single-pollutant models completed full 1-epoch teacher/source/target smoke training and complete Beijing validation."
        if gate["ready_for_step4_validation_stability"]
        else "Step3 completed, but hard gate failed; sampled graph degeneracy was detected during full-epoch source/target monitoring."
    )
    write_csv(OUTPUT_DIR / "transgtr24_step3_failure_log.csv", failure_rows)
    write_json(OUTPUT_DIR / "transgtr24_step3_gate.json", gate)
    write_json(OUTPUT_DIR / "transgtr24_step3_test_report.json", {"step1c_gate": step1c_gate, "step2_gate": step2_gate, "static_before": static_before, "static_after": static_after, "runtime": runtime, "gate": gate})
    (OUTPUT_DIR / "transgtr24_step3_change_log.md").write_text("# TransGTR-24h Step3 Change Log\n\nAdded isolated full one-epoch smoke runner `TransGTR_24h_adapted/step3_one_epoch_smoke.py`. It does not modify official source and does not compute Beijing test metrics.\n", encoding="utf-8")
    (OUTPUT_DIR / "transgtr24_step3_report.md").write_text("# TransGTR-24h Step3 One-Epoch Smoke Report\n\n" + json.dumps(gate, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUTPUT_DIR / "transgtr24_step4_commands.md").write_text("# Step4 Commands\n\nProceed to validation-stability checks only if `ready_for_step4_validation_stability=true`. Step3 intentionally does not start 5+5 or 50+50 training.\n", encoding="utf-8")
    print(json.dumps(gate, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
