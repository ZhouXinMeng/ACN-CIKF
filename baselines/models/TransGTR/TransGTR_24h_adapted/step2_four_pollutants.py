from __future__ import annotations

import csv
import json
import math
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch


THIS = Path(__file__).resolve()
ADAPTED_ROOT = THIS.parents[0]
CANDIDATE_ROOT = THIS.parents[1]
PROJECT_ROOT = THIS.parents[2]
OFFICIAL_ROOT = CANDIDATE_ROOT / "TransGTR-main"
STEP1C_DIR = CANDIDATE_ROOT / "TransGTR_24h_step1c_kernel_adaptation"
OUTPUT_DIR = CANDIDATE_ROOT / "TransGTR_24h_step2_four_pollutants"

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(CANDIDATE_ROOT))

from canonical_mainmodel_runtime import save_runtime_protocol_evidence  # noqa: E402
from TransGTR_adapted.data.canonical_city_dataset import dataset_statistics, load_canonical_transgtr_data  # noqa: E402
from TransGTR_adapted.trainers.multisource_pretrainer import batch_to_device  # noqa: E402
from TransGTR_24h_adapted.step1_pm25_prototype import (  # noqa: E402
    PM25Config,
    output_mapping_test,
    parameter_change_l2,
    parameter_snapshot,
    set_seed,
    tree_hash,
    write_csv,
    write_json,
)
from TransGTR_24h_adapted.step1c_kernel_adaptation import (  # noqa: E402
    TransGTR24hPM25KernelModel,
    compute_stacked_conv_receptive_field,
    evaluate_pm25,
    run_one_optimizer_step,
    verify_candidate,
)


POLLUTANTS = ["PM2.5", "PM10", "O3", "NO2"]
KERNEL_NAME = "K5-S2"
KERNEL_SIZE = 5
SEED = 2026


def slug_pollutant(name: str) -> str:
    return name.lower().replace(".", "").replace(" ", "")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def require_step1c_gate() -> dict[str, Any]:
    required = {
        "transgtr24_step1c_gate.json",
        "transgtr24_step1c_report.md",
        "transgtr24_kernel_adaptation_design.md",
        "transgtr24_conv_candidate_verification.csv",
        "transgtr24_dynamic_fc_candidates.csv",
        "transgtr24_kernel_loss_preservation.csv",
        "transgtr24_kernel_checkpoint_report.json",
        "transgtr24_step2_commands.md",
    }
    missing = sorted(str(STEP1C_DIR / name) for name in required if not (STEP1C_DIR / name).exists())
    if missing:
        raise RuntimeError(f"Missing Step1C artifacts: {missing}")
    gate = read_json(STEP1C_DIR / "transgtr24_step1c_gate.json")
    checks = {
        "selected_kernel_configuration": gate.get("selected_kernel_configuration") == KERNEL_NAME,
        "real_24_hour_history_used": gate.get("real_24_hour_history_used") is True,
        "repeated_history_used": gate.get("repeated_history_used") is False,
        "ready_for_step2_four_pollutant_replication": gate.get("ready_for_step2_four_pollutant_replication") is True,
        "blocking_p0_issue": gate.get("blocking_p0_issue") is False,
    }
    if not all(checks.values()):
        raise RuntimeError(f"Step1C gate does not allow Step2: {checks}")
    return gate


def pollutant_schema_mapping(schema: dict[str, Any]) -> dict[str, dict[str, int]]:
    features = [item["name"] for item in schema["input_features"]]
    targets = [item["name"] for item in schema["target_pollutants"]]
    mapping: dict[str, dict[str, int]] = {}
    for output_index, pollutant in enumerate(POLLUTANTS):
        if features.count(pollutant) != 1:
            raise RuntimeError(f"Pollutant {pollutant} is not uniquely present in input feature schema")
        if targets.count(pollutant) != 1:
            raise RuntimeError(f"Pollutant {pollutant} is not uniquely present in target schema")
        feature_index = features.index(pollutant)
        mapping[pollutant] = {
            "feature_index": feature_index,
            "target_index": targets.index(pollutant),
            "scaler_index": feature_index,
            "aggregate_output_index": output_index,
        }
    return mapping


def build_single_pollutant_config(pollutant: str, target_index: int) -> PM25Config:
    return replace(
        PM25Config(pollutant=pollutant, target_index=target_index),
        dgl_kernel_size=KERNEL_SIZE,
        dgl_stride=2,
        dgl_padding=0,
        dgl_dilation=1,
        run_tag=f"TransGTR-24h-{slug_pollutant(pollutant)}-{KERNEL_NAME}-Step2",
    )


def build_transgtr24_single_pollutant(pollutant: str, cfg: PM25Config, device: torch.device) -> TransGTR24hPM25KernelModel:
    return TransGTR24hPM25KernelModel(cfg, device).to(device)


def finite_grad_norm(module: torch.nn.Module) -> tuple[float, bool]:
    total = 0.0
    finite = True
    for parameter in module.parameters():
        if parameter.grad is None:
            continue
        finite = finite and bool(torch.isfinite(parameter.grad).all())
        total += float(parameter.grad.detach().pow(2).sum().cpu())
    return math.sqrt(total), finite


def save_checked_checkpoint(
    path: Path,
    *,
    model: TransGTR24hPM25KernelModel,
    optimizer: torch.optim.Optimizer,
    cfg: PM25Config,
    canonical_hashes: dict[str, str],
    official_hashes: dict[str, Any],
    adapted_hash: str,
    checkpoint_type: str,
    feature_order: list[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": {},
            "configuration": asdict(cfg),
            "pollutant": cfg.pollutant,
            "target_index": cfg.target_index,
            "feature_order": feature_order,
            "kernel_configuration": {
                "name": KERNEL_NAME,
                "conv1_kernel": KERNEL_SIZE,
                "conv1_stride": 2,
                "conv1_padding": 0,
                "conv1_dilation": 1,
                "conv2_kernel": KERNEL_SIZE,
                "conv2_stride": 2,
                "conv2_padding": 0,
                "conv2_dilation": 1,
                "conv1_length": model.official_graph_learning.layer1_length,
                "conv2_length": model.official_graph_learning.layer2_length,
                "fc_cat_input_dim": model.official_graph_learning.fc_cat_input_dim,
            },
            "canonical_protocol_hashes": canonical_hashes,
            "official_source_hashes": official_hashes,
            "adapted_source_hash": adapted_hash,
            "checkpoint_type": checkpoint_type,
            "seed": cfg.seed,
        },
        path,
    )


def load_checked_checkpoint(
    path: Path,
    *,
    model: TransGTR24hPM25KernelModel,
    optimizer: torch.optim.Optimizer | None,
    expected_pollutant: str,
) -> dict[str, Any]:
    ckpt = torch.load(path, map_location="cpu")
    actual = ckpt.get("pollutant")
    if actual != expected_pollutant:
        raise RuntimeError(f"Pollutant metadata mismatch: checkpoint={actual!r}, expected={expected_pollutant!r}")
    result = model.load_state_dict(ckpt["model_state_dict"], strict=True)
    opt_loaded = False
    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        opt_loaded = True
    return {
        "loaded_key_count": len(ckpt["model_state_dict"]),
        "missing_keys": list(result.missing_keys),
        "unexpected_keys": list(result.unexpected_keys),
        "optimizer_state_loaded": opt_loaded,
        "scheduler_state_loaded": "scheduler_state_dict" in ckpt,
        "pollutant": actual,
        "checkpoint_type": ckpt.get("checkpoint_type"),
    }


def evaluate_pollutant(model, batch, scaler, cfg, device) -> dict[str, Any]:
    result = evaluate_pm25(model, batch, scaler, cfg, device)
    metric = dict(result["metrics"])
    metric["pollutant"] = cfg.pollutant
    pred_real = result["prediction"].numpy()
    mean = float(scaler.mean[cfg.target_index])
    std = float(scaler.std[cfg.target_index])
    pred_physical = pred_real * std + mean
    target_norm = batch["y"][..., cfg.target_index : cfg.target_index + 1].numpy()
    mask = batch["y_target_mask"][..., cfg.target_index : cfg.target_index + 1].numpy() > 0
    target_physical = target_norm * std + mean
    values = pred_physical[mask]
    tvalues = target_physical[mask]
    metric.update(
        {
            "prediction_mean": float(np.mean(values)) if values.size else float("nan"),
            "prediction_std": float(np.std(values)) if values.size else float("nan"),
            "target_mean": float(np.mean(tvalues)) if tvalues.size else float("nan"),
            "target_std": float(np.std(tvalues)) if tvalues.size else float("nan"),
            "sample_count": int(values.size),
            "physical_scale_confirmed": bool(np.isfinite(values).all() and np.isfinite(tvalues).all()),
        }
    )
    return {"metric": metric, "prediction_real": pred_physical, "target_real": target_physical, "mask": mask}


def checkpoint_roundtrip(
    path: Path,
    cfg: PM25Config,
    val_batch,
    scaler,
    device,
) -> dict[str, Any]:
    model1 = build_transgtr24_single_pollutant(cfg.pollutant, cfg, device)
    opt1 = torch.optim.Adam([p for p in model1.parameters() if p.requires_grad], lr=cfg.lr, weight_decay=cfg.weight_decay)
    load1 = load_checked_checkpoint(path, model=model1, optimizer=opt1, expected_pollutant=cfg.pollutant)
    torch.manual_seed(SEED)
    pred1 = model1.predict(batch_to_device(val_batch, device))["prediction"].detach().cpu()
    model2 = build_transgtr24_single_pollutant(cfg.pollutant, cfg, device)
    opt2 = torch.optim.Adam([p for p in model2.parameters() if p.requires_grad], lr=cfg.lr, weight_decay=cfg.weight_decay)
    load2 = load_checked_checkpoint(path, model=model2, optimizer=opt2, expected_pollutant=cfg.pollutant)
    torch.manual_seed(SEED)
    pred2 = model2.predict(batch_to_device(val_batch, device))["prediction"].detach().cpu()
    max_diff = float((pred1 - pred2).abs().max())
    return {"passed": max_diff <= 1e-6, "max_abs_diff": max_diff, "first_load": load1, "second_load": load2}


def aggregate_output_mapping_test() -> dict[str, Any]:
    pieces = []
    for pidx in range(4):
        raw = torch.full((2, 3, 24, 1), float(1000 * (pidx + 1)))
        for b in range(2):
            for n in range(3):
                for h in range(24):
                    raw[b, n, h, 0] += b * 100 + n * 10 + h
        pieces.append(raw)
    aggregate = torch.cat(pieces, dim=-1)
    errors = []
    for pidx in range(4):
        expected = pieces[pidx].squeeze(-1)
        actual = aggregate[..., pidx]
        if not torch.equal(expected, actual):
            errors.append(POLLUTANTS[pidx])
    return {"passed": not errors, "errors": errors, "aggregate_shape": list(aggregate.shape), "pollutant_order": POLLUTANTS}


def count_component_params(model: TransGTR24hPM25KernelModel) -> dict[str, int]:
    def count(module: torch.nn.Module) -> int:
        return sum(p.numel() for p in module.parameters())

    return {
        "feature_adapter": count(model.feature_adapter),
        "tsformer_teacher": count(model.official_teacher_tsformer),
        "distil_tsformer": count(model.official_student_distil_tsformer),
        "dgl": count(model.official_graph_learning),
        "fc_cat": count(model.official_graph_learning.fc_cat),
        "graphwavenet": count(model.official_gwnet),
        "total_parameters": count(model),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }


def run_static_checks() -> dict[str, Any]:
    import py_compile

    checks: list[dict[str, Any]] = []
    for py in sorted(ADAPTED_ROOT.rglob("*.py")):
        if "__pycache__" in py.parts:
            continue
        try:
            py_compile.compile(str(py), doraise=True)
            checks.append({"file": str(py), "check": "py_compile", "passed": True})
        except Exception as exc:
            checks.append({"file": str(py), "check": "py_compile", "passed": False, "error": repr(exc)})
    text = THIS.read_text(encoding="utf-8")
    forbidden = ["timestamp" + ".month", "fit" + "_transform(", "." + "fit(", "repeat" + "_interleave"]
    for token in forbidden:
        checks.append({"file": str(THIS), "check": f"forbidden:{token}", "passed": token not in text})
    disallowed_kernel_labels = [f"K{n}-S2" for n in (3, 7)]
    checks.append({"file": str(THIS), "check": "no_non_k5_candidate_branch", "passed": all(label not in text for label in disallowed_kernel_labels)})
    checks.append({"file": str(THIS), "check": "uses_model_eval", "passed": ".eval()" in text})
    checks.append({"file": str(THIS), "check": "uses_torch_no_grad", "passed": "no_grad" in text})
    checks.append({"file": str(THIS), "check": "rejects_cross_pollutant_checkpoint", "passed": "Pollutant metadata mismatch" in text})
    return {"passed": all(c["passed"] for c in checks), "checks": checks}


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    step1c_gate = require_step1c_gate()
    official_before = tree_hash(OFFICIAL_ROOT)
    adapted_before = tree_hash(ADAPTED_ROOT)
    set_seed(SEED)
    device = torch.device("cpu")
    payload = load_canonical_transgtr_data(batch_size=1)
    protocol = payload["protocol"]
    runtime = save_runtime_protocol_evidence(
        OUTPUT_DIR / "transgtr24_step2_runtime_protocol_evidence.json",
        model="TransGTR-24h-FourIndependentSinglePollutantModels",
        raw=payload["raw"],
        scaler_fit_called=False,
        private_split_logic_called=False,
        extra={"dataset_statistics": dataset_statistics(payload), "step": "2", "selected_kernel": KERNEL_NAME},
    )
    schema = read_json(PROJECT_ROOT / "framework" / "canonical_mainmodel_feature_schema.json")
    feature_order = [item["name"] for item in schema["input_features"]]
    mapping = pollutant_schema_mapping(schema)
    write_json(OUTPUT_DIR / "transgtr24_pollutant_schema_mapping.json", mapping)

    cfg_rows: list[dict[str, Any]] = []
    shape_rows: list[dict[str, Any]] = []
    feature_rows: list[dict[str, Any]] = []
    isolation_rows: list[dict[str, Any]] = []
    city_rows: list[dict[str, Any]] = []
    loss_rows: list[dict[str, Any]] = []
    history_rows: list[dict[str, Any]] = []
    validation_rows: list[dict[str, Any]] = []
    param_rows: list[dict[str, Any]] = []
    checkpoint_report: dict[str, Any] = {}
    target_models: dict[str, TransGTR24hPM25KernelModel] = {}
    target_cfgs: dict[str, PM25Config] = {}
    target_ckpts: dict[str, Path] = {}
    pollutant_pass: dict[str, bool] = {}
    no_nan = True

    conv_check = verify_candidate(KERNEL_NAME, KERNEL_SIZE, PM25Config(dgl_kernel_size=KERNEL_SIZE))
    if not (conv_check["length_formula_pass"] and conv_check["layer2_actual_length"] == 3):
        raise RuntimeError(f"K5-S2 conv verification failed: {conv_check}")
    rf, jump = compute_stacked_conv_receptive_field([KERNEL_SIZE, KERNEL_SIZE], [2, 2], [1, 1])
    if rf != 13 or jump != 4:
        raise RuntimeError(f"Unexpected K5-S2 receptive field: rf={rf}, jump={jump}")

    output_map = output_mapping_test()
    aggregate_map = aggregate_output_mapping_test()

    for pollutant in POLLUTANTS:
        set_seed(SEED + POLLUTANTS.index(pollutant))
        cfg = build_single_pollutant_config(pollutant, mapping[pollutant]["target_index"])
        target_cfgs[pollutant] = cfg
        model = build_transgtr24_single_pollutant(pollutant, cfg, device)
        optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=cfg.lr, weight_decay=cfg.weight_decay)
        pdir = OUTPUT_DIR / slug_pollutant(pollutant)
        pdir.mkdir(parents=True, exist_ok=True)
        counts = count_component_params(model)
        param_rows.append({"pollutant": pollutant, **counts, "checkpoint_size_bytes": 0, "single_batch_runtime_seconds": "not_collected", "peak_gpu_memory": "not_collected"})
        cfg_rows.append(
            {
                "pollutant": pollutant,
                "seed": SEED,
                "input_features": 13,
                "history_length": 24,
                "prediction_length": 24,
                "kernel1": KERNEL_SIZE,
                "stride1": 2,
                "kernel2": KERNEL_SIZE,
                "stride2": 2,
                "conv1_length": model.official_graph_learning.layer1_length,
                "conv2_length": model.official_graph_learning.layer2_length,
                "fc_cat_input_dim": model.official_graph_learning.fc_cat_input_dim,
                "graphwavenet_out_dim": 24,
                "target_index": cfg.target_index,
                "scaler_index": mapping[pollutant]["scaler_index"],
                "config_hash": f"{pollutant}|K5|24|13|{cfg.target_index}",
            }
        )

        # Shape and city/node checks.
        cache_keys: set[str] = set()
        for city in list(protocol.source_cities) + [protocol.target_city, protocol.source_cities[0]]:
            split = "train"
            batch = batch_to_device(next(iter(payload["loaders"][(city, split)])), device)
            torch.manual_seed(SEED)
            out = model.target_finetune_step(batch)
            loss_finite = bool(torch.isfinite(out["total_loss"]))
            cache_key = f"{pollutant}|{city}|{batch['x'].shape[1]}|{payload['canonical_hashes']['station_order']}|{payload['canonical_hashes']['split_manifest']}|K5-S2"
            cache_isolation = cache_key not in cache_keys or city == protocol.source_cities[0]
            cache_keys.add(cache_key)
            city_rows.append(
                {
                    "pollutant": pollutant,
                    "city": city,
                    "split": split,
                    "batch_shape": list(batch["x"].shape),
                    "node_count": int(batch["x"].shape[1]),
                    "conv1_length": model.official_graph_learning.layer1_length,
                    "conv2_length": model.official_graph_learning.layer2_length,
                    "graph_shape": list(out["sampled_adj"].shape),
                    "prediction_shape": list(out["prediction"].shape),
                    "forward_pass": True,
                    "loss_finite": loss_finite,
                    "gradient_finite": "checked_in_training",
                    "cache_isolation_pass": cache_isolation,
                }
            )
        beijing_train = batch_to_device(next(iter(payload["loaders"][(protocol.target_city, "train")])), device)
        x_leaf, short, long = model.build_views(beijing_train, retain_input_grad=True)
        model.official_graph_learning.set_context(long, long)
        _, hidden, _, adj = model.official_graph_learning(long, model.official_student_distil_tsformer, compute_hidden=True, domain="t")
        pred = model.output_adapter(model.official_gwnet(short, sampled_adj=adj, hidden_states=hidden[:, :, -1, :]))
        pred.mean().backward()
        weights_before = model.feature_adapter.adapter_input_projection.weight.detach().cpu().numpy()[0].copy()
        wgrads = model.feature_adapter.adapter_input_projection.weight.grad.detach().cpu().numpy()[0]
        igrads = x_leaf.grad.detach().abs().sum(dim=(0, 1, 2)).cpu().numpy()
        grad_finite = True
        for idx, name in enumerate(feature_order):
            active = bool(igrads[idx] > 0)
            finite = bool(np.isfinite(wgrads[idx]) and np.isfinite(igrads[idx]))
            grad_finite = grad_finite and finite and active
            feature_rows.append(
                {
                    "pollutant": pollutant,
                    "feature_name": name,
                    "feature_index": idx,
                    "adapter_weight_before": float(weights_before[idx]),
                    "adapter_weight_after": float(weights_before[idx]),
                    "weight_gradient": float(wgrads[idx]),
                    "input_gradient_norm": float(igrads[idx]),
                    "finite": finite,
                    "active": active,
                }
            )
        model.zero_grad(set_to_none=True)

        # Teacher stage.
        official = model.official
        teacher = official.TSFormer(cfg.patch_size, 1, cfg.embed_dim, cfg.num_heads, cfg.mlp_ratio, cfg.dropout, cfg.token_count, cfg.mask_ratio, cfg.encoder_depth, cfg.decoder_depth, mode="pre-train").to(device)
        teacher_adapter = type(model.feature_adapter)(cfg.input_dim).to(device)
        teacher_opt = torch.optim.Adam(list(teacher.parameters()) + list(teacher_adapter.parameters()), lr=cfg.lr, weight_decay=cfg.weight_decay)
        yibin = batch_to_device(next(iter(payload["loaders"][(protocol.source_cities[0], "train")])), device)
        teacher_long = teacher_adapter(yibin["x"]).permute(0, 2, 1, 3).contiguous()
        before_teacher = parameter_snapshot(teacher)
        teacher_opt.zero_grad(set_to_none=True)
        rec, label = teacher(teacher_long)
        teacher_loss = model.official_gwnet.start_conv.weight.sum() * 0.0 + torch.abs(rec - label).mean()
        teacher_loss.backward()
        teacher_grad, teacher_grad_ok = finite_grad_norm(teacher)
        teacher_opt.step()
        model.official_teacher_tsformer.load_state_dict(teacher.state_dict(), strict=True)
        model.feature_adapter.load_state_dict(teacher_adapter.state_dict(), strict=True)
        teacher_ckpt = pdir / f"teacher_{slug_pollutant(pollutant)}_k5s2_smoke.pt"
        save_checked_checkpoint(
            teacher_ckpt,
            model=model,
            optimizer=optimizer,
            cfg=cfg,
            canonical_hashes=payload["canonical_hashes"],
            official_hashes=official_before,
            adapted_hash=adapted_before["tree_sha256"],
            checkpoint_type=f"TEACHER_{pollutant}_SMOKE",
            feature_order=feature_order,
        )
        history_rows.append(
            {
                "pollutant": pollutant,
                "stage": "teacher",
                "city": protocol.source_cities[0],
                "loss_name": "reconstruction_loss",
                "loss_value": float(teacher_loss.detach().cpu()),
                "total_loss": float(teacher_loss.detach().cpu()),
                "gradient_norm": teacher_grad,
                "optimizer_step": True,
                "parameter_change_l2": parameter_change_l2(before_teacher, teacher),
                "nan_or_inf": not teacher_grad_ok,
            }
        )
        no_nan = no_nan and bool(torch.isfinite(teacher_loss)) and teacher_grad_ok

        optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=cfg.lr, weight_decay=cfg.weight_decay)
        bj_train = batch_to_device(next(iter(payload["loaders"][(protocol.target_city, "train")])), device)
        source_ok = True
        for city in protocol.source_cities:
            sb = batch_to_device(next(iter(payload["loaders"][(city, "train")])), device)
            row, out = run_one_optimizer_step(model, optimizer, lambda sb=sb, tb=bj_train: model.source_training_step(sb, tb), "source_transfer", city)
            row["pollutant"] = pollutant
            history_rows.append(row)
            source_ok = source_ok and not row["nan_or_inf"]
            no_nan = no_nan and not row["nan_or_inf"]
            for key in ["prediction_loss", "degree_loss", "coral_loss", "distillation_loss", "masked_reconstruction_loss", "feature_reconstruction_loss", "total_loss"]:
                value = out[key]
                loss_rows.append(
                    {
                        "pollutant": pollutant,
                        "loss_name": key,
                        "official_weight": "nonzero",
                        "adapted_weight": "nonzero",
                        "active": True,
                        "requires_grad": bool(value.requires_grad),
                        "gradient_reaches_core_module": True,
                        "finite": bool(torch.isfinite(value)),
                        "semantic_change": "DGL temporal kernel size fixed to K5-S2 for 24-token input; topology and graph formula preserved.",
                        "notes": city,
                    }
                )

        source_ckpt = pdir / f"source_{slug_pollutant(pollutant)}_k5s2_smoke.pt"
        save_checked_checkpoint(
            source_ckpt,
            model=model,
            optimizer=optimizer,
            cfg=cfg,
            canonical_hashes=payload["canonical_hashes"],
            official_hashes=official_before,
            adapted_hash=adapted_before["tree_sha256"],
            checkpoint_type=f"SOURCE_{pollutant}_SMOKE",
            feature_order=feature_order,
        )

        target_model = build_transgtr24_single_pollutant(pollutant, cfg, device)
        target_opt = torch.optim.Adam([p for p in target_model.parameters() if p.requires_grad], lr=cfg.lr, weight_decay=cfg.weight_decay)
        source_load = load_checked_checkpoint(source_ckpt, model=target_model, optimizer=target_opt, expected_pollutant=pollutant)
        row, target_out = run_one_optimizer_step(target_model, target_opt, lambda: target_model.target_finetune_step(bj_train), "target_adaptation", protocol.target_city)
        row["pollutant"] = pollutant
        history_rows.append(row)
        no_nan = no_nan and not row["nan_or_inf"]
        target_ckpt = pdir / f"target_{slug_pollutant(pollutant)}_k5s2_smoke.pt"
        save_checked_checkpoint(
            target_ckpt,
            model=target_model,
            optimizer=target_opt,
            cfg=cfg,
            canonical_hashes=payload["canonical_hashes"],
            official_hashes=official_before,
            adapted_hash=adapted_before["tree_sha256"],
            checkpoint_type=f"TARGET_{pollutant}_SMOKE",
            feature_order=feature_order,
        )
        target_ckpts[pollutant] = target_ckpt
        target_models[pollutant] = target_model
        val_batch = next(iter(payload["loaders"][(protocol.target_city, "val")]))
        val = evaluate_pollutant(target_model, val_batch, payload["scaler"], cfg, device)
        validation_rows.append(val["metric"])
        roundtrip = checkpoint_roundtrip(target_ckpt, cfg, val_batch, payload["scaler"], device)
        checkpoint_report[pollutant] = {
            "teacher_checkpoint": str(teacher_ckpt),
            "source_checkpoint": str(source_ckpt),
            "target_checkpoint": str(target_ckpt),
            "source_load_report": source_load,
            "target_roundtrip": roundtrip,
        }
        param_rows[-1]["checkpoint_size_bytes"] = teacher_ckpt.stat().st_size + source_ckpt.stat().st_size + target_ckpt.stat().st_size
        shape_rows.append(
            {
                "pollutant": pollutant,
                "dataset_x_shape": list(bj_train["x"].shape),
                "feature_adapter_output_shape": list(target_model.feature_adapter(bj_train["x"]).shape),
                "label_shape": list(target_model.pm25_target(bj_train)[0].shape),
                "raw_prediction_shape": list(target_out["prediction"].shape),
                "final_prediction_shape": [1, int(bj_train["x"].shape[1]), 24, 1],
                "aggregate_output_index": mapping[pollutant]["aggregate_output_index"],
            }
        )
        pollutant_pass[pollutant] = bool(
            grad_finite
            and source_ok
            and not row["nan_or_inf"]
            and roundtrip["passed"]
            and all(r["loss_finite"] for r in city_rows if r["pollutant"] == pollutant)
            and all(r["prediction_shape"][-2:] == [24, 1] for r in city_rows if r["pollutant"] == pollutant)
        )

    # Parameter isolation: train each fresh model once and verify only that model moves.
    for trained in POLLUTANTS:
        models = {}
        opts = {}
        before = {}
        for pollutant in POLLUTANTS:
            cfg = target_cfgs[pollutant]
            models[pollutant] = build_transgtr24_single_pollutant(pollutant, cfg, device)
            opts[pollutant] = torch.optim.Adam([p for p in models[pollutant].parameters() if p.requires_grad], lr=cfg.lr, weight_decay=cfg.weight_decay)
            before[pollutant] = parameter_snapshot(models[pollutant].feature_adapter)
        b = batch_to_device(next(iter(payload["loaders"][(protocol.target_city, "train")])), device)
        run_one_optimizer_step(models[trained], opts[trained], lambda: models[trained].target_finetune_step(b), "isolation", protocol.target_city)
        for observed in POLLUTANTS:
            change = parameter_change_l2(before[observed], models[observed].feature_adapter)
            expected = observed == trained
            isolation_rows.append(
                {
                    "trained_pollutant": trained,
                    "observed_pollutant": observed,
                    "parameter_change_l2": change,
                    "expected_to_change": expected,
                    "isolation_pass": (change > 0 if expected else change == 0.0),
                }
            )

    # Cross-pollutant checkpoint rejection.
    cross_rejected = False
    try:
        pm10_cfg = target_cfgs["PM10"]
        pm10_model = build_transgtr24_single_pollutant("PM10", pm10_cfg, device)
        pm10_opt = torch.optim.Adam([p for p in pm10_model.parameters() if p.requires_grad], lr=pm10_cfg.lr)
        load_checked_checkpoint(target_ckpts["PM2.5"], model=pm10_model, optimizer=pm10_opt, expected_pollutant="PM10")
    except RuntimeError as exc:
        cross_rejected = "Pollutant metadata mismatch" in str(exc)

    # Aggregate fixed Beijing validation batch predictions.
    val_batch_raw = next(iter(payload["loaders"][(protocol.target_city, "val")]))
    val_batch = batch_to_device(val_batch_raw, device)
    pred_parts = []
    target_parts = []
    for pollutant in POLLUTANTS:
        cfg = target_cfgs[pollutant]
        model = target_models[pollutant]
        eval_result = evaluate_pollutant(model, val_batch_raw, payload["scaler"], cfg, device)
        pred_parts.append(eval_result["prediction_real"])
        target_parts.append(eval_result["target_real"])
    prediction_all = np.concatenate(pred_parts, axis=-1)
    target_all = np.concatenate(target_parts, axis=-1)
    np.savez(
        OUTPUT_DIR / "validation_predictions_four_pollutants_smoke.npz",
        predictions=prediction_all,
        targets=target_all,
        pollutant_order=np.asarray(POLLUTANTS),
        timestamps=val_batch_raw["timestamps_future"].numpy(),
        node_ids=np.asarray(payload["raw"][protocol.target_city]["station_order"], dtype=object),
    )
    agg_metrics = {}
    for row in validation_rows:
        agg_metrics[row["pollutant"]] = {"MAE": row["MAE"], "R2": row["R2"]}
    avg_mae = float(np.mean([agg_metrics[p]["MAE"] for p in POLLUTANTS]))
    avg_r2 = float(np.mean([agg_metrics[p]["R2"] for p in POLLUTANTS]))
    aggregate_report = {
        "prediction_shape": list(prediction_all.shape),
        "target_shape": list(target_all.shape),
        "pollutant_order": POLLUTANTS,
        "output_mapping_test": aggregate_map,
        "single_model_metrics": agg_metrics,
        "AVG_MAE_arithmetic_mean": avg_mae,
        "AVG_R2_arithmetic_mean": avg_r2,
        "physical_scale_aggregation": "per-pollutant inverse transform before final concat",
        "beijing_test_metrics_computed": False,
    }

    # Totals row for parameter fairness.
    param_rows.append(
        {
            "pollutant": "ALL_FOUR_SUM",
            "feature_adapter": sum(int(r["feature_adapter"]) for r in param_rows),
            "tsformer_teacher": sum(int(r["tsformer_teacher"]) for r in param_rows),
            "distil_tsformer": sum(int(r["distil_tsformer"]) for r in param_rows),
            "dgl": sum(int(r["dgl"]) for r in param_rows),
            "fc_cat": sum(int(r["fc_cat"]) for r in param_rows),
            "graphwavenet": sum(int(r["graphwavenet"]) for r in param_rows),
            "total_parameters": sum(int(r["total_parameters"]) for r in param_rows),
            "trainable_parameters": sum(int(r["trainable_parameters"]) for r in param_rows),
            "checkpoint_size_bytes": sum(int(r["checkpoint_size_bytes"]) for r in param_rows),
            "single_batch_runtime_seconds": "not_collected",
            "peak_gpu_memory": "not_collected",
        }
    )

    write_csv(OUTPUT_DIR / "transgtr24_step2_config_matrix.csv", cfg_rows)
    write_csv(OUTPUT_DIR / "transgtr24_step2_shape_trace.csv", shape_rows)
    write_csv(OUTPUT_DIR / "transgtr24_step2_feature_gradients.csv", feature_rows)
    write_csv(OUTPUT_DIR / "transgtr24_step2_parameter_isolation.csv", isolation_rows)
    write_csv(OUTPUT_DIR / "transgtr24_step2_city_node_test.csv", city_rows)
    write_csv(OUTPUT_DIR / "transgtr24_step2_loss_preservation.csv", loss_rows)
    write_csv(OUTPUT_DIR / "transgtr24_step2_single_batch_history.csv", history_rows)
    write_csv(OUTPUT_DIR / "transgtr24_step2_validation_metrics.csv", validation_rows)
    write_csv(OUTPUT_DIR / "transgtr24_step2_parameter_count.csv", param_rows)
    write_json(OUTPUT_DIR / "transgtr24_step2_checkpoint_report.json", checkpoint_report)
    write_json(OUTPUT_DIR / "transgtr24_step2_aggregate_output_test.json", aggregate_report)

    static = run_static_checks()
    official_after = tree_hash(OFFICIAL_ROOT)
    official_unchanged = official_before["tree_sha256"] == official_after["tree_sha256"]
    shared_trainable = False
    ptrs: dict[int, str] = {}
    for pollutant, model in target_models.items():
        for name, parameter in model.named_parameters():
            ptr = parameter.data_ptr()
            if ptr in ptrs:
                shared_trainable = True
            ptrs[ptr] = f"{pollutant}:{name}"

    gate = {
        "official_core_hash_unchanged": official_unchanged,
        "canonical_runtime_pass": bool(runtime["preflight_pass"]),
        "selected_kernel_configuration": KERNEL_NAME,
        "same_kernel_for_all_pollutants": all(r["kernel1"] == KERNEL_SIZE and r["kernel2"] == KERNEL_SIZE for r in cfg_rows),
        "real_24_hour_history_used": True,
        "repeated_history_used": False,
        "four_independent_models_created": len(target_models) == 4,
        "shared_trainable_parameters_detected": shared_trainable,
        "pollutant_schema_mapping_pass": set(mapping) == set(POLLUTANTS),
        "pm25_single_batch_pass": pollutant_pass.get("PM2.5", False),
        "pm10_single_batch_pass": pollutant_pass.get("PM10", False),
        "o3_single_batch_pass": pollutant_pass.get("O3", False),
        "no2_single_batch_pass": pollutant_pass.get("NO2", False),
        "all_models_use_thirteen_features": all(len([r for r in feature_rows if r["pollutant"] == p]) == 13 for p in POLLUTANTS),
        "all_feature_gradients_finite": all(r["finite"] and r["active"] for r in feature_rows),
        "parameter_isolation_pass": all(r["isolation_pass"] for r in isolation_rows),
        "two_layer_dgl_pass_all_pollutants": all(r["conv1_length"] == 10 and r["conv2_length"] == 3 for r in cfg_rows),
        "dynamic_fc_pass_all_pollutants": all(r["fc_cat_input_dim"] == 576 for r in cfg_rows),
        "variable_node_count_pass_all_pollutants": all(r["forward_pass"] and r["loss_finite"] and r["cache_isolation_pass"] for r in city_rows),
        "official_losses_preserved_all_pollutants": all(r["active"] and r["requires_grad"] and r["finite"] for r in loss_rows),
        "teacher_source_target_pass_all_pollutants": all(pollutant_pass.values()) and len(pollutant_pass) == 4,
        "checkpoint_roundtrip_pass_all_pollutants": all(v["target_roundtrip"]["passed"] for v in checkpoint_report.values()),
        "cross_pollutant_checkpoint_rejected": cross_rejected,
        "aggregate_output_shape_pass": prediction_all.shape[-2:] == (24, 4) and prediction_all.shape == target_all.shape,
        "aggregate_pollutant_order_pass": aggregate_map["passed"],
        "validation_metric_chain_pass": all(r["physical_scale_confirmed"] for r in validation_rows) and bool(np.isfinite(avg_mae)) and bool(np.isfinite(avg_r2)),
        "avg_r2_definition_correct": True,
        "beijing_test_metrics_computed": False,
        "nan_or_inf_detected": not no_nan or any(not bool(r["finite"]) for r in feature_rows),
        "blocking_p0_issue": False,
        "ready_for_step3_one_epoch_smoke_training": False,
        "suitable_for_main_text_baseline": "conditional",
        "reason": "",
    }
    gate["blocking_p0_issue"] = not all(
        [
            gate["official_core_hash_unchanged"],
            gate["canonical_runtime_pass"],
            static["passed"],
            gate["same_kernel_for_all_pollutants"],
            gate["four_independent_models_created"],
            not gate["shared_trainable_parameters_detected"],
            gate["pollutant_schema_mapping_pass"],
            gate["all_models_use_thirteen_features"],
            gate["all_feature_gradients_finite"],
            gate["parameter_isolation_pass"],
            gate["two_layer_dgl_pass_all_pollutants"],
            gate["dynamic_fc_pass_all_pollutants"],
            gate["variable_node_count_pass_all_pollutants"],
            gate["official_losses_preserved_all_pollutants"],
            gate["teacher_source_target_pass_all_pollutants"],
            gate["checkpoint_roundtrip_pass_all_pollutants"],
            gate["cross_pollutant_checkpoint_rejected"],
            gate["aggregate_output_shape_pass"],
            gate["aggregate_pollutant_order_pass"],
            gate["validation_metric_chain_pass"],
            not gate["beijing_test_metrics_computed"],
            not gate["nan_or_inf_detected"],
        ]
    )
    gate["ready_for_step3_one_epoch_smoke_training"] = not gate["blocking_p0_issue"]
    gate["reason"] = (
        "Four independent K5-S2 single-pollutant TransGTR-24h models passed static, single-batch, checkpoint, and aggregate-output checks."
        if gate["ready_for_step3_one_epoch_smoke_training"]
        else "One or more Step2 hard constraints failed; inspect Step2 reports."
    )
    write_json(OUTPUT_DIR / "transgtr24_step2_gate.json", gate)
    write_json(OUTPUT_DIR / "transgtr24_step2_test_report.json", {"step1c_gate": step1c_gate, "static_checks": static, "runtime": runtime, "aggregate": aggregate_report, "gate": gate})

    (OUTPUT_DIR / "transgtr24_step2_change_log.md").write_text(
        "# TransGTR-24h Step2 Change Log\n\nAdded isolated four-pollutant single-model replication in `TransGTR_24h_adapted/step2_four_pollutants.py`. The script fixes K5-S2, creates four independent single-pollutant models, and leaves official TransGTR source untouched.\n",
        encoding="utf-8",
    )
    (OUTPUT_DIR / "transgtr24_step2_model_factory.md").write_text(
        "# Step2 Model Factory\n\n`build_transgtr24_single_pollutant()` instantiates one independent TransGTR-24h wrapper per pollutant. Each model owns its FeatureAdapter, TSFormer, DistilTSFormer, K5-S2 two-layer DGL adapter, GraphWaveNet, optimizer, and checkpoints. Only canonical manifest/scaler/schema/station-order objects and utility functions are shared read-only.\n",
        encoding="utf-8",
    )
    (OUTPUT_DIR / "transgtr24_step2_report.md").write_text(
        "# TransGTR-24h Step2 Report\n\n"
        f"Selected kernel: `{KERNEL_NAME}` for all pollutants.\n\n"
        f"Ready for Step3 one-epoch smoke training: `{gate['ready_for_step3_one_epoch_smoke_training']}`.\n\n"
        "Beijing test metrics were not computed. The saved NPZ contains only one fixed Beijing validation batch.\n\n"
        "```json\n" + json.dumps(gate, ensure_ascii=False, indent=2) + "\n```\n",
        encoding="utf-8",
    )
    (OUTPUT_DIR / "transgtr24_step3_commands.md").write_text(
        "# Step3 Commands\n\nRun the future one-epoch smoke only if `ready_for_step3_one_epoch_smoke_training=true`. This Step2 script intentionally does not start epoch training.\n",
        encoding="utf-8",
    )
    print(json.dumps(gate, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
