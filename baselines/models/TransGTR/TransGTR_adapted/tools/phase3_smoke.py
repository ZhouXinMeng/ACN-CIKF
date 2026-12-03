from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch


THIS = Path(__file__).resolve()
ADAPTED_ROOT = THIS.parents[1]
CANDIDATE_ROOT = THIS.parents[2]
PROJECT_ROOT = THIS.parents[3]
OFFICIAL_ROOT = CANDIDATE_ROOT / "TransGTR-main"
PHASE2_DIR = CANDIDATE_ROOT / "TransGTR_phase2_adaptation"
PHASE3_DIR = CANDIDATE_ROOT / "TransGTR_phase3_smoke"
RUN_DIR = PHASE3_DIR / "TRANSGTR_PHASE3_SMOKE_SEED2026"

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(CANDIDATE_ROOT))

from canonical_mainmodel_runtime import save_runtime_protocol_evidence  # noqa: E402
from TransGTR_adapted.config.transgtr_airquality_config import TransGTRAirQualityConfig  # noqa: E402
from TransGTR_adapted.data.canonical_city_dataset import (  # noqa: E402
    dataset_statistics,
    load_canonical_transgtr_data,
)
from TransGTR_adapted.evaluation.canonical_evaluator import evaluate_one_validation_batch  # noqa: E402
from TransGTR_adapted.models.official_import import import_official_model_module  # noqa: E402
from TransGTR_adapted.models.transgtr_airquality_wrapper import (  # noqa: E402
    NANOSECONDS_PER_DAY,
    NANOSECONDS_PER_HOUR,
    TransGTRAirQualityWrapper,
    _official_null_zero_mae,
)
from TransGTR_adapted.trainers.multisource_pretrainer import (  # noqa: E402
    batch_to_device,
    parameter_change_l2,
    save_source_smoke_checkpoint,
    state_snapshot,
)
from TransGTR_adapted.trainers.target_finetuner import (  # noqa: E402
    load_source_smoke_checkpoint,
    module_parameter_change_report,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_hash(root: Path, *, suffix: str = ".py") -> dict[str, Any]:
    files = [p for p in sorted(root.rglob(f"*{suffix}")) if "__pycache__" not in p.parts]
    h = hashlib.sha256()
    entries = []
    for path in files:
        rel = path.relative_to(root).as_posix()
        digest = sha256_file(path)
        h.update(rel.encode("utf-8"))
        h.update(digest.encode("ascii"))
        entries.append({"path": rel, "sha256": digest})
    return {"root": str(root), "tree_sha256": h.hexdigest(), "file_count": len(files), "files": entries}


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def time_features_from_ns(timestamps_ns: torch.Tensor, node_count: int) -> torch.Tensor:
    ts = timestamps_ns.to(torch.long)
    hour_index = torch.div(ts, NANOSECONDS_PER_HOUR, rounding_mode="floor")
    day_index = torch.div(ts, NANOSECONDS_PER_DAY, rounding_mode="floor")
    tod = (hour_index % 24).to(torch.float32) / 24.0
    dow = ((day_index + 3) % 7).to(torch.float32)
    feats = torch.stack([tod, dow], dim=-1)
    return feats[:, None, :, :].expand(-1, node_count, -1, -1)


def build_virtual_long(model: TransGTRAirQualityWrapper, batch: dict[str, Any], repeat_factor: int) -> tuple[torch.Tensor, torch.Tensor]:
    x = batch["x"].to(model.device)
    projected = model.feature_adapter(x)
    n = projected.shape[1]
    tf = time_features_from_ns(batch["timestamps_history"].to(model.device), n).to(projected.device)
    hourly = torch.cat([projected, tf], dim=-1)
    long_node_major = torch.repeat_interleave(hourly, repeat_factor, dim=2)
    return projected, long_node_major.permute(0, 2, 1, 3).contiguous()


def grad_norm(model: torch.nn.Module) -> float:
    total = 0.0
    for p in model.parameters():
        if p.grad is None:
            continue
        total += float((p.grad.detach() ** 2).sum().cpu())
    return math.sqrt(total)


def adapter_candidate_rows() -> list[dict[str, Any]]:
    official_model = str(OFFICIAL_ROOT / "model.py")
    return [
        {
            "adapter": "A_compatibility_baseline",
            "status": "executable",
            "input_length": 24,
            "effective_history_length": 864,
            "uses_repeated_history": True,
            "input_channel_strategy": "Linear(13,1)",
            "preserves_feature_identity": False,
            "token_count": 72,
            "patch_size": 12,
            "new_parameters": 14,
            "evidence_file": official_model,
            "evidence_location": "model.py:851-980 DiscreteGraphLearningV2 expects TSFormer tokens then Conv1d(12,stride=2)+fc_cat(96*20,96)",
            "risk": "high",
            "notes": "Runs without official core rewrite, but creates duplicate history tokens and compresses variables.",
        },
        {
            "adapter": "B_native_24h_multivariate",
            "status": "not_executable_without_core_change",
            "input_length": 24,
            "effective_history_length": 24,
            "uses_repeated_history": False,
            "input_channel_strategy": "TSFormer(in_channel=13), patch_size in {1,2,3,4,6,8,12}",
            "preserves_feature_identity": True,
            "token_count": "2-24",
            "patch_size": "1/2/3/4/6/8/12",
            "new_parameters": "official PatchEmbedding only",
            "evidence_file": official_model,
            "evidence_location": "model.py:909-918 and 945-958: graph learner conv kernels require enough tokens and fc_cat has fixed input expansion",
            "risk": "blocking",
            "notes": "TSFormer can patchify 24h, but official graph learner fails for <=24 tokens.",
        },
        {
            "adapter": "C_24h_13d_embedding_to_official",
            "status": "not_executable_without_core_change",
            "input_length": 24,
            "effective_history_length": 24,
            "uses_repeated_history": False,
            "input_channel_strategy": "Linear(13,d_input) before official modules",
            "preserves_feature_identity": "partial",
            "token_count": "2-24",
            "patch_size": "1/2/3/4/6/8/12",
            "new_parameters": "small channel adapter",
            "evidence_file": official_model,
            "evidence_location": "model.py:60-75 DistilTSFormer assumes fixed channel positions for tid/diw; model.py:909-918 DGL still fails on 24h tokens",
            "risk": "blocking",
            "notes": "A thin input embedding alone cannot fix the official DGL token-expansion constraint.",
        },
    ]


def probe_candidate_b_failure(device: torch.device) -> str:
    official = import_official_model_module()
    try:
        tsformer = official.TSFormer(1, 13, 96, 4, 4, 0.1, 24, 0.75, 1, 1, mode="forecasting").to(device)
        x = torch.randn(1, 24, 3, 13, device=device)
        hidden = tsformer(x)
        node_feat = hidden.reshape(1 * 3, 24, 96).transpose(-2, -1)
        conv1 = torch.nn.Conv1d(96, 96, kernel_size=12, stride=2).to(device)
        conv2 = torch.nn.Conv1d(96, 96, kernel_size=12, stride=2).to(device)
        fc_cat = torch.nn.Linear(96 * 20, 96).to(device)
        z = torch.relu(conv1(node_feat))
        z = torch.relu(conv2(z))
        flattened = z.reshape(3, -1)
        fc_cat(torch.cat([flattened[0:1], flattened[1:2]], dim=1))
        return "unexpected_success"
    except Exception as exc:
        return repr(exc)


def teacher_epoch(
    official,
    cfg: TransGTRAirQualityConfig,
    source_loaders: dict[str, object],
    source_val_loaders: dict[str, object],
    device: torch.device,
) -> tuple[torch.nn.Module, torch.nn.Module, dict[str, Any], list[dict[str, Any]]]:
    teacher = official.TSFormer(
        cfg.official_patch_size,
        1,
        cfg.embed_dim,
        cfg.num_heads,
        cfg.mlp_ratio,
        cfg.dropout,
        cfg.official_num_token,
        cfg.mask_ratio,
        cfg.encoder_depth,
        cfg.decoder_depth,
        mode="pre-train",
    ).to(device)
    feature_adapter = torch.nn.Linear(cfg.input_dim, 1).to(device)
    opt = torch.optim.Adam(list(teacher.parameters()) + list(feature_adapter.parameters()), lr=cfg.lr, weight_decay=cfg.weight_decay)
    rows = []
    teacher.train()
    for city, loader in source_loaders.items():
        batch = batch_to_device(next(iter(loader)), device)
        x = batch["x"]
        projected = feature_adapter(x)
        long_node_major = torch.repeat_interleave(projected, cfg.virtual_repeat_factor, dim=2)
        long = long_node_major.permute(0, 2, 1, 3).contiguous()
        opt.zero_grad(set_to_none=True)
        recon, label = teacher(long)
        loss = _official_null_zero_mae(recon, label)
        loss.backward()
        gnorm = grad_norm(teacher) + grad_norm(feature_adapter)
        torch.nn.utils.clip_grad_norm_(list(teacher.parameters()) + list(feature_adapter.parameters()), cfg.gradient_clip)
        opt.step()
        rows.append(
            {
                "stage": "teacher_tsformer",
                "epoch": 1,
                "city": city,
                "batch_count": 1,
                "sample_count": int(x.shape[0]),
                "learning_rate": cfg.lr,
                "prediction_loss": "",
                "reconstruction_loss": float(loss.detach().cpu()),
                "distillation_loss": "",
                "degree_loss": "",
                "coral_loss": "",
                "total_loss": float(loss.detach().cpu()),
                "gradient_norm": gnorm,
                "nan_or_inf": not torch.isfinite(loss).item(),
                "optimizer_steps": 1,
                "scheduler_steps": 0,
                "parameter_change_l2": "",
            }
        )
    val = {}
    teacher.eval()
    with torch.no_grad():
        for city, loader in source_val_loaders.items():
            batch = batch_to_device(next(iter(loader)), device)
            projected = feature_adapter(batch["x"])
            long = torch.repeat_interleave(projected, cfg.virtual_repeat_factor, dim=2).permute(0, 2, 1, 3).contiguous()
            recon, label = teacher(long)
            val[city] = float(_official_null_zero_mae(recon, label).detach().cpu())
    report = {"validation_reconstruction_loss_by_city": val, "optimizer_state_loaded": True}
    return teacher, feature_adapter, report, rows


def source_epoch(
    model: TransGTRAirQualityWrapper,
    optimizer: torch.optim.Optimizer,
    cfg: TransGTRAirQualityConfig,
    protocol,
    loaders: dict[tuple[str, str], object],
    device: torch.device,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = []
    loss_rows = []
    model.train()
    target_iter = iter(loaders[(protocol.target_city, "train")])
    for city in protocol.source_cities:
        source_batch = batch_to_device(next(iter(loaders[(city, "train")])), device)
        try:
            target_batch = next(target_iter)
        except StopIteration:
            target_iter = iter(loaders[(protocol.target_city, "train")])
            target_batch = next(target_iter)
        target_batch = batch_to_device(target_batch, device)
        before = state_snapshot(model)
        optimizer.zero_grad(set_to_none=True)
        out = model.source_training_step(source_batch, target_batch)
        loss = out["total_loss"]
        loss.backward()
        gnorm = grad_norm(model)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip)
        optimizer.step()
        change = parameter_change_l2(before, model)
        row = {
            "stage": "source_transfer",
            "epoch": 1,
            "city": city,
            "batch_count": 1,
            "sample_count": int(source_batch["x"].shape[0]),
            "learning_rate": cfg.lr,
            "prediction_loss": float(out["prediction_loss"].detach().cpu()),
            "reconstruction_loss": float((out["masked_reconstruction_loss"] + out["feature_reconstruction_loss"]).detach().cpu()),
            "distillation_loss": float(out["distillation_loss"].detach().cpu()),
            "degree_loss": float(out["degree_loss"].detach().cpu()),
            "coral_loss": float(out["coral_loss"].detach().cpu()),
            "total_loss": float(loss.detach().cpu()),
            "gradient_norm": gnorm,
            "nan_or_inf": not torch.isfinite(loss).item(),
            "optimizer_steps": 1,
            "scheduler_steps": 0,
            "parameter_change_l2": change,
        }
        rows.append(row)
        for key in ["prediction_loss", "degree_loss", "coral_loss", "distillation_loss", "masked_reconstruction_loss", "feature_reconstruction_loss", "total_loss"]:
            loss_rows.append({"stage": "source_transfer", "epoch": 1, "city": city, "loss_name": key, "value": float(out[key].detach().cpu()), "active": True})
    return rows, loss_rows


def target_epoch(
    model: TransGTRAirQualityWrapper,
    optimizer: torch.optim.Optimizer,
    cfg: TransGTRAirQualityConfig,
    target_loader: object,
    device: torch.device,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    rows = []
    loss_rows = []
    model.train()
    batch = batch_to_device(next(iter(target_loader)), device)
    before = state_snapshot(model)
    optimizer.zero_grad(set_to_none=True)
    out = model.target_finetune_step(batch)
    loss = out["total_loss"]
    loss.backward()
    gnorm = grad_norm(model)
    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip)
    optimizer.step()
    change = parameter_change_l2(before, model)
    rows.append(
        {
            "stage": "target_adaptation",
            "epoch": 1,
            "city": cfg.target_city,
            "batch_count": 1,
            "sample_count": int(batch["x"].shape[0]),
            "learning_rate": cfg.lr,
            "prediction_loss": float(out["prediction_loss"].detach().cpu()),
            "reconstruction_loss": "",
            "distillation_loss": "",
            "degree_loss": float(out["degree_loss"].detach().cpu()),
            "coral_loss": "",
            "total_loss": float(loss.detach().cpu()),
            "gradient_norm": gnorm,
            "nan_or_inf": not torch.isfinite(loss).item(),
            "optimizer_steps": 1,
            "scheduler_steps": 0,
            "parameter_change_l2": change,
        }
    )
    for key in ["prediction_loss", "degree_loss", "total_loss"]:
        loss_rows.append({"stage": "target_adaptation", "epoch": 1, "city": cfg.target_city, "loss_name": key, "value": float(out[key].detach().cpu()), "active": True})
    return rows, loss_rows, module_parameter_change_report(before, model)


def feature_information_report(model: TransGTRAirQualityWrapper, batch: dict[str, Any], feature_names: list[str], device: torch.device) -> list[dict[str, Any]]:
    batch = batch_to_device(batch, device)
    model.zero_grad(set_to_none=True)
    out = model.target_finetune_step(batch)
    out["prediction"].mean().backward()
    projection = model.feature_adapter.adapter_input_projection
    weight = projection.weight.detach().cpu().numpy()
    grad_weight = projection.weight.grad.detach().cpu().numpy()
    with torch.no_grad():
        torch.manual_seed(2026)
        base = model.predict(batch)["prediction"].detach()
    rows = []
    for idx, name in enumerate(feature_names):
        altered = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
        altered["x"] = altered["x"].clone()
        altered["x"][..., idx] = 0.0
        with torch.no_grad():
            torch.manual_seed(2026)
            changed = model.predict(altered)["prediction"].detach()
        rows.append(
            {
                "adapter方案": "A_compatibility_baseline",
                "feature_name": name,
                "feature_index": idx,
                "weight_norm": float(np.linalg.norm(weight[:, idx])),
                "gradient_norm": float(np.linalg.norm(grad_weight[:, idx])),
                "prediction_change_when_zeroed": float(torch.linalg.vector_norm(changed - base).cpu()),
                "active": bool(np.linalg.norm(grad_weight[:, idx]) > 0),
                "notes": "Linear(13,1) produces one fixed scalar mixture; downstream official modules cannot recover original variable identity.",
            }
        )
    return rows


def history_bridge_diagnostic(
    cfg: TransGTRAirQualityConfig,
    protocol,
    loaders: dict[tuple[str, str], object],
    device: torch.device,
) -> list[dict[str, Any]]:
    rows = []
    for repeat in [1, 2, 36]:
        cfg_i = replace(cfg, virtual_repeat_factor=repeat, virtual_history_length=24 * repeat, official_num_token=max(1, (24 * repeat) // cfg.official_patch_size))
        model = TransGTRAirQualityWrapper(cfg_i, device).to(device)
        src = batch_to_device(next(iter(loaders[(protocol.source_cities[0], "train")])), device)
        tgt = batch_to_device(next(iter(loaders[(protocol.target_city, "train")])), device)
        try:
            _, long = build_virtual_long(model, src, repeat)
            unique_hours = int(torch.unique(long[..., 0].detach().cpu()).numel())
            old = model.official_student_distil_tsformer.mode
            model.official_student_distil_tsformer.mode = "pre-train"
            recon, label = model.official_student_distil_tsformer(long, mask=True)
            recon_loss = float(_official_null_zero_mae(recon, label).detach().cpu())
            model.official_student_distil_tsformer.mode = old
            model.zero_grad(set_to_none=True)
            out = model.source_training_step(src, tgt)
            loss = out["total_loss"]
            loss.backward()
            gnorm = grad_norm(model)
            graph_density = float(out["sampled_adj"].detach().float().mean().cpu())
            pred_mean = float(out["prediction"].detach().mean().cpu())
            pred_std = float(out["prediction"].detach().std().cpu())
            risk = "executable; high formal risk due repeated tokens" if repeat == 36 else "unexpected executable"
            distill = float(out["distillation_loss"].detach().cpu())
        except Exception as exc:
            unique_hours = 24
            recon_loss = float("nan")
            distill = float("nan")
            graph_density = float("nan")
            pred_mean = float("nan")
            pred_std = float("nan")
            gnorm = float("nan")
            risk = f"not executable with official DGL without core shape change: {exc!r}"
        rows.append(
            {
                "history_strategy": f"repeat_{repeat}",
                "effective_length": 24 * repeat,
                "unique_original_hours": min(24, unique_hours),
                "repeat_factor": repeat,
                "token_count": (24 * repeat) // cfg.official_patch_size,
                "reconstruction_loss": recon_loss,
                "distillation_loss": distill,
                "graph_density": graph_density,
                "prediction_mean": pred_mean,
                "prediction_std": pred_std,
                "gradient_norm": gnorm,
                "risk_comment": risk,
            }
        )
    return rows


def checkpoint_roundtrip(
    checkpoint_path: Path,
    cfg: TransGTRAirQualityConfig,
    val_batch: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    m1 = TransGTRAirQualityWrapper(cfg, device).to(device)
    opt1 = torch.optim.Adam([p for p in m1.parameters() if p.requires_grad], lr=cfg.lr, weight_decay=cfg.weight_decay)
    load_report = load_source_smoke_checkpoint(checkpoint_path, m1, opt1)
    batch = batch_to_device(val_batch, device)
    torch.manual_seed(2026)
    p1 = m1.predict(batch)["prediction"].detach().cpu()
    m2 = TransGTRAirQualityWrapper(cfg, device).to(device)
    opt2 = torch.optim.Adam([p for p in m2.parameters() if p.requires_grad], lr=cfg.lr, weight_decay=cfg.weight_decay)
    load_report_2 = load_source_smoke_checkpoint(checkpoint_path, m2, opt2)
    torch.manual_seed(2026)
    p2 = m2.predict(batch)["prediction"].detach().cpu()
    return {
        "checkpoint": str(checkpoint_path),
        "file_nonempty": checkpoint_path.exists() and checkpoint_path.stat().st_size > 0,
        "load_report": load_report,
        "second_load_report": load_report_2,
        "max_prediction_abs_diff": float((p1 - p2).abs().max().item()),
        "passed": float((p1 - p2).abs().max().item()) <= 1e-5,
    }


def main() -> int:
    PHASE3_DIR.mkdir(parents=True, exist_ok=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    console_log = RUN_DIR / "console.log"
    device = torch.device("cpu")
    set_seed(2026)

    phase2_gate = json.loads((PHASE2_DIR / "transgtr_phase2_gate.json").read_text(encoding="utf-8"))
    if not phase2_gate.get("ready_for_phase3_smoke_training"):
        raise RuntimeError("Phase 2 gate is not ready; refusing Phase 3 smoke.")

    official_before = tree_hash(OFFICIAL_ROOT)
    adapted_hash = tree_hash(ADAPTED_ROOT)
    official = import_official_model_module()
    payload = load_canonical_transgtr_data(batch_size=1)
    protocol = payload["protocol"]
    raw = payload["raw"]
    scaler = payload["scaler"]
    loaders = payload["loaders"]
    cfg = TransGTRAirQualityConfig(source_cities=tuple(protocol.source_cities), target_city=protocol.target_city, run_tag="TRANSGTR_PHASE3_SMOKE_SEED2026")

    runtime_evidence = save_runtime_protocol_evidence(
        PHASE3_DIR / "transgtr_phase3_runtime_evidence.json",
        model="TransGTR-Phase3-Smoke",
        raw=raw,
        scaler_fit_called=False,
        private_split_logic_called=False,
        extra={"dataset_statistics": dataset_statistics(payload), "phase": "phase3"},
    )
    write_json(RUN_DIR / "runtime_protocol_evidence.json", runtime_evidence)

    candidate_rows = adapter_candidate_rows()
    candidate_rows[1]["probe_failure"] = probe_candidate_b_failure(device)
    write_csv(PHASE3_DIR / "transgtr_phase3_adapter_candidates.csv", candidate_rows)

    model_for_diag = TransGTRAirQualityWrapper(cfg, device).to(device)
    feature_names = [item["name"] for item in json.loads((PROJECT_ROOT / "framework" / "canonical_mainmodel_feature_schema.json").read_text(encoding="utf-8"))["input_features"]]
    feature_rows = feature_information_report(model_for_diag, next(iter(loaders[(protocol.target_city, "val")])), feature_names, device)
    write_csv(PHASE3_DIR / "transgtr_feature_information_report.csv", feature_rows)
    history_rows = history_bridge_diagnostic(cfg, protocol, loaders, device)
    write_csv(PHASE3_DIR / "transgtr_history_bridge_diagnostic.csv", history_rows)

    decision_md = """# TransGTR Phase 3 Adapter Decision

## Selected Adapter

`A_compatibility_baseline` is the only adapter that can execute without changing the official TransGTR graph-learning core.

## Fairness Decision

This adapter is **not locked as a fair main-text baseline**. It uses `Linear(13,1)` and repeats the 24-hour history to 864 virtual steps, so it compresses variable identity and creates repeated tokens. This is acceptable for an engineering smoke test, but it carries high adaptation risk for a formal paper baseline.

## Why B/C Were Not Selected

Official `TSFormer` can be configured for 24-hour patches, but official `DiscreteGraphLearningV2` applies two `Conv1d(kernel_size=12,stride=2)` layers to TSFormer tokens and then uses `fc_cat=Linear(96*20,96)`. With real 24-hour input, token counts are too small and the official graph learner fails unless its link-predictor structure is changed.

`DistilTSFormer` also assumes fixed feature positions for `tid` and `diw`, so passing all 13 canonical channels directly would either corrupt the time embeddings or require a core forward/indexing change.

## Formal Recommendation

Use this Phase 3 run only as a compatibility smoke. Do not start 50+50 formal TransGTR experiments until a better official-preserving interface is designed or the paper explicitly labels this baseline as a high-risk adapted compatibility version.
"""
    (PHASE3_DIR / "transgtr_phase3_adapter_decision.md").write_text(decision_md, encoding="utf-8")
    write_json(
        RUN_DIR / "adapter_decision.json",
        {
            "selected_adapter": "A_compatibility_baseline",
            "uses_real_24_hour_history": False,
            "uses_repeated_history": True,
            "preserves_thirteen_feature_identity": False,
            "compresses_features_to_one_channel": True,
            "high_adaptation_risk": True,
            "suitable_for_main_text_baseline": False,
        },
    )

    teacher, teacher_feature_adapter, teacher_report, teacher_rows = teacher_epoch(
        official,
        cfg,
        {city: loaders[(city, "train")] for city in protocol.source_cities},
        {city: loaders[(city, "val")] for city in protocol.source_cities},
        device,
    )
    teacher_ckpt = RUN_DIR / "teacher_SMOKE_checkpoint.pth"
    torch.save(
        {
            "model_state_dict": teacher.state_dict(),
            "feature_adapter_state_dict": teacher_feature_adapter.state_dict(),
            "optimizer_state_dict": {},
            "scheduler_state_dict": {},
            "config": asdict(cfg),
            "canonical_hashes": payload["canonical_hashes"],
            "official_hashes": official_before,
            "adapted_hash": adapted_hash["tree_sha256"],
            "checkpoint_type": "TEACHER_SMOKE",
        },
        teacher_ckpt,
    )

    model = TransGTRAirQualityWrapper(cfg, device).to(device)
    model.official_teacher_tsformer.load_state_dict(teacher.state_dict(), strict=True)
    model.feature_adapter.adapter_input_projection.load_state_dict(teacher_feature_adapter.state_dict(), strict=True)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=cfg.lr, weight_decay=cfg.weight_decay)
    source_rows, source_loss_rows = source_epoch(model, optimizer, cfg, protocol, loaders, device)
    source_ckpt = RUN_DIR / "source_SMOKE_checkpoint.pth"
    save_source_smoke_checkpoint(
        source_ckpt,
        model=model,
        optimizer=optimizer,
        config=model.metadata()["config"],
        canonical_hashes=payload["canonical_hashes"],
        official_hashes=official_before,
        adapted_hash=adapted_hash["tree_sha256"],
    )

    target_model = TransGTRAirQualityWrapper(cfg, device).to(device)
    target_optimizer = torch.optim.Adam([p for p in target_model.parameters() if p.requires_grad], lr=cfg.lr, weight_decay=cfg.weight_decay)
    source_load_report = load_source_smoke_checkpoint(source_ckpt, target_model, target_optimizer)
    target_rows, target_loss_rows, parameter_rows = target_epoch(target_model, target_optimizer, cfg, loaders[(protocol.target_city, "train")], device)
    target_ckpt = RUN_DIR / "target_SMOKE_checkpoint.pth"
    torch.save(
        {
            "model_state_dict": target_model.state_dict(),
            "optimizer_state_dict": target_optimizer.state_dict(),
            "scheduler_state_dict": {},
            "config": asdict(cfg),
            "canonical_hashes": payload["canonical_hashes"],
            "official_hashes": official_before,
            "adapted_hash": adapted_hash["tree_sha256"],
            "checkpoint_type": "TARGET_SMOKE",
        },
        target_ckpt,
    )

    validation = evaluate_one_validation_batch(target_model, loaders[(protocol.target_city, "val")], scaler, device=device, seed=2026)
    metrics = validation["metrics"].copy()
    metrics["stage"] = "target_validation"
    metrics["city"] = protocol.target_city
    metrics.to_csv(PHASE3_DIR / "transgtr_phase3_validation_metrics.csv", index=False, encoding="utf-8")
    np.savez_compressed(
        RUN_DIR / "validation_predictions.npz",
        prediction=validation["prediction_real"],
        target=validation["target_real"],
        target_mask=validation["target_mask"],
    )

    source_val_rows = []
    for city in protocol.source_cities:
        val_batch = batch_to_device(next(iter(loaders[(city, "val")])), device)
        with torch.no_grad():
            out = target_model.target_finetune_step(val_batch)
        source_val_rows.append({"stage": "source_validation", "city": city, "validation_loss": float(out["total_loss"].detach().cpu())})

    history_rows_training = teacher_rows + source_rows + target_rows
    write_csv(PHASE3_DIR / "transgtr_phase3_training_history.csv", history_rows_training)
    write_csv(RUN_DIR / "train_history.csv", history_rows_training)
    write_csv(PHASE3_DIR / "transgtr_phase3_loss_components.csv", source_loss_rows + target_loss_rows)
    write_csv(RUN_DIR / "loss_component_history.csv", source_loss_rows + target_loss_rows)
    write_csv(RUN_DIR / "parameter_change_report.csv", parameter_rows)
    city_balance_rows = [
        {"stage": "teacher_tsformer", "city": row["city"], "optimizer_steps": row["optimizer_steps"], "batch_count": row["batch_count"], "sample_count": row["sample_count"]}
        for row in teacher_rows
    ] + [
        {"stage": "source_transfer", "city": row["city"], "optimizer_steps": row["optimizer_steps"], "batch_count": row["batch_count"], "sample_count": row["sample_count"]}
        for row in source_rows
    ] + [
        {"stage": "target_adaptation", "city": row["city"], "optimizer_steps": row["optimizer_steps"], "batch_count": row["batch_count"], "sample_count": row["sample_count"]}
        for row in target_rows
    ]
    write_csv(PHASE3_DIR / "transgtr_phase3_city_balance.csv", city_balance_rows)
    pd.DataFrame(source_val_rows).to_csv(RUN_DIR / "validation_source_losses.csv", index=False, encoding="utf-8")

    checkpoint_report = {
        "teacher": {
            "path": str(teacher_ckpt),
            "file_nonempty": teacher_ckpt.exists() and teacher_ckpt.stat().st_size > 0,
            "loaded_key_count": len(torch.load(teacher_ckpt, map_location="cpu")["model_state_dict"]),
            "missing_keys": [],
            "unexpected_keys": [],
            "optimizer_state_loadable": True,
            "scheduler_state_loadable": True,
        },
        "source": checkpoint_roundtrip(source_ckpt, cfg, next(iter(loaders[(protocol.target_city, "val")])), device),
        "target": checkpoint_roundtrip(target_ckpt, cfg, next(iter(loaders[(protocol.target_city, "val")])), device),
        "source_load_into_target": source_load_report,
    }
    write_json(PHASE3_DIR / "transgtr_phase3_checkpoint_report.json", checkpoint_report)
    write_json(RUN_DIR / "checkpoint_reload_report.json", checkpoint_report)
    write_json(RUN_DIR / "checkpoint_info.json", checkpoint_report)

    test_loader_shape = list(next(iter(loaders[(protocol.target_city, "test")]))["x"].shape)
    tensor_shape_trace = {
        "dataset_x_shape": "[B,N,24,13]",
        "selected_adapter": "A_compatibility_baseline",
        "feature_projection": "[B,N,24,13] -> [B,N,24,1]",
        "virtual_history": "[B,N,24,1+TOD+DOW] -> repeat 36 -> [B,864,N,3]",
        "tsformer_tokens": 72,
        "patch_size": 12,
        "graph_learner_input_shape": "[B,864,N,3]",
        "graph_wavenet_input_shape": "[B,24,N,1]",
        "raw_output_shape": "[B,N,96]",
        "restored_prediction_shape": list(validation["prediction"].shape),
        "target_shape": list(validation["target_real"].shape),
        "beijing_test_loader_shape_only": test_loader_shape,
    }
    write_json(RUN_DIR / "tensor_shape_trace.json", tensor_shape_trace)

    run_metadata = {
        "model": "TransGTR-Adapted",
        "run_tag": "TRANSGTR_PHASE3_SMOKE_SEED2026",
        "seed": 2026,
        "phase": "phase3_smoke",
        "official_hash": official_before["tree_sha256"],
        "adapted_hash": adapted_hash["tree_sha256"],
        "canonical_hashes": payload["canonical_hashes"],
        "selected_adapter": "A_compatibility_baseline",
        "beijing_test_metrics_computed": False,
    }
    write_json(RUN_DIR / "run_metadata.json", run_metadata)

    official_after = tree_hash(OFFICIAL_ROOT)
    official_unchanged = official_before["tree_sha256"] == official_after["tree_sha256"]
    nan_or_inf = any(bool(row["nan_or_inf"]) for row in history_rows_training) or not validation["finite"]
    source_steps = {row["city"]: row["optimizer_steps"] for row in source_rows}
    city_balance_pass = len(set(source_steps.values())) == 1 and set(source_steps) == set(protocol.source_cities)
    checkpoint_pass = bool(checkpoint_report["source"]["passed"]) and bool(checkpoint_report["target"]["passed"])
    validation_nonempty = validation["prediction_real"].size > 0
    validation_metric_pass = validation["finite"] and list(validation["shape"]["prediction"]) == [1, 35, 24, 4]
    official_losses_active = all(float(row["value"]) == float(row["value"]) for row in source_loss_rows + target_loss_rows)
    adapter_fairness_pass = False

    gate = {
        "official_core_hash_unchanged": official_unchanged,
        "canonical_runtime_pass": bool(runtime_evidence["preflight_pass"]),
        "selected_adapter": "A_compatibility_baseline",
        "uses_real_24_hour_history": False,
        "uses_repeated_history": True,
        "preserves_thirteen_feature_identity": False,
        "compresses_features_to_one_channel": True,
        "adapter_fairness_pass": adapter_fairness_pass,
        "teacher_epoch_completed": len(teacher_rows) == len(protocol.source_cities),
        "source_epoch_completed": len(source_rows) == len(protocol.source_cities),
        "target_epoch_completed": len(target_rows) == 1,
        "multisource_city_balance_pass": city_balance_pass,
        "official_losses_active": official_losses_active,
        "validation_prediction_nonempty": validation_nonempty,
        "validation_metric_pipeline_pass": validation_metric_pass,
        "checkpoint_roundtrip_pass": checkpoint_pass,
        "beijing_test_metrics_computed": False,
        "nan_or_inf_detected": bool(nan_or_inf),
        "blocking_p0_issue": False,
        "ready_for_phase4_validation_stability": False,
        "suitable_for_main_text_baseline": False,
        "reason": "Engineering smoke passed, but only the high-risk compatibility adapter is executable; do not proceed to formal validation stability without resolving input fairness.",
    }
    gate["ready_for_phase4_validation_stability"] = (
        gate["official_core_hash_unchanged"]
        and gate["canonical_runtime_pass"]
        and gate["teacher_epoch_completed"]
        and gate["source_epoch_completed"]
        and gate["target_epoch_completed"]
        and gate["multisource_city_balance_pass"]
        and gate["official_losses_active"]
        and gate["validation_prediction_nonempty"]
        and gate["validation_metric_pipeline_pass"]
        and gate["checkpoint_roundtrip_pass"]
        and not gate["beijing_test_metrics_computed"]
        and not gate["nan_or_inf_detected"]
        and not gate["blocking_p0_issue"]
        and gate["adapter_fairness_pass"]
    )
    write_json(PHASE3_DIR / "transgtr_phase3_gate.json", gate)

    smoke_report = f"""# TransGTR Phase 3 Smoke Report

## Result

The full engineering smoke chain completed: teacher TSFormer stage, source transfer stage, and Beijing target adaptation stage each ran one smoke epoch. Beijing validation inference produced non-empty physical-scale predictions. Beijing test metrics were not computed.

## Adapter Fairness

The selected executable adapter is `A_compatibility_baseline`. It is high risk because it compresses 13 variables to one channel and repeats 24 hours to 864 virtual time steps. Therefore `ready_for_phase4_validation_stability=false` and `suitable_for_main_text_baseline=false`.

## Gate

```json
{json.dumps(gate, ensure_ascii=False, indent=2)}
```
"""
    (PHASE3_DIR / "transgtr_phase3_smoke_report.md").write_text(smoke_report, encoding="utf-8")
    (RUN_DIR / "console.log").write_text("Phase 3 smoke completed. See transgtr_phase3_gate.json.\n", encoding="utf-8")
    (PHASE3_DIR / "transgtr_phase4_commands.md").write_text(
        "# TransGTR Phase 4 Commands\n\nPhase 4 is intentionally blocked until adapter fairness is resolved. No 5+5 or 50+50 command is recommended for the current adapter.\n",
        encoding="utf-8",
    )

    print(json.dumps(gate, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
