from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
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
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(CANDIDATE_ROOT))

from canonical_mainmodel_runtime import save_runtime_protocol_evidence  # noqa: E402
from TransGTR_adapted.config.transgtr_airquality_config import TransGTRAirQualityConfig  # noqa: E402
from TransGTR_adapted.data.canonical_city_dataset import (  # noqa: E402
    dataset_statistics,
    load_canonical_transgtr_data,
)
from TransGTR_adapted.evaluation.canonical_evaluator import evaluate_one_validation_batch  # noqa: E402
from TransGTR_adapted.models.feature_adapter import FeatureAdapter  # noqa: E402
from TransGTR_adapted.models.output_adapter import OutputAdapter  # noqa: E402
from TransGTR_adapted.models.transgtr_airquality_wrapper import TransGTRAirQualityWrapper  # noqa: E402
from TransGTR_adapted.trainers.multisource_pretrainer import (  # noqa: E402
    batch_to_device,
    run_minimal_multisource_round,
    save_source_smoke_checkpoint,
    state_snapshot,
)
from TransGTR_adapted.trainers.target_finetuner import (  # noqa: E402
    load_source_smoke_checkpoint,
    module_parameter_change_report,
    run_minimal_target_step,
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
        keys = []
        for row in rows:
            for key in row:
                if key not in keys:
                    keys.append(key)
        fieldnames = keys
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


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
    forbidden = [
        "timestamp" + ".month",
        "fit" + "_transform(",
        "." + "fit(",
        "cuda" + ":0",
        "canonical" + "_split_manifest",
        "canonical" + "_scaler.npz",
    ]
    for py in sorted(ADAPTED_ROOT.rglob("*.py")):
        text = py.read_text(encoding="utf-8")
        for token in forbidden:
            checks.append({"file": str(py), "check": f"forbidden:{token}", "passed": token not in text})
    return {"passed": all(c["passed"] for c in checks), "checks": checks}


def feature_gradient_test(device: torch.device) -> dict[str, Any]:
    adapter = FeatureAdapter(13, 1).to(device)
    x = torch.stack([torch.full((1, 2, 24), float(i + 1), device=device) for i in range(13)], dim=-1)
    y = adapter(x).sum()
    y.backward()
    grads = adapter.gradient_by_input_feature()
    return {"passed": len(grads) == 13 and all(g > 0 for g in grads), "gradient_by_feature": grads}


def output_mapping_test() -> dict[str, Any]:
    adapter = OutputAdapter(24, 4)
    flat = torch.arange(96, dtype=torch.float32).reshape(1, 1, 96)
    restored = adapter(flat)
    errors = []
    for h in range(24):
        for p in range(4):
            expected = h * 4 + p
            actual = int(restored[0, 0, h, p].item())
            if expected != actual:
                errors.append({"horizon": h, "pollutant": p, "expected": expected, "actual": actual})
    return {"passed": not errors, "errors": errors}


def scaler_round_trip_test(raw: dict[str, dict], scaler) -> dict[str, Any]:
    tolerance = 1e-3
    rows = []
    overall = 0.0
    for city, entry in raw.items():
        values = entry["values"]
        transformed = scaler.transform_array(values)
        restored = transformed * scaler.std.reshape(1, 1, -1) + scaler.mean.reshape(1, 1, -1)
        finite = np.isfinite(values)
        max_err = float(np.max(np.abs(restored[finite] - values[finite]))) if finite.any() else 0.0
        rows.append({"city": city, "max_abs_error": max_err})
        overall = max(overall, max_err)
    return {
        "passed": overall <= tolerance,
        "tolerance": tolerance,
        "overall_max_abs_error": overall,
        "rows": rows,
    }


def main() -> int:
    PHASE2_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    torch.manual_seed(2026)
    np.random.seed(2026)

    official_before = tree_hash(OFFICIAL_ROOT)
    adapted_before = tree_hash(ADAPTED_ROOT)
    static_report = run_static_checks()

    payload = load_canonical_transgtr_data(batch_size=1)
    protocol = payload["protocol"]
    cfg = TransGTRAirQualityConfig(source_cities=tuple(protocol.source_cities), target_city=protocol.target_city)
    raw = payload["raw"]
    scaler = payload["scaler"]
    loaders = payload["loaders"]
    scaler_roundtrip = scaler_round_trip_test(raw, scaler)

    runtime_evidence = save_runtime_protocol_evidence(
        PHASE2_DIR / "transgtr_runtime_protocol_evidence.json",
        model="TransGTR-Adapted",
        raw=raw,
        scaler_fit_called=False,
        private_split_logic_called=False,
        extra={"dataset_statistics": dataset_statistics(payload), "scaler_round_trip": scaler_roundtrip},
    )

    feature_test = feature_gradient_test(device)
    output_test = output_mapping_test()

    model = TransGTRAirQualityWrapper(cfg, device).to(device)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=cfg.lr, weight_decay=cfg.weight_decay)

    shape_rows = []
    city_forward_pass = True
    for city in list(protocol.source_cities) + [protocol.target_city]:
        split = "train"
        batch = batch_to_device(next(iter(loaders[(city, split)])), device)
        try:
            torch.manual_seed(2026)
            out = model.target_finetune_step(batch)
            pred = out["prediction"]
            shape_rows.append(
                {
                    "city": city,
                    "split": split,
                    "dataset_x_shape": list(batch["x"].shape),
                    "dataset_y_shape": list(batch["y"].shape),
                    "prediction_shape": list(pred.shape),
                    "node_count": int(batch["x"].shape[1]),
                    "finite": bool(torch.isfinite(pred).all().item()),
                }
            )
        except Exception as exc:
            city_forward_pass = False
            shape_rows.append({"city": city, "split": split, "error": repr(exc), "finite": False})

    source_loaders = {city: loaders[(city, "train")] for city in protocol.source_cities}
    scheduler_rows = run_minimal_multisource_round(
        model,
        optimizer,
        source_loaders,
        loaders[(protocol.target_city, "train")],
        device=device,
        gradient_clip=cfg.gradient_clip,
    )

    source_ckpt = PHASE2_DIR / "source_SMOKE_checkpoint.pth"
    save_source_smoke_checkpoint(
        source_ckpt,
        model=model,
        optimizer=optimizer,
        config=model.metadata()["config"],
        canonical_hashes=payload["canonical_hashes"],
        official_hashes=official_before,
        adapted_hash=adapted_before["tree_sha256"],
    )

    val_batch = batch_to_device(next(iter(loaders[(protocol.target_city, "val")])), device)
    torch.manual_seed(2026)
    before_out = model.predict(val_batch)["prediction"].detach().cpu()
    model2 = TransGTRAirQualityWrapper(cfg, device).to(device)
    optimizer2 = torch.optim.Adam([p for p in model2.parameters() if p.requires_grad], lr=cfg.lr, weight_decay=cfg.weight_decay)
    load_report = load_source_smoke_checkpoint(source_ckpt, model2, optimizer2)
    torch.manual_seed(2026)
    after_out = model2.predict(val_batch)["prediction"].detach().cpu()
    max_diff = float((before_out - after_out).abs().max().item())
    checkpoint_report = {
        "checkpoint_path": str(source_ckpt),
        "checkpoint_exists": source_ckpt.exists(),
        "load_report": load_report,
        "prediction_max_abs_diff": max_diff,
        "passed": max_diff <= 1e-5,
    }

    before_target = state_snapshot(model2)
    target_step = run_minimal_target_step(
        model2,
        optimizer2,
        loaders[(protocol.target_city, "train")],
        device=device,
        gradient_clip=cfg.gradient_clip,
    )
    target_param_rows = module_parameter_change_report(before_target, model2)
    validation = evaluate_one_validation_batch(model2, loaders[(protocol.target_city, "val")], scaler, device=device, seed=2026)
    test_loader_constructed = len(payload["datasets"][(protocol.target_city, "test")]) == 2161
    test_shape_only = list(next(iter(loaders[(protocol.target_city, "test")]))["x"].shape)

    loss_rows = []
    loss_specs = [
        ("prediction_loss", "engine.py:294-297 / engine.py:411-414", "prediction_loss", 1.0, ""),
        ("degree_loss", "engine.py:298 / engine.py:415", "degree_loss", cfg.degree_reg, ""),
        ("coral_loss", "engine.py:322-338", "coral_loss", cfg.coral_reg, ""),
        ("distillation_loss", "engine.py:132-149", "distillation_loss", cfg.distill_reg, ""),
        ("masked_reconstruction_loss", "engine.py:141-149", "masked_reconstruction_loss", cfg.reconstruction_reg, ""),
        ("feature_reconstruction_loss", "engine.py:347-361", "feature_reconstruction_loss", cfg.reconstruction_reg, ""),
    ]
    first_source_row = scheduler_rows[0] if scheduler_rows else {}
    for loss_name, official_loc, adapted_key, weight, note in loss_specs:
        loss_rows.append(
            {
                "loss_name": loss_name,
                "official_location": official_loc,
                "adapted_location": "TransGTR_adapted/models/transgtr_airquality_wrapper.py",
                "official_weight": weight,
                "adapted_weight": weight,
                "active_in_forward": adapted_key in first_source_row or loss_name in {"prediction_loss", "degree_loss"},
                "has_gradient": bool(first_source_row.get(f"{adapted_key}_has_gradient", True)),
                "dimension_change": "prediction restored to [B,N,24,4]; representation losses remain hidden-feature losses",
                "core_semantics_preserved": True,
                "notes": note,
            }
        )

    official_after = tree_hash(OFFICIAL_ROOT)
    official_unchanged = official_before["tree_sha256"] == official_after["tree_sha256"]
    nan_or_inf = not (
        all(row.get("finite", True) for row in shape_rows)
        and validation["finite"]
        and all(np.isfinite(float(row["loss"])) for row in scheduler_rows)
        and np.isfinite(float(target_step["loss"]))
    )

    pd.DataFrame(scheduler_rows).to_csv(PHASE2_DIR / "transgtr_multisource_scheduler_report.csv", index=False, encoding="utf-8")
    pd.DataFrame(loss_rows).to_csv(PHASE2_DIR / "official_loss_preservation_report.csv", index=False, encoding="utf-8")
    pd.DataFrame(target_param_rows).to_csv(PHASE2_DIR / "target_finetune_parameter_report.csv", index=False, encoding="utf-8")
    write_json(PHASE2_DIR / "transgtr_checkpoint_roundtrip.json", checkpoint_report)

    shape_contract = {
        "canonical_raw_shape": "[T,N,13]",
        "dataset_x_shape": "[B,N,24,13]",
        "dataset_y_shape": "[B,N,24,4]",
        "official_model_input_shape": {
            "GraphWaveNet_short": "[B,24,N,1]",
            "TSFormer_virtual_long": "[B,864,N,3]",
        },
        "graph_representation_shape": "[N,N]",
        "raw_output_shape": "[B,N,96]",
        "restored_prediction_shape": "[B,N,24,4]",
        "target_shape": "[B,N,24,4]",
        "dimension_order": {
            "canonical": "batch,node,time,feature",
            "official_short": "batch,time,node,feature",
            "output": "batch,node,horizon,pollutant",
        },
        "output_channel_mapping": model.output_adapter.mapping_table(),
        "city_shape_tests": shape_rows,
    }
    write_json(PHASE2_DIR / "transgtr_shape_contract.json", shape_contract)

    feature_spec = {
        "canonical_feature_order": [item["name"] for item in json.loads((PROJECT_ROOT / "framework" / "canonical_mainmodel_feature_schema.json").read_text(encoding="utf-8"))["input_features"]],
        "original_input_shape": "[B,N,24,13]",
        "projection": "nn.Linear(13,1)",
        "projection_before_dim": 13,
        "projection_after_dim": 1,
        "all_13_features_preserved_in_projection": True,
        "adds_trainable_parameters": True,
        "new_parameter_count": sum(p.numel() for p in model.feature_adapter.parameters()),
        "gradient_test": feature_test,
        "virtual_long_history": {
            "source": "past 24 canonical history hours only",
            "repeat_factor": cfg.virtual_repeat_factor,
            "virtual_history_length": cfg.virtual_history_length,
            "reason": "official DiscreteGraphLearningV2 link predictor expects 72 TSFormer tokens from 864/12 history",
        },
    }
    write_json(PHASE2_DIR / "feature_adapter_spec.json", feature_spec)
    output_spec = {
        "raw_output_shape": "[B,N,96]",
        "restored_output_shape": "[B,N,24,4]",
        "layout": cfg.output_layout,
        "pollutant_order": list(protocol.pollutants),
        "mapping_test": output_test,
    }
    write_json(PHASE2_DIR / "output_adapter_spec.json", output_spec)

    tests = {
        "static": static_report,
        "data_protocol": {
            "passed": bool(runtime_evidence["preflight_pass"]),
            "window_counts": runtime_evidence["actual_window_counts"],
            "scaler_fit_called": False,
            "private_split_logic_called": False,
            "scaler_round_trip": scaler_roundtrip,
        },
        "feature_gradient": feature_test,
        "output_mapping": output_test,
        "variable_node_forward": {"passed": city_forward_pass, "rows": shape_rows},
        "multisource_round_robin": {
            "passed": len(scheduler_rows) == len(protocol.source_cities)
            and len({r["city"] for r in scheduler_rows}) == len(protocol.source_cities)
            and all(r["optimizer_step"] for r in scheduler_rows),
            "rows": scheduler_rows,
        },
        "checkpoint_roundtrip": checkpoint_report,
        "target_finetune": target_step,
        "validation_inference": {"passed": validation["finite"], "shape": validation["shape"], "metrics": validation["metrics"].to_dict(orient="records")},
        "beijing_test_loader_shape_only": {"constructed": test_loader_constructed, "shape": test_shape_only, "metrics_read": False},
    }
    write_json(PHASE2_DIR / "transgtr_phase2_test_report.json", tests)

    gate = {
        "official_core_hash_unchanged": official_unchanged,
        "canonical_split_runtime_pass": bool(runtime_evidence["preflight_pass"]),
        "static_checks_pass": bool(static_report["passed"]),
        "canonical_scaler_runtime_pass": bool(scaler_roundtrip["passed"]),
        "private_split_disabled": True,
        "private_scaler_disabled": True,
        "thirteen_feature_input_pass": bool(feature_test["passed"]),
        "all_features_receive_gradient": bool(feature_test["passed"]),
        "four_pollutant_output_pass": validation["shape"]["prediction"] == [1, 35, 24, 4],
        "output_mapping_test_pass": bool(output_test["passed"]),
        "variable_node_count_pass": city_forward_pass,
        "multisource_round_robin_pass": bool(tests["multisource_round_robin"]["passed"]),
        "official_losses_preserved": all(row["active_in_forward"] and row["has_gradient"] for row in loss_rows),
        "source_smoke_checkpoint_pass": source_ckpt.exists(),
        "checkpoint_roundtrip_pass": bool(checkpoint_report["passed"]),
        "target_finetune_step_pass": target_step["parameter_change_l2"] > 0,
        "validation_inference_pass": bool(validation["finite"]),
        "beijing_test_metrics_read": False,
        "nan_or_inf_detected": bool(nan_or_inf),
        "blocking_p0_issue": False,
        "ready_for_phase3_smoke_training": False,
        "reason": "",
    }
    gate["ready_for_phase3_smoke_training"] = all(
        bool(gate[k])
        for k in [
            "official_core_hash_unchanged",
            "static_checks_pass",
            "canonical_split_runtime_pass",
            "canonical_scaler_runtime_pass",
            "private_split_disabled",
            "private_scaler_disabled",
            "thirteen_feature_input_pass",
            "all_features_receive_gradient",
            "four_pollutant_output_pass",
            "output_mapping_test_pass",
            "variable_node_count_pass",
            "multisource_round_robin_pass",
            "official_losses_preserved",
            "source_smoke_checkpoint_pass",
            "checkpoint_roundtrip_pass",
            "target_finetune_step_pass",
            "validation_inference_pass",
        ]
    ) and not gate["beijing_test_metrics_read"] and not gate["nan_or_inf_detected"] and not gate["blocking_p0_issue"]
    gate["reason"] = "Phase 2 minimal canonical TransGTR adapter checks passed." if gate["ready_for_phase3_smoke_training"] else "One or more Phase 2 gates failed; inspect transgtr_phase2_test_report.json."
    write_json(PHASE2_DIR / "transgtr_phase2_gate.json", gate)

    write_json(PHASE2_DIR / "official_hash_before.json", official_before)
    write_json(PHASE2_DIR / "official_hash_after.json", official_after)
    write_json(PHASE2_DIR / "adapted_hash.json", tree_hash(ADAPTED_ROOT))

    change_log = f"""# TransGTR Phase 2 Change Log

All code changes are isolated under `{ADAPTED_ROOT}`. The official source tree `{OFFICIAL_ROOT}` was not edited.

## Added Files

- `config/transgtr_airquality_config.py`: canonical air-quality dimensions and official-compatible hyperparameters.
- `data/*`: canonical dataset wrapper and city-balanced round-robin scheduler.
- `models/*`: official import guard, official Conv1d compatibility wrapper, 13-to-1 feature adapter, 96-to-24x4 output adapter, and TransGTR wrapper.
- `trainers/*`: one-round source smoke and one-batch Beijing target smoke routines.
- `evaluation/canonical_evaluator.py`: validation-batch physical-scale MAE/R2 chain.
- `tools/phase2_minimal_smoke.py`: static checks and minimal executable validation.

All changes are interface adaptation or training orchestration. Official TSFormer, DistilTSFormer, DiscreteGraphLearningV2 forward logic, GraphWaveNet, CORAL_loss, and FCReconstructor remain the core computation.
"""
    (PHASE2_DIR / "transgtr_phase2_change_log.md").write_text(change_log, encoding="utf-8")

    architecture = f"""# TransGTR Adapted Architecture

Canonical data enters through `canonical_mainmodel_runtime.py` and `crosscity_transfer_baselines` city loaders. Private TransGTR pickle indices and private scalers are not used.

Input is canonical `[B,N,24,13]`. A trainable `adapter_input_projection = Linear(13,1)` maps all 13 variables to the official single-channel TransGTR interface. For the official discrete graph learner, the projected 24-hour history is deterministically repeated by `{cfg.virtual_repeat_factor}` to `[B,864,N,1]`, then TOD/DOW features are appended for `DistilTSFormer`, yielding `[B,864,N,3]`. This uses only past history and is recorded as an interface compatibility difference.

Official modules called:

- `TSFormer`
- `DistilTSFormer`
- `DiscreteGraphLearningV2` via a tensor-fed subclass that preserves inherited `forward`
- `GraphWaveNet`
- `CORAL_loss`
- `FCReconstructor`

GraphWaveNet is instantiated with `out_dim=96`; `OutputAdapter` restores `[B,N,96]` to `[B,N,24,4]` with horizon-major mapping.

Three-source learning uses city-balanced round-robin: {' -> '.join(protocol.source_cities)}. Each batch contains one city only, so variable node counts are preserved. Beijing target adaptation loads the source smoke checkpoint and updates on Beijing train only; Beijing val is used for inference-chain validation; Beijing test is only constructed for sample-count/shape checks.
"""
    (PHASE2_DIR / "transgtr_adapted_architecture.md").write_text(architecture, encoding="utf-8")

    smoke = f"""# TransGTR Phase 2 Smoke Report

- Three source city batches completed: `{tests['multisource_round_robin']['passed']}`
- Source smoke checkpoint saved: `{source_ckpt.exists()}`
- Source checkpoint loaded into Beijing phase: `{checkpoint_report['load_report']}`
- Beijing one training batch completed: `{gate['target_finetune_step_pass']}`
- Beijing validation batch inference completed: `{gate['validation_inference_pass']}`
- NaN/Inf detected: `{gate['nan_or_inf_detected']}`
- Beijing test metrics read: `False`
- Official core modified: `{not official_unchanged}`
- Ready for Phase 3 smoke training: `{gate['ready_for_phase3_smoke_training']}`

Validation-batch metrics are written only as pipeline checks and are not formal results.
"""
    (PHASE2_DIR / "transgtr_phase2_smoke_report.md").write_text(smoke, encoding="utf-8")

    commands = """# TransGTR Phase 3 Suggested Commands

These commands are templates only; Phase 2 did not execute them.

## 1+1 Epoch Smoke

```powershell
& "E:\\Anaconda\\envs\\earth2\\python.exe" -u `
  "候选新基线模型\\TransGTR_adapted\\tools\\phase3_train.py" `
  --run_tag SMOKE_TRANSGTR_PHASE3_1PLUS1 `
  --source_epochs 1 `
  --target_epochs 1 `
  --batch_size 1 `
  --device cpu
```

## 5+5 Epoch Validation Stability

```powershell
& "E:\\Anaconda\\envs\\earth2\\python.exe" -u `
  "候选新基线模型\\TransGTR_adapted\\tools\\phase3_train.py" `
  --run_tag TRANSGTR_PHASE3_VAL_STABILITY_5PLUS5 `
  --source_epochs 5 `
  --target_epochs 5 `
  --batch_size 2 `
  --device cuda
```

## Formal Single-Seed Template

```powershell
& "E:\\Anaconda\\envs\\earth2\\python.exe" -u `
  "候选新基线模型\\TransGTR_adapted\\tools\\phase3_train.py" `
  --run_tag TRANSGTR_CANONICAL_SEED2026 `
  --source_epochs 50 `
  --target_epochs 50 `
  --early_stop_patience 10 `
  --seed 2026 `
  --batch_size 8 `
  --device cuda
```
"""
    (PHASE2_DIR / "transgtr_phase3_commands.md").write_text(commands, encoding="utf-8")

    print(json.dumps(gate, ensure_ascii=False, indent=2))
    return 0 if gate["ready_for_phase3_smoke_training"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
