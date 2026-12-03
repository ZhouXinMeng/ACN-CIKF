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
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F



def _repo_root() -> "Path":
    """Locate the repository root (the folder that contains repo_paths.py)."""
    _here = Path(__file__).resolve()
    for _cand in _here.parents:
        if (_cand / "repo_paths.py").is_file():
            return _cand
    raise RuntimeError("repository root not found above %s" % _here)


ROOT = _repo_root()
if str(ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(ROOT))

from FEPCross.adapted.canonical_data import (  # noqa: E402
    POLLUTANT_ORDER,
    build_univariate_datasets,
    canonical_evidence,
    make_loader,
    prepare_canonical,
    schema_mapping,
)
from FEPCross_fair.fepcross_official_adapter import (  # noqa: E402
    FEPCrossOfficialFair,
    OFFICIAL_ROOT,
)
from common.canonical_protocol import canonical_file_hashes  # noqa: E402
from common.metrics import compute_metrics  # noqa: E402
from common.trainer_utils import adjacency_tensor, batch_to_device  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Official-core FEPCross adaptation for the canonical 24h-to-24h Beijing transfer protocol."
    )
    parser.add_argument("--run-tag", default="FEPCROSS_OFFICIAL_FAIR_SEED2026")
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parent / "results"))
    parser.add_argument("--pollutants", default="PM2.5,PM10,O3,NO2")
    parser.add_argument("--source-cities", default="宜宾,伦敦,武汉")
    parser.add_argument("--target-city", default="北京")
    parser.add_argument("--lag", type=int, default=24)
    parser.add_argument("--pre-len", type=int, default=24)
    parser.add_argument("--source-train-months", default="1,2,3,4,5,6,7,8")
    parser.add_argument("--source-val-months", default="9")
    parser.add_argument("--target-train-months", default="1,2,3,4,5,6,7,8")
    parser.add_argument("--target-val-months", default="9")
    parser.add_argument("--target-test-months", default="10,11,12")
    parser.add_argument("--normalization", default="source_global")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--pretrain-epochs", type=int, default=50)
    parser.add_argument("--finetune-epochs", type=int, default=50)
    parser.add_argument("--pretrain-patience", type=int, default=5)
    parser.add_argument("--finetune-patience", type=int, default=5)
    parser.add_argument("--min-delta", type=float, default=0.0)
    parser.add_argument("--pretrain-lr", type=float, default=1e-4)
    parser.add_argument("--finetune-lr", type=float, default=1e-3)
    parser.add_argument("--forecast-loss", choices=["mse", "huber", "mae"], default="mse")
    parser.add_argument("--momentum-ratio", type=float, default=0.9)
    parser.add_argument("--finetune-encoder", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--print-every", type=int, default=10)
    parser.add_argument("--max-train-batches", type=int, default=0, help="Debug only; 0 uses all batches.")
    parser.add_argument("--max-eval-batches", type=int, default=0, help="Debug only; 0 uses all batches.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--reuse-source-checkpoints",
        action="store_true",
        help="Reuse existing source_best_<pollutant>.pth files in the same run directory.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def tree_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*.py") if p.is_file()):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pollutant_slug(name: str) -> str:
    return name.lower().replace(".", "")


def forecast_loss(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, name: str) -> torch.Tensor:
    mask = mask.to(dtype=prediction.dtype)
    if name == "mse":
        raw = F.mse_loss(prediction, target, reduction="none")
    elif name == "mae":
        raw = F.l1_loss(prediction, target, reduction="none")
    else:
        raw = F.huber_loss(prediction, target, delta=0.5, reduction="none")
    return (raw * mask).sum() / mask.sum().clamp_min(1.0)


def inverse_single(tensor: torch.Tensor, scaler: Any, feature_index: int) -> torch.Tensor:
    mean = tensor.new_tensor(float(scaler.mean[feature_index]))
    std = tensor.new_tensor(float(scaler.std[feature_index]))
    return tensor * std + mean


def scalar_metrics(prediction: np.ndarray, target: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    valid = mask > 0
    pred = prediction[valid]
    truth = target[valid]
    error = pred - truth
    ss_res = float(np.sum(error**2))
    ss_tot = float(np.sum((truth - np.mean(truth)) ** 2))
    return {
        "MAE": float(np.mean(np.abs(error))),
        "RMSE": float(np.sqrt(np.mean(error**2))),
        "R2": float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else float("nan"),
    }


def source_pretrain_epoch(
    model: FEPCrossOfficialFair,
    loaders: dict[str, Any],
    raw: dict[str, dict],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_batches: int,
    print_every: int,
    pollutant: str,
) -> dict[str, float]:
    model.train()
    totals = {key: 0.0 for key in ["total", "time", "amplitude", "phase", "contrastive"]}
    count = 0
    for city, loader in loaders.items():
        limit = min(len(loader), max_batches) if max_batches else len(loader)
        for batch_index, batch in enumerate(loader, start=1):
            if max_batches and batch_index > max_batches:
                break
            batch = batch_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            losses = model.pretrain_losses(
                batch["x"],
                adjacency_tensor(raw[city], device),
                batch["timestamps_history"],
                include_contrastive=True,
            )
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.official_encoder.parameters(), 5.0)
            optimizer.step()
            for key in totals:
                totals[key] += float(losses[key].detach().cpu())
            count += 1
            if print_every and (batch_index == 1 or batch_index % print_every == 0 or batch_index == limit):
                print(
                    f"[FEPCross][{pollutant}][PRETRAIN][{city}] batch={batch_index}/{limit} "
                    f"loss={float(losses['total'].detach().cpu()):.6f}",
                    flush=True,
                )
    result = {key: value / max(count, 1) for key, value in totals.items()}
    result["batches"] = count
    return result


@torch.no_grad()
def source_pretrain_validation(
    model: FEPCrossOfficialFair,
    loaders: dict[str, Any],
    raw: dict[str, dict],
    scaler: Any,
    feature_index: int,
    device: torch.device,
    max_batches: int,
) -> dict[str, float]:
    model.eval()
    totals = {key: 0.0 for key in ["time", "amplitude", "phase", "time_mae_real"]}
    count = 0
    scale = float(scaler.std[feature_index])
    for city, loader in loaders.items():
        for batch_index, batch in enumerate(loader, start=1):
            if max_batches and batch_index > max_batches:
                break
            batch = batch_to_device(batch, device)
            output = model.pretrain_forward(
                batch["x"],
                adjacency_tensor(raw[city], device),
                batch["timestamps_history"],
                include_augmented=False,
            )
            totals["time"] += float(F.mse_loss(output["time_reconstruction"], output["time_target"]).cpu())
            totals["amplitude"] += float(
                F.mse_loss(output["amplitude_reconstruction"], output["amplitude_target"]).cpu()
            )
            totals["phase"] += float(F.mse_loss(output["phase_reconstruction"], output["phase_target"]).cpu())
            totals["time_mae_real"] += float(
                (torch.mean(torch.abs(output["time_reconstruction"] - output["time_target"])) * scale).cpu()
            )
            count += 1
    result = {key: value / max(count, 1) for key, value in totals.items()}
    result["batches"] = count
    return result


def target_train_epoch(
    model: FEPCrossOfficialFair,
    loader: Any,
    adjacency: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    loss_name: str,
    max_batches: int,
    print_every: int,
    pollutant: str,
) -> dict[str, float]:
    model.train()
    total = 0.0
    count = 0
    limit = min(len(loader), max_batches) if max_batches else len(loader)
    for batch_index, batch in enumerate(loader, start=1):
        if max_batches and batch_index > max_batches:
            break
        batch = batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        prediction = model.forward_target(batch, adjacency, update_momentum=True)
        loss = forecast_loss(prediction, batch["y"], batch["y_target_mask"], loss_name)
        loss.backward()
        torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 5.0)
        optimizer.step()
        total += float(loss.detach().cpu())
        count += 1
        if print_every and (batch_index == 1 or batch_index % print_every == 0 or batch_index == limit):
            print(
                f"[FEPCross][{pollutant}][FINETUNE][北京] batch={batch_index}/{limit} "
                f"loss={float(loss.detach().cpu()):.6f}",
                flush=True,
            )
    return {"loss": total / max(count, 1), "batches": count}


@torch.no_grad()
def evaluate_forecast(
    model: FEPCrossOfficialFair,
    loader: Any,
    adjacency: torch.Tensor,
    scaler: Any,
    feature_index: int,
    device: torch.device,
    loss_name: str,
    max_batches: int,
) -> dict[str, Any]:
    model.eval()
    predictions, targets, masks, timestamps = [], [], [], []
    losses = []
    for batch_index, batch in enumerate(loader, start=1):
        if max_batches and batch_index > max_batches:
            break
        batch = batch_to_device(batch, device)
        prediction = model.forward_target(batch, adjacency, update_momentum=False)
        losses.append(float(forecast_loss(prediction, batch["y"], batch["y_target_mask"], loss_name).cpu()))
        predictions.append(inverse_single(prediction, scaler, feature_index).cpu().numpy())
        targets.append(inverse_single(batch["y"], scaler, feature_index).cpu().numpy())
        masks.append(batch["y_target_mask"].cpu().numpy())
        timestamps.append(batch["timestamps_future"].cpu().numpy())
    prediction_np = np.concatenate(predictions, axis=0)
    target_np = np.concatenate(targets, axis=0)
    mask_np = np.concatenate(masks, axis=0)
    return {
        "prediction": prediction_np,
        "target": target_np,
        "mask": mask_np,
        "timestamps_future": np.concatenate(timestamps, axis=0),
        "loss": float(np.mean(losses)),
        "metrics": scalar_metrics(prediction_np, target_np, mask_np),
    }


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    if args.lag != 24 or args.pre_len != 24:
        raise ValueError("The fair FEPCross adapter is intentionally fixed to canonical lag=24 and pre_len=24.")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; use --device cpu for a CPU smoke run.")
    if args.smoke:
        args.pretrain_epochs = 1
        args.finetune_epochs = 1
        args.max_train_batches = args.max_train_batches or 1
        args.max_eval_batches = args.max_eval_batches or 1
    set_seed(args.seed)
    device = torch.device(args.device)
    pollutants = [name.strip() for name in args.pollutants.split(",") if name.strip()]
    unknown = sorted(set(pollutants) - set(POLLUTANT_ORDER))
    if unknown:
        raise ValueError(f"Unknown pollutants: {unknown}")

    run_dir = Path(args.output_dir) / args.run_tag / "fepcross"
    run_dir.mkdir(parents=True, exist_ok=True)
    official_hash_before = tree_sha256(OFFICIAL_ROOT)
    protocol, raw, scaler, preflight = prepare_canonical(args)
    if not preflight["passed"]:
        raise RuntimeError("Canonical main-model preflight failed.")
    mapping = schema_mapping(pollutants)
    target_nodes = len(raw[protocol.target_city]["station_order"])
    target_adjacency = adjacency_tensor(raw[protocol.target_city], device)

    history_path = run_dir / "train_history.csv"
    if args.reuse_source_checkpoints and history_path.exists():
        all_history = pd.read_csv(history_path).to_dict(orient="records")
    else:
        all_history: list[dict[str, Any]] = []
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    timestamps_reference: np.ndarray | None = None
    checkpoint_report: dict[str, Any] = {}
    adapter_report: dict[str, Any] = {}

    for pollutant in pollutants:
        feature_index = mapping[pollutant]["feature_index"]
        datasets = build_univariate_datasets(raw, scaler, protocol, pollutant, mapping[pollutant])
        source_train_loaders = {
            city: make_loader(datasets[(city, "train")], args.batch_size, shuffle=True)
            for city in protocol.source_cities
        }
        source_val_loaders = {
            city: make_loader(datasets[(city, "val")], args.batch_size, shuffle=False)
            for city in protocol.source_cities
        }
        target_train_loader = make_loader(
            datasets[(protocol.target_city, "train")], args.batch_size, shuffle=True
        )
        target_val_loader = make_loader(
            datasets[(protocol.target_city, "val")], args.batch_size, shuffle=False
        )
        target_test_loader = make_loader(
            datasets[(protocol.target_city, "test")], args.batch_size, shuffle=False
        )

        model = FEPCrossOfficialFair(
            horizon=args.pre_len,
            momentum_ratio=args.momentum_ratio,
            device=device,
        ).to(device)
        source_optimizer = torch.optim.Adam(model.official_encoder.parameters(), lr=args.pretrain_lr)
        source_best_path = run_dir / "checkpoints" / f"source_best_{pollutant_slug(pollutant)}.pth"
        source_best = float("inf")
        source_best_epoch = 0
        source_wait = 0
        if args.reuse_source_checkpoints and source_best_path.exists():
            source_payload = torch.load(source_best_path, map_location=device)
            source_best = float(source_payload["validation_time_reconstruction_mae"])
            source_best_epoch = int(source_payload["epoch"])
            print(
                f"[FEPCross][{pollutant}][PRETRAIN] reused checkpoint "
                f"best={source_best:.4f}@{source_best_epoch}: {source_best_path}",
                flush=True,
            )
        else:
            for epoch in range(1, args.pretrain_epochs + 1):
                started = time.perf_counter()
                train_stats = source_pretrain_epoch(
                    model,
                    source_train_loaders,
                    raw,
                    source_optimizer,
                    device,
                    args.max_train_batches,
                    args.print_every,
                    pollutant,
                )
                val_stats = source_pretrain_validation(
                    model,
                    source_val_loaders,
                    raw,
                    scaler,
                    feature_index,
                    device,
                    args.max_eval_batches,
                )
                objective = val_stats["time_mae_real"]
                improved = objective < source_best - args.min_delta
                if improved:
                    source_best = objective
                    source_best_epoch = epoch
                    source_wait = 0
                    save_checkpoint(
                        source_best_path,
                        {
                            "encoder_state": model.official_encoder.state_dict(),
                            "epoch": epoch,
                            "validation_time_reconstruction_mae": objective,
                            "pollutant": pollutant,
                        },
                    )
                else:
                    source_wait += 1
                row = {
                    "pollutant": pollutant,
                    "stage": "source_pretrain",
                    "epoch": epoch,
                    "train_loss": train_stats["total"],
                    "train_time_mse": train_stats["time"],
                    "train_amplitude_mse": train_stats["amplitude"],
                    "train_phase_mse": train_stats["phase"],
                    "train_contrastive": train_stats["contrastive"],
                    "validation_time_mse": val_stats["time"],
                    "validation_time_mae_real": objective,
                    "best_epoch": source_best_epoch,
                    "best_validation_objective": source_best,
                    "wait": source_wait,
                    "seconds": time.perf_counter() - started,
                    "is_best": improved,
                }
                all_history.append(row)
                print(
                    f"[FEPCross][{pollutant}][PRETRAIN] epoch={epoch}/{args.pretrain_epochs} "
                    f"train={train_stats['total']:.6f} val_recon_MAE={objective:.4f} "
                    f"best={source_best:.4f}@{source_best_epoch} wait={source_wait}/{args.pretrain_patience} "
                    f"time={row['seconds']:.1f}s",
                    flush=True,
                )
                pd.DataFrame(all_history).to_csv(history_path, index=False, encoding="utf-8-sig")
                if args.pretrain_patience > 0 and source_wait >= args.pretrain_patience:
                    print(f"[FEPCross][{pollutant}][PRETRAIN] early_stop epoch={epoch}", flush=True)
                    break

        source_payload = torch.load(source_best_path, map_location=device)
        model.official_encoder.load_state_dict(source_payload["encoder_state"])
        model.ensure_forecaster(target_nodes, device, encoder_trainable=args.finetune_encoder)
        target_optimizer = torch.optim.Adam(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            lr=args.finetune_lr,
        )
        target_best_path = run_dir / "checkpoints" / f"target_best_{pollutant_slug(pollutant)}.pth"
        target_best = float("inf")
        target_best_epoch = 0
        target_wait = 0
        for epoch in range(1, args.finetune_epochs + 1):
            started = time.perf_counter()
            train_stats = target_train_epoch(
                model,
                target_train_loader,
                target_adjacency,
                target_optimizer,
                device,
                args.forecast_loss,
                args.max_train_batches,
                args.print_every,
                pollutant,
            )
            validation = evaluate_forecast(
                model,
                target_val_loader,
                target_adjacency,
                scaler,
                feature_index,
                device,
                args.forecast_loss,
                args.max_eval_batches,
            )
            objective = validation["metrics"]["MAE"]
            improved = objective < target_best - args.min_delta
            if improved:
                target_best = objective
                target_best_epoch = epoch
                target_wait = 0
                save_checkpoint(
                    target_best_path,
                    {
                        "model_state": model.state_dict(),
                        "epoch": epoch,
                        "validation_metrics": validation["metrics"],
                        "validation_loss": validation["loss"],
                        "pollutant": pollutant,
                        "num_nodes": target_nodes,
                        "encoder_trainable": bool(args.finetune_encoder),
                    },
                )
            else:
                target_wait += 1
            row = {
                "pollutant": pollutant,
                "stage": "target_finetune",
                "epoch": epoch,
                "train_loss": train_stats["loss"],
                "validation_loss": validation["loss"],
                "validation_MAE": validation["metrics"]["MAE"],
                "validation_RMSE": validation["metrics"]["RMSE"],
                "validation_R2": validation["metrics"]["R2"],
                "best_epoch": target_best_epoch,
                "best_validation_objective": target_best,
                "wait": target_wait,
                "seconds": time.perf_counter() - started,
                "is_best": improved,
            }
            all_history.append(row)
            print(
                f"[FEPCross][{pollutant}][FINETUNE] epoch={epoch}/{args.finetune_epochs} "
                f"train={train_stats['loss']:.6f} val_MAE={validation['metrics']['MAE']:.4f} "
                f"val_R2={validation['metrics']['R2']:.4f} best={target_best:.4f}@{target_best_epoch} "
                f"wait={target_wait}/{args.finetune_patience} time={row['seconds']:.1f}s",
                flush=True,
            )
            pd.DataFrame(all_history).to_csv(run_dir / "train_history.csv", index=False, encoding="utf-8-sig")
            if args.finetune_patience > 0 and target_wait >= args.finetune_patience:
                print(f"[FEPCross][{pollutant}][FINETUNE] early_stop epoch={epoch}", flush=True)
                break

        target_payload = torch.load(target_best_path, map_location=device)
        model.load_fair_state_dict(target_payload["model_state"])
        test_result = evaluate_forecast(
            model,
            target_test_loader,
            target_adjacency,
            scaler,
            feature_index,
            device,
            args.forecast_loss,
            args.max_eval_batches,
        )
        predictions.append(test_result["prediction"])
        targets.append(test_result["target"])
        masks.append(test_result["mask"])
        if timestamps_reference is None:
            timestamps_reference = test_result["timestamps_future"]
        elif not np.array_equal(timestamps_reference, test_result["timestamps_future"]):
            raise RuntimeError("Pollutant test timestamps are not aligned.")
        checkpoint_report[pollutant] = {
            "source_best": str(source_best_path),
            "source_best_sha256": file_sha256(source_best_path),
            "source_best_epoch": source_best_epoch,
            "source_best_validation_reconstruction_mae": source_best,
            "target_best": str(target_best_path),
            "target_best_sha256": file_sha256(target_best_path),
            "target_best_epoch": target_best_epoch,
            "target_best_validation_mae": target_best,
            "test_metrics": test_result["metrics"],
        }
        adapter_report[pollutant] = {
            "protocol_flags": model.protocol_flags,
            "official_source_hashes": model.official_source_hashes,
            "monitor": model.monitor,
            "gwn_conv1d_compat_wrappers": model.gwn_conv1d_wrapped_count,
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "trainable_parameters": sum(
                parameter.numel() for parameter in model.parameters() if parameter.requires_grad
            ),
        }
        print(
            f"[FEPCross][{pollutant}][TEST] MAE={test_result['metrics']['MAE']:.4f} "
            f"RMSE={test_result['metrics']['RMSE']:.4f} R2={test_result['metrics']['R2']:.4f}",
            flush=True,
        )
        del model, source_optimizer, target_optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()

    prediction_all = np.concatenate(predictions, axis=-1)
    target_all = np.concatenate(targets, axis=-1)
    mask_all = np.concatenate(masks, axis=-1)
    summary = compute_metrics(prediction_all, target_all, mask_all, pollutant_names=tuple(pollutants))
    summary.insert(0, "forecast_loss", args.forecast_loss)
    summary.insert(0, "pre_len", args.pre_len)
    summary.insert(0, "lag", args.lag)
    summary.insert(0, "test_months", args.target_test_months)
    summary.insert(0, "val_months", args.target_val_months)
    summary.insert(0, "train_months", args.target_train_months)
    summary.insert(0, "target_norm_strategy", "source_global")
    summary.insert(0, "target_city", protocol.target_city)
    summary.insert(0, "source_cities", ",".join(protocol.source_cities))
    summary.insert(0, "display_name", "FEPCross-Official-Fair")
    summary.insert(0, "model", "fepcross")
    summary.insert(0, "run_tag", args.run_tag)
    summary.to_csv(run_dir / "aligned_summary.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(
        run_dir / "predictions.npz",
        prediction=prediction_all,
        target=target_all,
        target_mask=mask_all,
        station_mask=np.ones((prediction_all.shape[0], target_nodes), dtype=np.float32),
        station_order=np.asarray(raw[protocol.target_city]["station_order"], dtype=object),
        timestamps_future=timestamps_reference,
    )

    official_hash_after = tree_sha256(OFFICIAL_ROOT)
    first_datasets = build_univariate_datasets(
        raw, scaler, protocol, pollutants[0], mapping[pollutants[0]]
    )
    evidence = canonical_evidence(preflight, first_datasets, protocol)
    evidence.update(
        {
            "model": "fepcross",
            "display_name": "FEPCross-Official-Fair",
            "run_tag": args.run_tag,
            "canonical_protocol_files": canonical_file_hashes(),
            "official_source_root": str(OFFICIAL_ROOT),
            "official_python_tree_sha256_before": official_hash_before,
            "official_python_tree_sha256_after": official_hash_after,
            "official_source_unchanged": official_hash_before == official_hash_after,
            "source_cities": list(protocol.source_cities),
            "target_city": protocol.target_city,
            "source_train_months": args.source_train_months,
            "source_val_months": args.source_val_months,
            "target_train_months": args.target_train_months,
            "target_val_months": args.target_val_months,
            "target_test_months": args.target_test_months,
            "source_global_scaler": scaler.state_dict(),
            "input_contract": "one pollutant at a time, [B,N,24,1]",
            "output_contract": "one pollutant at a time, [B,N,24,1]",
            "future_meteorology_used": False,
            "future_pollutant_truth_used": False,
            "future_meteorology_reason": "Official FEPCross/FEPCross_combined has no future-exogenous input branch.",
            "official_transfer_route": "source frequency reconstruction/contrastive pretrain -> frozen encoder -> target FEPCross_combined/GWN finetune",
            "validation_checkpoint_selection": True,
            "test_used_for_checkpoint_selection": False,
            "test_windows": int(prediction_all.shape[0]),
            "test_metrics_computed": True,
            "beijing_test_metrics_computed": True,
            "smoke": bool(args.smoke),
            "max_train_batches": args.max_train_batches,
            "max_eval_batches": args.max_eval_batches,
            "early_stopping": {
                "source_pretrain": {
                    "patience": args.pretrain_patience,
                    "monitor": "source validation masked-time reconstruction MAE (real scale)",
                },
                "target_finetune": {
                    "patience": args.finetune_patience,
                    "monitor": "Beijing validation MAE (real scale)",
                },
            },
            "checkpoints": checkpoint_report,
            "adapters": adapter_report,
        }
    )
    (run_dir / "runtime_protocol_evidence.json").write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (run_dir / "run_args.json").write_text(
        json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.DataFrame(all_history).to_csv(run_dir / "train_history.csv", index=False, encoding="utf-8-sig")
    print(f"[FEPCross] completed: {run_dir / 'aligned_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
