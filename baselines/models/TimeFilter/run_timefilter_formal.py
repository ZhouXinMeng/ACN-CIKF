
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

def _repo_root() -> "Path":
    """Locate the repository root (the folder that contains repo_paths.py)."""
    _here = Path(__file__).resolve()
    for _cand in _here.parents:
        if (_cand / "repo_paths.py").is_file():
            return _cand
    raise RuntimeError("repository root not found above %s" % _here)


import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

def torch_load_compat(path, map_location=None):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError as exc:
        if 'weights_only' not in str(exc):
            raise
        return torch.load(path, map_location=map_location)


from common_protocol import (
    Logger,
    adapter_prediction,
    attach_city_id,
    build_city_data,
    build_source_global_scaler,
    compute_padding_shape,
    collect_prediction_arrays,
    evaluate_metrics,
    make_loader,
    make_mixed_source_loader,
    masked_huber,
    parse_bool,
    set_seed,
    unpack_batch,
    write_metrics,
)
from canonical_mainmodel_runtime import save_runtime_protocol_evidence, validate_protocol_hash
from phase5_canonical_artifacts import compute_pollutant_metrics, write_checkpoint_info, write_checkpoint_reload_report, write_metric_artifacts
from model_adapters import (
    MODEL_STATUSES,
    SUPPORTED_MODELS,
    UNSUPPORTED_OFFICIAL_MODELS,
    build_aligned_model,
    describe_model_origin,
)
from official_integrity import check_official_integrity, log_integrity_rows


PROJECT_ROOT = _repo_root()

# City inputs are read from ``<PROJECT_ROOT>/data/<city>/``.
DATA_ROOT = PROJECT_ROOT


AUX_LOSS_WEIGHTS = {
    "moe_loss": 0.05,  # TimeFilter official exp_long_term_forecasting.py
}


OFFICIAL_INTEGRITY_PACKAGES = {
    "timexer": ["TimeXer"],
    "timefilter": ["TimeFilter"],
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train supported official comparison models under the same data/split/evaluation protocol as 最优基线."
    )
    parser.add_argument("--models", default="timefilter", choices=["timefilter"], help="Locked to the TimeFilter baseline.")
    parser.add_argument("--run_tag", default="ALIGNED_BASELINES_DEFAULT")
    parser.add_argument("--source_cities", default="宜宾,伦敦,武汉")
    parser.add_argument("--target_city", default="北京")
    parser.add_argument("--pretrain_epochs", type=int, default=50)
    parser.add_argument("--finetune_epochs", type=int, default=50)
    parser.add_argument("--early_stop_patience", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--ft_batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--ft_learning_rate", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--huber_delta", type=float, default=0.5)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--lag", type=int, default=24)
    parser.add_argument("--pre_len", type=int, default=24)
    parser.add_argument("--label_len", type=int, default=12)
    parser.add_argument("--baseline_d_model", type=int, default=64)
    parser.add_argument("--baseline_d_ff", type=int, default=256)
    parser.add_argument("--baseline_heads", type=int, default=4)
    parser.add_argument("--baseline_layers", type=int, default=3)
    parser.add_argument("--patch_len", type=int, default=6)
    parser.add_argument("--dist_threshold", type=float, default=60.0)
    parser.add_argument("--train_start_month", type=int, default=1)
    parser.add_argument("--train_months", type=int, default=8)
    parser.add_argument("--val_months", type=int, default=1)
    parser.add_argument("--test_months", type=int, default=3)
    parser.add_argument("--pollutants", default="PM2.5,PM10,O3,NO2")
    parser.add_argument("--met_features", default="Pressure,Temperature,Humidity,Wind_dir,Wind_speed,era5_tp_mm,era5_rh,era5_u10,era5_v10")
    parser.add_argument("--target_norm_strategy", default="source_global", choices=["source_global", "target_train"])
    parser.add_argument("--single_city_only", type=parse_bool, default=False)
    parser.add_argument("--skip_pretrain", type=parse_bool, default=False)
    parser.add_argument("--finetune_trainable", default="all", choices=["all", "last"])
    parser.add_argument("--pretrain_max_batches", type=int, default=0)
    parser.add_argument("--finetune_max_batches", type=int, default=0)
    parser.add_argument("--val_max_batches", type=int, default=0)
    parser.add_argument("--test_max_batches", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def selected_models(models_arg):
    if models_arg.strip().lower() == "all":
        return list(SUPPORTED_MODELS)
    return [item.strip().lower() for item in models_arg.split(",") if item.strip()]


def prepare_data(args, logger):
    pollutants = [item.strip() for item in args.pollutants.split(",") if item.strip()]
    met_features = [item.strip() for item in args.met_features.split(",") if item.strip()]
    wind_cols = ["era5_u10", "era5_v10"]
    features = pollutants + [f for f in met_features if f not in wind_cols] + wind_cols
    var_dim = len(pollutants)
    source_cities = [] if args.single_city_only else [item.strip() for item in args.source_cities.split(",") if item.strip()]

    source_bundles = {city: build_city_data(DATA_ROOT, city, args, features, var_dim) for city in source_cities}
    source_global_scaler = None if args.single_city_only else build_source_global_scaler(source_bundles)
    target_scaler = source_global_scaler if args.target_norm_strategy == "source_global" else None
    target_bundle = build_city_data(DATA_ROOT, args.target_city, args, features, var_dim, scaler=target_scaler)

    source_city_id_map = {city: idx + 1 for idx, city in enumerate(source_cities)}
    target_bundle = attach_city_id(target_bundle, 0)
    source_bundles = {city: attach_city_id(bundle, source_city_id_map[city]) for city, bundle in source_bundles.items()}

    max_nodes, max_edges = compute_padding_shape([target_bundle, *source_bundles.values()])

    logger.log(f"[Protocol] root={DATA_ROOT}")
    logger.log(f"[Cities] sources={source_cities} target={args.target_city}")
    logger.log(f"[Features] {features}")
    logger.log(f"[Normalization] target_norm_strategy={args.target_norm_strategy}")
    logger.log(f"[Padding] fixed_nodes={max_nodes} fixed_edges={max_edges}")
    for city, bundle in [(args.target_city, target_bundle), *source_bundles.items()]:
        logger.log(
            f"[Data:{city}] data_file={bundle['data_file']} station_file={bundle['station_file']} "
            f"shape={bundle['data'].shape} train={bundle['split_labels']['train']} "
            f"val={bundle['split_labels']['val']} test={bundle['split_labels']['test']}"
        )
        logger.log(f"[Samples:{city}] train={len(bundle['train'])} val={len(bundle['val'])} test={len(bundle['test'])}")

    loaders = {
        "source_train": None if args.single_city_only else make_mixed_source_loader(source_bundles, "train", args.batch_size, True, max_nodes, max_edges),
        "source_val": None if args.single_city_only else make_mixed_source_loader(source_bundles, "val", args.batch_size, False, max_nodes, max_edges),
        "target_train": make_loader(target_bundle["train"], args.ft_batch_size, True, max_nodes, max_edges),
        "target_val": make_loader(target_bundle["val"], args.ft_batch_size, False, max_nodes, max_edges),
        "target_test": make_loader(target_bundle["test"], args.ft_batch_size, False, max_nodes, max_edges),
    }
    return {
        "pollutants": pollutants,
        "features": features,
        "var_dim": var_dim,
        "source_cities": source_cities,
        "source_city_id_map": source_city_id_map,
        "target_bundle": target_bundle,
        "source_bundles": source_bundles,
        "loaders": loaders,
        "max_nodes": max_nodes,
        "max_edges": max_edges,
    }


def configure_finetune_parameters(model, mode, logger):
    if mode == "all":
        for param in model.parameters():
            param.requires_grad = True
    elif mode == "last":
        keywords = ("head", "output", "proj", "end_conv", "fc", "linear")
        for name, param in model.named_parameters():
            param.requires_grad = any(keyword in name for keyword in keywords)
    else:
        raise ValueError(f"Unknown finetune mode: {mode}")

    trainable = [(name, param.numel()) for name, param in model.named_parameters() if param.requires_grad]
    total_trainable = sum(numel for _, numel in trainable)
    if total_trainable <= 0:
        raise RuntimeError(f"No trainable parameters selected for finetune_trainable={mode}")
    logger.log(f"[Finetune Params] mode={mode} trainable_params={total_trainable:,}")
    logger.log("[Finetune Params] trainable_names=" + ", ".join(name for name, _ in trainable[:80]))
    if len(trainable) > 80:
        logger.log(f"[Finetune Params] ... {len(trainable) - 80} more tensors omitted")
    return [param for param in model.parameters() if param.requires_grad]


def compute_total_loss(output, target, mask, huber_delta, include_aux):
    pred = adapter_prediction(output)
    prediction_loss = masked_huber(pred, target, mask, delta=huber_delta)
    aux_losses = output.get("aux_losses", {}) if isinstance(output, dict) else {}
    weighted_aux = {}
    total = prediction_loss
    for name, loss_value in aux_losses.items():
        if name not in AUX_LOSS_WEIGHTS:
            raise KeyError(f"No official auxiliary loss weight registered for {name}")
        weighted_aux[name] = loss_value
        if include_aux:
            total = total + AUX_LOSS_WEIGHTS[name] * loss_value
    return total, prediction_loss, weighted_aux


def _finite_gradients(model):
    for param in model.parameters():
        if param.grad is not None and not torch.isfinite(param.grad).all():
            return False
    return True


def run_loader_epoch(model, loader, optimizer, device, train, max_batches=0, huber_delta=0.5):
    model.train(mode=train)
    totals = {"total_loss": 0.0, "prediction_loss": 0.0}
    aux_totals = {}
    total_count = 0
    for batch_idx, batch in enumerate(loader):
        if max_batches and batch_idx >= max_batches:
            break
        if train:
            optimizer.zero_grad(set_to_none=True)
        x, y, future_x, mask, adj_mx, edge_index, edge_attr, edge_mask, hist_mark, dec_mark, dec_x, city_ids = unpack_batch(batch, device)
        output = model(
            x,
            future_x,
            adj_mx,
            edge_index,
            edge_attr,
            mask,
            edge_mask,
            hist_time=hist_mark,
            dec_time=dec_mark,
            dec_x=dec_x,
            target=y,
            city_ids=city_ids,
        )
        pred = adapter_prediction(output)
        if pred.shape != y.shape:
            raise RuntimeError(f"Prediction shape {tuple(pred.shape)} != target shape {tuple(y.shape)}")
        if not torch.isfinite(pred).all():
            raise FloatingPointError("Prediction contains NaN/Inf")
        loss, prediction_loss, aux_losses = compute_total_loss(output, y, mask, huber_delta, include_aux=train)
        if not torch.isfinite(loss):
            raise FloatingPointError("Loss contains NaN/Inf")
        if train:
            loss.backward()
            if not _finite_gradients(model):
                raise FloatingPointError("Gradient contains NaN/Inf")
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
        batch_size = x.shape[0]
        totals["total_loss"] += float(loss.detach().cpu()) * batch_size
        totals["prediction_loss"] += float(prediction_loss.detach().cpu()) * batch_size
        for name, value in aux_losses.items():
            aux_totals[name] = aux_totals.get(name, 0.0) + float(value.detach().cpu()) * batch_size
        total_count += batch_size
    denom = max(total_count, 1)
    result = {name: value / denom for name, value in totals.items()}
    for name, value in aux_totals.items():
        result[name] = value / denom
    return result, total_count


def log_model_origin(model, logger):
    origin = describe_model_origin(model)
    logger.log("[Model Origin] " + json.dumps(origin, ensure_ascii=False, indent=2))
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.log(f"[Model Params] total={total_params:,} trainable={trainable_params:,} official={origin.get('official_parameters'):,}")
    return total_params, origin


def _epoch_log(prefix, epoch, max_epochs, train_stats, train_count, val_stats, val_count):
    aux_train = " ".join(f"train_{k}={v:.6f}" for k, v in train_stats.items() if k not in {"total_loss", "prediction_loss"})
    aux_val = " ".join(f"val_{k}={v:.6f}" for k, v in val_stats.items() if k not in {"total_loss", "prediction_loss"})
    return (
        f"[{prefix}] Epoch {epoch:03d}/{max_epochs} | "
        f"train_total={train_stats['total_loss']:.6f} train_prediction={train_stats['prediction_loss']:.6f} ({train_count}) {aux_train} | "
        f"val_total={val_stats['total_loss']:.6f} val_prediction={val_stats['prediction_loss']:.6f} ({val_count}) {aux_val}"
    )


def train_one_model(args, model_name):
    if model_name in UNSUPPORTED_OFFICIAL_MODELS:
        print(f"[Skip:{model_name}] {UNSUPPORTED_OFFICIAL_MODELS[model_name]}", flush=True)
        return None

    set_seed(args.seed)
    run_dir = Path(__file__).resolve().parent / "results" / args.run_tag / model_name
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = Logger(run_dir / f"{model_name}.log")
    try:
        logger.log(f"[Config] model={model_name} status={MODEL_STATUSES.get(model_name)} run_tag={args.run_tag} seed={args.seed}")
        if args.single_city_only:
            args.skip_pretrain = True
            args.target_norm_strategy = "target_train"
            logger.log("[SingleCity] enabled: Beijing train/val/test only; source pretraining disabled; scaler fitted on Beijing train.")
        integrity_models = OFFICIAL_INTEGRITY_PACKAGES.get(model_name, [model_name])
        integrity_before = check_official_integrity(integrity_models)
        log_integrity_rows(integrity_before, logger, prefix="[Official Integrity Before]")
        data = prepare_data(args, logger)
        history_rows = []
        device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
        model = build_aligned_model(
            model_name,
            num_nodes=data["max_nodes"],
            input_dim=len(data["features"]),
            var_dim=data["var_dim"],
            lag=args.lag,
            pre_len=args.pre_len,
            args=args,
        ).to(device)
        total_params, origin = log_model_origin(model, logger)

        pretrain_path = run_dir / "pretrain_best_model.pth"
        if args.skip_pretrain and pretrain_path.exists():
            checkpoint = torch_load_compat(pretrain_path, map_location=device)
            model.load_state_dict(checkpoint["model_state_dict"])
            pretrain_best_val = float(checkpoint.get("best_val_loss", float("nan")))
            pretrain_best_epoch = int(checkpoint.get("best_epoch", 0))
            logger.log(f"[Pretrain] skipped; loaded checkpoint={pretrain_path}")
        elif args.skip_pretrain:
            pretrain_best_val = float("nan")
            pretrain_best_epoch = 0
            logger.log("[Pretrain] skipped and no checkpoint loaded; fine-tuning starts from random initialization")
        else:
            logger.log("========== Stage 1: Source-city pretraining ==========")
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
            best_val = float("inf")
            best_epoch = 0
            patience = 0
            for epoch in range(1, args.pretrain_epochs + 1):
                train_stats, train_count = run_loader_epoch(model, data["loaders"]["source_train"], optimizer, device, True, args.pretrain_max_batches, args.huber_delta)
                val_stats, val_count = run_loader_epoch(model, data["loaders"]["source_val"], None, device, False, args.val_max_batches, args.huber_delta)
                logger.log(_epoch_log("Pretrain", epoch, args.pretrain_epochs, train_stats, train_count, val_stats, val_count))
                history_rows.append({
                    "stage": "pretrain",
                    "epoch": epoch,
                    "train_total_loss": train_stats["total_loss"],
                    "train_prediction_loss": train_stats["prediction_loss"],
                    "validation_total_loss": val_stats["total_loss"],
                    "validation_prediction_loss": val_stats["prediction_loss"],
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "is_best": False,
                })
                val_loss = val_stats["total_loss"]
                if val_loss < best_val - 1e-8:
                    best_val = val_loss
                    best_epoch = epoch
                    patience = 0
                    history_rows[-1]["is_best"] = True
                    torch.save({
                        "model_state_dict": model.state_dict(),
                        "args": vars(args),
                        "model": model_name,
                        "model_origin": origin,
                        "features": data["features"],
                        "pollutants": data["pollutants"],
                        "source_cities": data["source_cities"],
                        "target_city": args.target_city,
                        "best_val_loss": best_val,
                        "best_epoch": best_epoch,
                    }, pretrain_path)
                else:
                    patience += 1
                    if patience >= args.early_stop_patience:
                        logger.log(f"[Pretrain EarlyStop] epoch={epoch}, best_epoch={best_epoch}, best_val_loss={best_val:.6f}")
                        break
            checkpoint = torch_load_compat(pretrain_path, map_location=device)
            model.load_state_dict(checkpoint["model_state_dict"])
            pretrain_best_val = float(checkpoint.get("best_val_loss", best_val))
            pretrain_best_epoch = int(checkpoint.get("best_epoch", best_epoch))
            logger.log(f"[Pretrain] loaded best checkpoint={pretrain_path}")

        logger.log("========== Stage 2: Beijing fine-tuning ==========")
        finetune_params = configure_finetune_parameters(model, args.finetune_trainable, logger)
        optimizer = torch.optim.AdamW(finetune_params, lr=args.ft_learning_rate, weight_decay=args.weight_decay)
        finetune_path = run_dir / "finetune_best_model.pth"
        best_val = float("inf")
        best_epoch = 0
        patience = 0
        for epoch in range(1, args.finetune_epochs + 1):
            train_stats, train_count = run_loader_epoch(model, data["loaders"]["target_train"], optimizer, device, True, args.finetune_max_batches, args.huber_delta)
            val_stats, val_count = run_loader_epoch(model, data["loaders"]["target_val"], None, device, False, args.val_max_batches, args.huber_delta)
            logger.log(_epoch_log("Finetune", epoch, args.finetune_epochs, train_stats, train_count, val_stats, val_count))
            history_rows.append({
                "stage": "finetune",
                "epoch": epoch,
                "train_total_loss": train_stats["total_loss"],
                "train_prediction_loss": train_stats["prediction_loss"],
                "validation_total_loss": val_stats["total_loss"],
                "validation_prediction_loss": val_stats["prediction_loss"],
                "learning_rate": optimizer.param_groups[0]["lr"],
                "is_best": False,
            })
            val_loss = val_stats["total_loss"]
            if val_loss < best_val - 1e-8:
                best_val = val_loss
                best_epoch = epoch
                patience = 0
                history_rows[-1]["is_best"] = True
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "args": vars(args),
                    "model": model_name,
                    "model_origin": origin,
                    "features": data["features"],
                    "pollutants": data["pollutants"],
                    "source_cities": data["source_cities"],
                    "source_city_id_map": data["source_city_id_map"],
                    "target_city": args.target_city,
                    "pretrain_best_val_loss": pretrain_best_val,
                    "pretrain_best_epoch": pretrain_best_epoch,
                    "best_val_loss": best_val,
                    "best_epoch": best_epoch,
                    "target_scaler_mean": data["target_bundle"]["train"].scaler.mean,
                    "target_scaler_std": data["target_bundle"]["train"].scaler.std,
                }, finetune_path)
            else:
                patience += 1
                if patience >= args.early_stop_patience:
                    logger.log(f"[Finetune EarlyStop] epoch={epoch}, best_epoch={best_epoch}, best_val_loss={best_val:.6f}")
                    break

        checkpoint = torch_load_compat(finetune_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        prediction_pack = collect_prediction_arrays(
            model,
            data["loaders"]["target_test"],
            device,
            data["target_bundle"]["train"].scaler,
            data["pollutants"],
            max_batches=args.test_max_batches,
        )
        prediction_nthv = np.transpose(prediction_pack["prediction"], (0, 1, 3, 2))
        target_nthv = np.transpose(prediction_pack["target"], (0, 1, 3, 2))
        target_mask_nthv = np.transpose(prediction_pack["target_mask"], (0, 1, 3, 2))
        metrics = compute_pollutant_metrics(prediction_nthv, target_nthv, target_mask_nthv).to_dict(orient="records")
        np.savez_compressed(
            run_dir / "predictions.npz",
            prediction=prediction_nthv,
            target=target_nthv,
            target_mask=target_mask_nthv,
            station_mask=prediction_pack["station_mask"],
            station_order=np.asarray(data["target_bundle"]["station_order"], dtype=object),
            timestamps_future=prediction_pack["timestamps_future"],
        )

        integrity_after = check_official_integrity(integrity_models)
        log_integrity_rows(integrity_after, logger, prefix="[Official Integrity After]")

        run_info = {
            "run_tag": args.run_tag,
            "model": model_name,
            "model_status": MODEL_STATUSES.get(model_name, "unknown"),
            "official_source_file": origin.get("official_source_file"),
            "source_cities": ",".join(data["source_cities"]),
            "target_city": args.target_city,
            "target_norm_strategy": args.target_norm_strategy,
            "finetune_trainable": args.finetune_trainable,
            "single_city_only": args.single_city_only,
            "pretrain_best_epoch": pretrain_best_epoch,
            "pretrain_best_val_loss": pretrain_best_val,
            "finetune_best_epoch": best_epoch,
            "finetune_best_val_loss": best_val,
            "train_months": data["target_bundle"]["split_labels"]["train"],
            "val_months": data["target_bundle"]["split_labels"]["val"],
            "test_months": data["target_bundle"]["split_labels"]["test"],
            "lag": args.lag,
            "pre_len": args.pre_len,
            "label_len": args.label_len,
            "loss": f"unified_huber_delta_{args.huber_delta}_plus_official_aux",
            "params": total_params,
        }
        summary_path = run_dir / "aligned_summary.csv"
        write_metrics(summary_path, run_info, metrics)
        if history_rows:
            keys = sorted({key for row in history_rows for key in row})
            with (run_dir / "train_history.csv").open("w", newline="", encoding="utf-8-sig") as handle:
                writer = csv.DictWriter(handle, fieldnames=keys)
                writer.writeheader()
                writer.writerows(history_rows)
        metadata = {
            **run_info,
            "canonical_protocol": "canonical_mainmodel",
            "canonical_protocol_file_hashes": validate_protocol_hash(),
            "seed": args.seed,
            "source_global_scaler": {
                "mean": data["target_bundle"]["train"].scaler.mean.tolist(),
                "std": data["target_bundle"]["train"].scaler.std.tolist(),
            },
            "is_smoke_run": any(int(getattr(args, key, 0) or 0) > 0 for key in ("pretrain_max_batches", "finetune_max_batches", "val_max_batches", "test_max_batches")),
        }
        (run_dir / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        save_runtime_protocol_evidence(
            run_dir / "runtime_protocol_evidence.json",
            model=model_name,
            raw={**data["source_bundles"], args.target_city: data["target_bundle"]},
            scaler_fit_called=False,
            private_split_logic_called=False,
        )
        write_metric_artifacts(
            run_dir,
            prediction_nthv,
            target_nthv,
            target_mask_nthv,
            aligned_summary_path=summary_path,
        )
        write_checkpoint_info(
            run_dir,
            {
                "pretrain_best_model": pretrain_path,
                "finetune_best_model": finetune_path,
            },
        )
        write_checkpoint_reload_report(
            run_dir,
            checkpoint_path=finetune_path,
            loaded_before_test=True,
            details={"verification_scope": "finetune_best_model_loaded_before_test_collect_prediction_arrays"},
        )
        (run_dir / "tensor_shape_trace.json").write_text(json.dumps({
            "raw_input_shape": "[B,N,13,24]",
            "model_input_shape": "[B,N,13,24]",
            "time_dim_position": "last in aligned adapter input",
            "node_dim_position": 1,
            "input_feature_dim_position": 2,
            "output_pollutant_dim_position": "last in saved predictions [B,N,24,4]",
            "saved_prediction_shape": list(prediction_nthv.shape),
            "reshape_permute_process": "adapter output [B,N,4,24] -> saved/evaluated [B,N,24,4]",
        }, ensure_ascii=False, indent=2), encoding="utf-8")

        logger.log("[Test Metrics]")
        for row in metrics:
            logger.log(f"{row['pollutant']}: MAE={row['MAE']:.4f}, RMSE={row['RMSE']:.4f}, MAPE={row['MAPE']:.2f}%, R2={row['R2']:.4f}")
        logger.log(f"[Saved] pretrain_best_model={pretrain_path}")
        logger.log(f"[Saved] finetune_best_model={finetune_path}")
        logger.log(f"[Saved] summary={summary_path}")
        return summary_path
    finally:
        logger.close()


def main():
    args = parse_args()
    args.models = "timefilter"
    outputs = []
    for model_name in selected_models(args.models):
        try:
            result = train_one_model(args, model_name)
            if result is not None:
                outputs.append(result)
        except Exception as exc:
            print(f"[Failed:{model_name}] {exc}", flush=True)
            raise
    if outputs:
        print("[Done] summaries:", flush=True)
        for path in outputs:
            print(path, flush=True)


if __name__ == "__main__":
    main()
