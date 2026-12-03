import argparse
import csv
import importlib.util
import json
import math
import random
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F



def _repo_root() -> "Path":
    """Locate the repository root (the folder that contains repo_paths.py)."""
    _here = Path(__file__).resolve()
    for _cand in _here.parents:
        if (_cand / "repo_paths.py").is_file():
            return _cand
    raise RuntimeError("repository root not found above %s" % _here)


PROJECT_ROOT = _repo_root()


DATA_ROOT = PROJECT_ROOT
ALIGNED_DIR = PROJECT_ROOT / "framework" / "aligned_baselines"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(ALIGNED_DIR) not in sys.path:
    sys.path.insert(0, str(ALIGNED_DIR))

if "haversine" not in sys.modules:
    hv = types.ModuleType("haversine")

    class Unit:
        KILOMETERS = "km"

    def haversine(point_a, point_b, unit=None):
        lat1, lon1 = map(math.radians, point_a)
        lat2, lon2 = map(math.radians, point_b)
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = math.sin(dlat / 2.0) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2.0) ** 2
        return 6371.0088 * 2.0 * math.asin(min(1.0, math.sqrt(a)))

    hv.haversine = haversine
    hv.Unit = Unit
    sys.modules["haversine"] = hv

if "torch_geometric" not in sys.modules:
    tg = types.ModuleType("torch_geometric")
    tgu = types.ModuleType("torch_geometric.utils")

    def dense_to_sparse(tensor):
        idx = torch.nonzero(tensor, as_tuple=False).t().contiguous()
        val = tensor[idx[0], idx[1]]
        return idx, val

    tgu.dense_to_sparse = dense_to_sparse
    tg.utils = tgu
    sys.modules["torch_geometric"] = tg
    sys.modules["torch_geometric.utils"] = tgu

from common_protocol import (  # noqa: E402
    build_city_data,
    build_source_global_scaler,
    compute_padding_shape,
    inverse_pollutants,
    make_loader,
    set_seed,
    unpack_batch,
)


FEATURES = [
    "PM2.5",
    "PM10",
    "O3",
    "NO2",
    "Pressure",
    "Temperature",
    "Humidity",
    "Wind_dir",
    "Wind_speed",
    "era5_tp_mm",
    "era5_rh",
    "era5_u10",
    "era5_v10",
]
POLLUTANTS = ["PM2.5", "PM10", "O3", "NO2"]


class CsvLogger:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.rows = []

    def append(self, **row):
        self.rows.append(row)

    def flush(self):
        if not self.rows:
            return
        keys = list(self.rows[0].keys())
        with self.path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(self.rows)


def load_adapter_class(adapter_file, class_name):
    adapter_file = Path(adapter_file).resolve()
    spec = importlib.util.spec_from_file_location(adapter_file.stem, adapter_file)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return getattr(module, class_name)


def masked_loss(pred, target, mask, loss_name, station_weight=None):
    valid = mask.view(mask.shape[0], mask.shape[1], 1, 1)
    if station_weight is not None:
        valid = valid * station_weight.view(station_weight.shape[0], station_weight.shape[1], 1, 1)
    if loss_name == "mse":
        raw = F.mse_loss(pred, target, reduction="none")
    elif loss_name == "mae":
        raw = F.l1_loss(pred, target, reduction="none")
    else:
        raw = F.huber_loss(pred, target, delta=0.5, reduction="none")
    denom = valid.sum().clamp_min(1.0) * target.shape[2] * target.shape[3]
    return (raw * valid).sum() / (denom + 1e-8)


def batch_prediction(model, batch, device, pollutant_index):
    x, y, future_x, mask, adj_mx, edge_index, edge_attr, edge_mask, hist_mark, dec_mark, dec_x, _ = unpack_batch(batch, device)
    pred = model(
        x=x,
        future_x=future_x,
        mask=mask,
        adj_mx=adj_mx,
        edge_index=edge_index,
        edge_attr=edge_attr,
        edge_mask=edge_mask,
        hist_time=hist_mark,
        pollutant_index=pollutant_index,
    )
    target = y[:, :, pollutant_index:pollutant_index + 1, :]
    return pred, target, mask


def run_epoch(
    model,
    loader,
    optimizer,
    device,
    pollutant_index,
    loss_name,
    max_batches=0,
    stage="train",
    pollutant_name="",
    city_name="",
    print_every=0,
):
    model.train()
    total = 0.0
    count = 0
    total_batches = len(loader)
    if max_batches:
        total_batches = min(total_batches, max_batches)
    for batch_idx, batch in enumerate(loader):
        if max_batches and batch_idx >= max_batches:
            break
        optimizer.zero_grad(set_to_none=True)
        pred, target, mask = batch_prediction(model, batch, device, pollutant_index)
        station_weight = None
        transfer_reg = pred.new_tensor(0.0)
        if hasattr(model, "station_weights") or hasattr(model, "transfer_regularization"):
            x, _, _, _, adj_mx, _, _, _, _, _, _, _ = unpack_batch(batch, device)
            if hasattr(model, "station_weights"):
                station_weight = model.station_weights(x=x, mask=mask, adj_mx=adj_mx, stage=stage)
            if hasattr(model, "transfer_regularization"):
                transfer_reg = model.transfer_regularization(x=x, mask=mask, adj_mx=adj_mx, stage=stage)
        loss = masked_loss(pred, target, mask, loss_name, station_weight=station_weight) + transfer_reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        total += float(loss.detach().cpu())
        count += 1
        if print_every and (count == 1 or count % print_every == 0 or count == total_batches):
            label = " ".join(x for x in [pollutant_name, stage, city_name] if x)
            print(
                f"[batch] {label} {count}/{total_batches} "
                f"loss={float(loss.detach().cpu()):.6f} avg_loss={total / max(count, 1):.6f}",
                flush=True,
            )
    return total / max(count, 1)


def run_meta_source_epoch(
    model,
    source_loaders,
    optimizer,
    device,
    pollutant_index,
    loss_name,
    max_batches=0,
    pollutant_name="",
    print_every=0,
):
    """Use each source city as an official MetaST-style task.

    A city contributes a support batch and a query batch to each update. The
    adapter keeps the official STDN forward and the source/target lifecycle;
    this task organization avoids collapsing all source cities into one
    ordinary pooled forecasting loop.
    """
    model.train()
    iterators = {city: iter(loader) for city, loader in source_loaders.items()}
    max_steps = max((len(loader) for loader in source_loaders.values()), default=0)
    if max_batches:
        max_steps = min(max_steps, max_batches)
    total = 0.0
    count = 0
    for step in range(max_steps):
        for city, loader in source_loaders.items():
            try:
                support = next(iterators[city])
            except StopIteration:
                iterators[city] = iter(loader)
                support = next(iterators[city])
            try:
                query = next(iterators[city])
            except StopIteration:
                iterators[city] = iter(loader)
                query = next(iterators[city])
            model.zero_grad(set_to_none=True)
            sp, st, sm = batch_prediction(model, support, device, pollutant_index)
            support_loss = masked_loss(sp, st, sm, loss_name)
            support_value = float(support_loss.detach().cpu())
            # Backpropagate support and query sequentially. Keeping both
            # autoregressive 24-step LSTM graphs alive at batch=128 doubles
            # the peak memory and can exceed a 12GB GPU.
            (0.5 * support_loss).backward()
            del sp, st, sm, support_loss
            qp, qt, qm = batch_prediction(model, query, device, pollutant_index)
            query_loss = masked_loss(qp, qt, qm, loss_name)
            query_loss.backward()
            loss = query_loss.detach()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            count += 1
            total += float(loss.detach().cpu())
            if print_every and (count == 1 or count % print_every == 0):
                print(
                    f"[meta-batch] {pollutant_name} source city={city} "
                    f"step={count} support={support_value:.6f} "
                    f"query={float(query_loss.detach().cpu()):.6f} total={float(loss.detach().cpu()):.6f}",
                    flush=True,
                )
    return total / max(count, 1)


@torch.no_grad()
def eval_loss(model, loader, device, pollutant_index, loss_name, max_batches=0):
    model.eval()
    total = 0.0
    count = 0
    for batch_idx, batch in enumerate(loader):
        if max_batches and batch_idx >= max_batches:
            break
        pred, target, mask = batch_prediction(model, batch, device, pollutant_index)
        total += float(masked_loss(pred, target, mask, loss_name).detach().cpu())
        count += 1
    return total / max(count, 1)


@torch.no_grad()
def collect_model_prediction(model, loader, device, scaler, pollutant_index, max_batches=0):
    model.eval()
    preds = []
    targets = []
    masks = []
    for batch_idx, batch in enumerate(loader):
        if max_batches and batch_idx >= max_batches:
            break
        pred, target, mask = batch_prediction(model, batch, device, pollutant_index)
        mean = torch.tensor(scaler.mean[pollutant_index:pollutant_index + 1], dtype=torch.float32, device=device).view(1, 1, 1, 1)
        std = torch.tensor(scaler.std[pollutant_index:pollutant_index + 1], dtype=torch.float32, device=device).view(1, 1, 1, 1)
        preds.append((pred * std + mean).cpu().numpy())
        targets.append((target * std + mean).cpu().numpy())
        masks.append(mask.cpu().numpy())
    return np.concatenate(preds, axis=0), np.concatenate(targets, axis=0), np.concatenate(masks, axis=0)


@torch.no_grad()
def eval_metrics(model, loader, device, scaler, pollutant_index, max_batches=0):
    pred, target, mask = collect_model_prediction(model, loader, device, scaler, pollutant_index, max_batches)
    valid = np.broadcast_to(mask[:, :, None, None] > 0, target.shape).copy()
    valid &= np.isfinite(pred) & np.isfinite(target)
    y_pred = pred[valid]
    y_true = target[valid]
    err = y_pred - y_true
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "R2": float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else float("nan"),
    }


def metric_rows(pred_by_pollutant, target_by_pollutant, mask):
    rows = []
    pred_all = np.concatenate(pred_by_pollutant, axis=2)
    target_all = np.concatenate(target_by_pollutant, axis=2)
    valid_station = mask > 0
    for idx, name in enumerate(POLLUTANTS):
        valid = np.broadcast_to(valid_station[:, :, None], target_all[:, :, idx, :].shape).copy()
        valid &= np.isfinite(pred_all[:, :, idx, :]) & np.isfinite(target_all[:, :, idx, :])
        y_pred = pred_all[:, :, idx, :][valid]
        y_true = target_all[:, :, idx, :][valid]
        err = y_pred - y_true
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
        rows.append({
            "pollutant": name,
            "MAE": float(np.mean(np.abs(err))),
            "RMSE": float(np.sqrt(np.mean(err ** 2))),
            "MAPE": float(np.mean(np.abs(err) / np.maximum(np.abs(y_true), 1e-6)) * 100.0),
            "R2": float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else float("nan"),
        })
    valid_all = np.broadcast_to(valid_station[:, :, None, None], target_all.shape).copy()
    valid_all &= np.isfinite(pred_all) & np.isfinite(target_all)
    err_all = pred_all[valid_all] - target_all[valid_all]
    true_all = target_all[valid_all]
    ss_res = float(np.sum(err_all ** 2))
    ss_tot = float(np.sum((true_all - np.mean(true_all)) ** 2))
    rows.append({
        "pollutant": "AVG",
        "MAE": float(np.mean(np.abs(err_all))),
        "RMSE": float(np.sqrt(np.mean(err_all ** 2))),
        "MAPE": float(np.mean(np.abs(err_all) / np.maximum(np.abs(true_all), 1e-6)) * 100.0),
        "R2": float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else float("nan"),
    })
    return rows, pred_all, target_all


def write_aligned_summary(path, run_info, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(run_info.keys()) + ["pollutant", "MAE", "RMSE", "MAPE", "R2"]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({**run_info, **row})


def build_loaders(args):
    class SplitArgs:
        pass
    split_args = SplitArgs()
    split_args.target_city = args.target_city
    split_args.lag = args.lag
    split_args.pre_len = args.pre_len
    split_args.label_len = args.label_len
    split_args.dist_threshold = args.dist_threshold

    scaler = build_source_global_scaler([])
    source = {}
    for city in args.source_cities.split(","):
        city = city.strip()
        source[city] = build_city_data(DATA_ROOT, city, split_args, FEATURES, len(POLLUTANTS), scaler=scaler)
    target = build_city_data(DATA_ROOT, args.target_city, split_args, FEATURES, len(POLLUTANTS), scaler=scaler)
    max_nodes, max_edges = compute_padding_shape([*source.values(), target])
    source_loaders = {
        city: make_loader(bundle["train"], args.batch_size, True, fixed_nodes=max_nodes, fixed_edges=max_edges)
        for city, bundle in source.items()
    }
    source_val_loaders = {
        city: make_loader(bundle["val"], args.batch_size, False, fixed_nodes=max_nodes, fixed_edges=max_edges)
        for city, bundle in source.items()
    }
    target_train = make_loader(target["train"], args.batch_size, True, fixed_nodes=max_nodes, fixed_edges=max_edges)
    target_val = make_loader(target["val"], args.batch_size, False, fixed_nodes=max_nodes, fixed_edges=max_edges)
    target_test = make_loader(target["test"], args.batch_size, False, fixed_nodes=max_nodes, fixed_edges=max_edges)
    return source, target, source_loaders, source_val_loaders, target_train, target_val, target_test, max_nodes, max_edges, scaler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter-file", required=True)
    parser.add_argument("--adapter-class", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--display-name", required=True)
    parser.add_argument("--run-tag", default="")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--source-cities", default="宜宾,伦敦,武汉")
    parser.add_argument("--target-city", default="北京")
    parser.add_argument("--lag", type=int, default=24)
    parser.add_argument("--pre-len", type=int, default=24)
    parser.add_argument("--label-len", type=int, default=12)
    parser.add_argument("--dist-threshold", type=float, default=500.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--pretrain-epochs", type=int, default=50)
    parser.add_argument("--finetune-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--min-delta", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--loss", choices=["huber", "mae", "mse"], default="huber")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--print-every", type=int, default=20)
    parser.add_argument("--crosstres-topk", type=int, default=8)
    parser.add_argument("--crosstres-transfer-loss-weight", type=float, default=0.02)
    parser.add_argument("--crosstres-mmd-weight", type=float, default=2.0)
    parser.add_argument("--crosstres-edge-weight", type=float, default=2.0)
    args = parser.parse_args()

    set_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.smoke:
        args.pretrain_epochs = min(args.pretrain_epochs, 1)
        args.finetune_epochs = min(args.finetune_epochs, 1)
        args.max_batches = args.max_batches or 2

    adapter_cls = load_adapter_class(args.adapter_file, args.adapter_class)
    if getattr(adapter_cls, "disable_cudnn", False) and torch.cuda.is_available():
        torch.backends.cudnn.enabled = False
        print(f"[{args.display_name}] cuDNN disabled for LSTM compatibility; backbone unchanged", flush=True)
    run_tag = args.run_tag or f"{args.model_name.upper()}_FAIR_SEED{args.seed}"
    out_dir = Path(args.output_dir) / run_tag / args.model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    train_log = CsvLogger(out_dir / "train_history.csv")

    source, target, source_loaders, source_val_loaders, target_train, target_val, target_test, max_nodes, max_edges, scaler = build_loaders(args)

    pred_chunks = []
    target_chunks = []
    mask_ref = None
    checkpoint_info = {}
    adapter_evidence = {}
    for p_idx, pollutant in enumerate(POLLUTANTS):
        model = adapter_cls(num_nodes=max_nodes, lag=args.lag, pre_len=args.pre_len, pollutant_index=p_idx, device=device).to(device)
        if hasattr(model, "configure_transfer_graphs"):
            model.configure_transfer_graphs(source, target, device, args)
        if hasattr(model, "official_source_hashes"):
            adapter_evidence["official_source_hashes"] = model.official_source_hashes
        if hasattr(model, "protocol_flags"):
            adapter_evidence["protocol_flags"] = model.protocol_flags
        adapter_evidence["supports_crosstres_transfer"] = bool(getattr(model, "supports_crosstres_transfer", False))
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        best_source = float("inf")
        source_wait = 0
        source_best_epoch = 0
        best_source_path = out_dir / f"source_best_{pollutant.replace('.', '')}.pth"
        for epoch in range(1, args.pretrain_epochs + 1):
            losses = []
            if getattr(model, "supports_official_maml", False):
                print(f"[{args.display_name}] {pollutant} source meta-task epoch {epoch} start", flush=True)
                losses.append(run_meta_source_epoch(model, source_loaders, optimizer, device, p_idx, args.loss, args.max_batches, pollutant, args.print_every))
            else:
                for city, loader in source_loaders.items():
                    print(f"[{args.display_name}] {pollutant} pretrain city={city} start", flush=True)
                    losses.append(
                        run_epoch(
                            model,
                            loader,
                            optimizer,
                            device,
                            p_idx,
                            args.loss,
                            args.max_batches,
                            stage="source_pretrain",
                            pollutant_name=pollutant,
                            city_name=city,
                            print_every=args.print_every,
                        )
                    )
            val_losses = [
                eval_loss(model, loader, device, p_idx, args.loss, args.max_batches)
                for loader in source_val_loaders.values()
            ]
            val = float(np.mean(val_losses))
            source_metric_rows = [
                eval_metrics(model, loader, device, scaler, p_idx, args.max_batches)
                for loader in source_val_loaders.values()
            ]
            val_mae = float(np.mean([row["MAE"] for row in source_metric_rows]))
            val_rmse = float(np.mean([row["RMSE"] for row in source_metric_rows]))
            val_r2 = float(np.mean([row["R2"] for row in source_metric_rows]))
            improved = val < best_source - args.min_delta
            if improved:
                best_source = val
                source_wait = 0
                source_best_epoch = epoch
                torch.save(model.state_dict(), best_source_path)
            else:
                source_wait += 1
            train_log.append(
                stage="pretrain",
                pollutant=pollutant,
                epoch=epoch,
                train_loss=float(np.mean(losses)),
                val_loss=val,
                val_MAE=val_mae,
                val_RMSE=val_rmse,
                val_R2=val_r2,
                best_val_loss=best_source,
                best_epoch=source_best_epoch,
                early_stop_wait=source_wait,
                early_stopped=source_wait >= args.patience,
            )
            print(
                f"[{args.display_name}] {pollutant} pretrain epoch {epoch}/{args.pretrain_epochs} "
                f"train_loss={float(np.mean(losses)):.6f} val_loss={val:.6f} "
                f"val_MAE={val_mae:.4f} val_RMSE={val_rmse:.4f} val_R2={val_r2:.4f} "
                f"best={best_source:.6f}@{source_best_epoch} wait={source_wait}/{args.patience}",
                flush=True,
            )
            if source_wait >= args.patience:
                break
        if best_source_path.exists():
            model.load_state_dict(torch.load(best_source_path, map_location=device))

        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        best_target = float("inf")
        target_wait = 0
        target_best_epoch = 0
        best_target_path = out_dir / f"target_best_{pollutant.replace('.', '')}.pth"
        for epoch in range(1, args.finetune_epochs + 1):
            train_loss = run_epoch(
                model,
                target_train,
                optimizer,
                device,
                p_idx,
                args.loss,
                args.max_batches,
                stage="target_finetune",
                pollutant_name=pollutant,
                city_name=args.target_city,
                print_every=args.print_every,
            )
            val = eval_loss(model, target_val, device, p_idx, args.loss, args.max_batches)
            val_metrics = eval_metrics(model, target_val, device, scaler, p_idx, args.max_batches)
            val_mae = val_metrics["MAE"]
            val_rmse = val_metrics["RMSE"]
            val_r2 = val_metrics["R2"]
            improved = val < best_target - args.min_delta
            if improved:
                best_target = val
                target_wait = 0
                target_best_epoch = epoch
                torch.save(model.state_dict(), best_target_path)
            else:
                target_wait += 1
            train_log.append(
                stage="finetune",
                pollutant=pollutant,
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val,
                val_MAE=val_mae,
                val_RMSE=val_rmse,
                val_R2=val_r2,
                best_val_loss=best_target,
                best_epoch=target_best_epoch,
                early_stop_wait=target_wait,
                early_stopped=target_wait >= args.patience,
            )
            print(
                f"[{args.display_name}] {pollutant} finetune epoch {epoch}/{args.finetune_epochs} "
                f"train_loss={train_loss:.6f} val_loss={val:.6f} "
                f"val_MAE={val_mae:.4f} val_RMSE={val_rmse:.4f} val_R2={val_r2:.4f} "
                f"best={best_target:.6f}@{target_best_epoch} wait={target_wait}/{args.patience}",
                flush=True,
            )
            if target_wait >= args.patience:
                break
        if best_target_path.exists():
            model.load_state_dict(torch.load(best_target_path, map_location=device))

        pred, truth, mask = collect_model_prediction(model, target_test, device, scaler, p_idx, args.max_batches)
        pred_chunks.append(pred)
        target_chunks.append(truth)
        mask_ref = mask
        checkpoint_info[pollutant] = {
            "source_best": str(best_source_path.relative_to(out_dir)),
            "target_best": str(best_target_path.relative_to(out_dir)),
            "source_best_val_loss": best_source,
            "target_best_val_loss": best_target,
            "source_best_epoch": source_best_epoch,
            "target_best_epoch": target_best_epoch,
        }

    rows, pred_all, target_all = metric_rows(pred_chunks, target_chunks, mask_ref)
    run_info = {
        "run_tag": run_tag,
        "model": args.model_name,
        "display_name": args.display_name,
        "source_cities": args.source_cities,
        "target_city": args.target_city,
        "target_norm_strategy": "source_global",
        "train_months": target["split_labels"]["train"],
        "val_months": target["split_labels"]["val"],
        "test_months": target["split_labels"]["test"],
        "lag": args.lag,
        "pre_len": args.pre_len,
        "loss": args.loss,
        "params": sum(p.numel() for p in model.parameters()),
    }
    write_aligned_summary(out_dir / "aligned_summary.csv", run_info, rows)
    np.savez_compressed(out_dir / "predictions.npz", prediction=pred_all, target=target_all, station_mask=mask_ref)
    train_log.flush()
    with (out_dir / "runtime_protocol_evidence.json").open("w", encoding="utf-8") as f:
        json.dump({
            "canonical_protocol": "canonical_mainmodel",
            "input_features": FEATURES,
            "target_pollutants": POLLUTANTS,
            "pollutant_wise_training": True,
            "source_pretrain_then_target_finetune": True,
            "source_city_task_support_query_updates": bool(getattr(model, "supports_official_maml", False)),
            "early_stopping": {
                "enabled": True,
                "patience": args.patience,
                "min_delta": args.min_delta,
                "monitor": "validation_loss",
                "scope": "separate pretrain and finetune stages for each pollutant",
            },
            "max_nodes": max_nodes,
            "max_edges": max_edges,
            "checkpoints": checkpoint_info,
            "adapter_evidence": adapter_evidence,
            "crosstres_transfer": {
                "enabled": bool(adapter_evidence.get("supports_crosstres_transfer", False)),
                "official_stnet_nobn": True,
                "official_mvgat_fusion_scoring_mmd_edge_discriminator": bool(
                    adapter_evidence.get("supports_crosstres_transfer", False)
                ),
                "source_region_weighted_loss": bool(adapter_evidence.get("supports_crosstres_transfer", False)),
                "topk": args.crosstres_topk,
                "transfer_loss_weight": args.crosstres_transfer_loss_weight,
                "mmd_weight": args.crosstres_mmd_weight,
                "edge_weight": args.crosstres_edge_weight,
            },
            "smoke": bool(args.smoke),
        }, f, ensure_ascii=False, indent=2)
    print(out_dir / "aligned_summary.csv")


if __name__ == "__main__":
    main()
