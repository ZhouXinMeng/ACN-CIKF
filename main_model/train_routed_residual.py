import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset
import torch.nn.functional as F

from dataset_clean import BeijingOnlyDataset, StandardScaler, build_calendar_month_split_indices, load_beijing_tensor
from get_adjacency_matrix import get_adjacency_matrix
from model_clean import CleanSTVFModel


def parse_bool(value):
    if isinstance(value, bool):
        return value
    value = str(value).strip().lower()
    if value in {"1", "true", "yes", "y"}:
        return True
    if value in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class Logger:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("w", encoding="utf-8")

    def log(self, message):
        print(message, flush=True)
        self.file.write(str(message) + "\n")
        self.file.flush()

    def close(self):
        self.file.close()


class CityTaggedDataset(Dataset):
    def __init__(self, base_dataset, city_id):
        self.base_dataset = base_dataset
        self.city_id = int(city_id)
        self.scaler = getattr(base_dataset, "scaler", None)

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        return (*self.base_dataset[idx], torch.tensor(self.city_id, dtype=torch.long))


def attach_city_id(bundle, city_id):
    tagged = dict(bundle)
    for split in ("train", "val", "test"):
        tagged[split] = CityTaggedDataset(bundle[split], city_id)
    return tagged


def find_city_files(root, city_name):
    city_dir = Path(root) / "data" / city_name
    if not city_dir.exists():
        raise FileNotFoundError(f"Missing city data directory: {city_dir}")

    excel_files = [p for p in city_dir.glob("*.xlsx") if not p.name.startswith("~$")]
    excel_files += [p for p in city_dir.glob("*.xls") if not p.name.startswith("~$")]
    data_candidates = sorted([p for p in excel_files if "timeseries" in p.name.lower()])
    if not data_candidates:
        data_candidates = sorted([p for p in excel_files if "数据" in p.name])
    station_candidates = sorted([p for p in excel_files if p.name == "站点信息.xlsx"])
    if not station_candidates:
        station_candidates = sorted([p for p in excel_files if "站点" in p.name or "station" in p.name.lower()])

    if not data_candidates:
        raise FileNotFoundError(f"No city timeseries file found under {city_dir}")
    if not station_candidates:
        raise FileNotFoundError(f"No station file found under {city_dir}")
    return data_candidates[0], station_candidates[0]


def build_graph_data(station_file, dist_threshold, graph_mode="knn", knn_k=3):
    adj_mx, edge_index, edge_attr, _ = get_adjacency_matrix(
        station_file,
        None,
        dist_threshold,
        graph_mode=graph_mode,
        knn_k=knn_k,
    )
    edge_mask = np.ones(edge_index.shape[1], dtype=np.float32)
    num_nodes = int(adj_mx.shape[0])
    degrees = (adj_mx > 0).sum(axis=1)
    graph_stats = {
        "mode": str(graph_mode),
        "knn_k": int(knn_k) if str(graph_mode).lower() in {"knn", "k-nn", "knn3", "3nn", "nearest"} else None,
        "dist_threshold": float(dist_threshold) if str(graph_mode).lower() == "threshold" else None,
        "nodes": num_nodes,
        "edges": int(np.count_nonzero(adj_mx) // 2),
        "mean_degree": float(degrees.mean()) if num_nodes else 0.0,
    }
    return {
        "adj_mx": torch.tensor(adj_mx, dtype=torch.float32),
        "edge_index": torch.tensor(edge_index, dtype=torch.long),
        "edge_attr": torch.tensor(edge_attr, dtype=torch.float32),
        "edge_mask": torch.tensor(edge_mask, dtype=torch.float32),
        "graph_stats": graph_stats,
    }


def masked_huber(pred, target, mask, pollutant_weights=None, delta=0.5):
    valid = mask.view(mask.shape[0], mask.shape[1], 1, 1)
    raw = F.huber_loss(pred, target, delta=float(delta), reduction="none")
    loss_weights = valid
    if pollutant_weights is not None:
        pollutant_weights = pollutant_weights.to(pred.device).view(pred.shape[0], 1, target.shape[2], 1)
        loss_weights = loss_weights * pollutant_weights
        denom = loss_weights.sum().clamp_min(1.0) * target.shape[3]
    else:
        denom = valid.sum().clamp_min(1.0) * target.shape[2] * target.shape[3]
    return (raw * loss_weights).sum() / (denom + 1e-8)


def pollutant_mse(pred, target, mask, pollutant_idx):
    valid = mask.view(mask.shape[0], mask.shape[1], 1)
    err = (pred[:, :, pollutant_idx, :] - target[:, :, pollutant_idx, :]) ** 2 * valid
    denom = valid.sum().clamp_min(1.0) * target.shape[-1]
    return err.sum() / denom


def stage_enabled(stage, is_pretrain):
    stage = str(stage).lower()
    if stage == "all":
        return True
    if stage == "none":
        return False
    if stage == "pretrain" and is_pretrain:
        return True
    if stage == "finetune" and (not is_pretrain):
        return True
    return False


def source_route_loss_weights(model, city_ids, device, var_dim, use_source_route_weights):
    if not use_source_route_weights or city_ids is None or not hasattr(model, "get_source_route_weights"):
        return None
    route_weights = model.get_source_route_weights()
    if route_weights is None:
        return None
    route_weights = route_weights.to(device)
    if route_weights.ndim == 3:
        route_weights = route_weights.mean(dim=-1)
    if route_weights.ndim != 2:
        raise ValueError("source route weights must have shape [num_cities, var_dim] or [num_cities, var_dim, channels]")
    if route_weights.shape[1] != var_dim:
        raise ValueError(f"source route weights var_dim mismatch: {route_weights.shape[1]} vs {var_dim}")

    city_ids = city_ids.view(-1).long().to(device).clamp(min=0, max=route_weights.shape[0] - 1)
    weights = route_weights.index_select(0, city_ids).clamp_min(0.0)
    fallback = torch.ones_like(weights)
    row_sums = weights.sum(dim=1, keepdim=True)
    return torch.where(row_sums > 1e-8, weights, fallback)


def make_uniform_route_weights(num_cities, var_dim, source_city_ids, device):
    weights = torch.zeros(num_cities, var_dim, dtype=torch.float32, device=device)
    valid_source_ids = [int(cid) for cid in source_city_ids if 0 <= int(cid) < num_cities]
    if valid_source_ids:
        weights[torch.tensor(valid_source_ids, dtype=torch.long, device=device), :] = 1.0 / float(len(valid_source_ids))
    return weights


def normalize_source_route_weights(weights, source_city_ids, eps=1e-8):
    route = torch.zeros_like(weights)
    valid_source_ids = [int(cid) for cid in source_city_ids if 0 <= int(cid) < weights.shape[0]]
    if not valid_source_ids:
        return route
    source_tensor = torch.tensor(valid_source_ids, dtype=torch.long, device=weights.device)
    source_weights = weights.index_select(0, source_tensor).clamp_min(0.0)
    sums = source_weights.sum(dim=0, keepdim=True)
    uniform = torch.full_like(source_weights, 1.0 / float(len(valid_source_ids)))
    normalized = torch.where(sums > eps, source_weights / sums.clamp_min(eps), uniform)
    route[source_tensor, :] = normalized
    return route


def scores_to_route_weights(scores, source_city_ids, temperature=1.0, use_zscore=True):
    route = torch.zeros_like(scores)
    valid_source_ids = [int(cid) for cid in source_city_ids if 0 <= int(cid) < scores.shape[0]]
    if not valid_source_ids:
        return route
    source_tensor = torch.tensor(valid_source_ids, dtype=torch.long, device=scores.device)
    source_scores = scores.index_select(0, source_tensor)
    if use_zscore and source_scores.shape[0] > 1:
        mean = source_scores.mean(dim=0, keepdim=True)
        std = source_scores.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
        source_scores = (source_scores - mean) / std
    probs = torch.softmax(source_scores / max(float(temperature), 1e-6), dim=0)
    route[source_tensor, :] = probs
    return route


def format_route_table(weights, scores, source_city_id_map, pollutants):
    id_to_city = {int(v): k for k, v in source_city_id_map.items()}
    parts = []
    for p_idx, pollutant in enumerate(pollutants):
        city_parts = []
        for city_id in sorted(id_to_city):
            weight = float(weights[city_id, p_idx].detach().cpu())
            score = float(scores[city_id, p_idx].detach().cpu()) if scores is not None else float("nan")
            city_parts.append(f"{id_to_city[city_id]} w={weight:.3f} score={score:.6f}")
        parts.append(f"{pollutant}: " + "; ".join(city_parts))
    return " | ".join(parts)


def write_route_csv(path, weights, scores, source_city_id_map, pollutants, epoch, append=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    id_to_city = {int(v): k for k, v in source_city_id_map.items()}
    fieldnames = ["epoch", "city_id", "city", "pollutant", "influence_score", "route_weight"]
    file_exists = path.exists()
    mode = "a" if append else "w"
    with path.open(mode, newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if (not append) or (not file_exists):
            writer.writeheader()
        for city_id in sorted(id_to_city):
            for p_idx, pollutant in enumerate(pollutants):
                score_value = float(scores[city_id, p_idx].detach().cpu()) if scores is not None else float("nan")
                writer.writerow({
                    "epoch": epoch,
                    "city_id": city_id,
                    "city": id_to_city[city_id],
                    "pollutant": pollutant,
                    "influence_score": score_value,
                    "route_weight": float(weights[city_id, p_idx].detach().cpu()),
                })


@torch.no_grad()
def compute_city_pollutant_leave_one_out_scores(model, loader, source_city_ids, device, var_dim, max_batches=4):
    was_training = model.training
    old_route_weights = model.get_source_route_weights() if hasattr(model, "get_source_route_weights") else None
    base_route_weights = old_route_weights.to(device) if old_route_weights is not None else make_uniform_route_weights(
        model.num_cities,
        var_dim,
        source_city_ids,
        device,
    )
    base_route_weights = normalize_source_route_weights(base_route_weights, source_city_ids)
    scores = torch.zeros(model.num_cities, var_dim, dtype=torch.float32, device=device)
    batch_count = 0

    model.eval()
    try:
        for batch_idx, batch in enumerate(loader):
            if max_batches and batch_idx >= max_batches:
                break
            x, y, future_x, mask, adj_mx, edge_index, edge_attr, edge_mask, city_ids = unpack_batch(
                batch, device
            )

            model.set_source_route_weights(base_route_weights)
            full_pred = model(x, future_x, adj_mx, edge_index, edge_attr, mask, edge_mask, city_ids=city_ids)
            full_losses = [pollutant_mse(full_pred, y, mask, p_idx).detach() for p_idx in range(var_dim)]

            for city_id in source_city_ids:
                city_id = int(city_id)
                for p_idx in range(var_dim):
                    masked_route = base_route_weights.clone()
                    masked_route[city_id, p_idx] = 0.0
                    masked_route = normalize_source_route_weights(masked_route, source_city_ids)
                    model.set_source_route_weights(masked_route)
                    masked_pred = model(x, future_x, adj_mx, edge_index, edge_attr, mask, edge_mask, city_ids=city_ids)
                    masked_loss = pollutant_mse(masked_pred, y, mask, p_idx).detach()
                    scores[city_id, p_idx] += masked_loss - full_losses[p_idx]
            batch_count += 1
    finally:
        model.set_source_route_weights(old_route_weights)
        if was_training:
            model.train()
        else:
            model.eval()

    if batch_count > 0:
        scores = scores / float(batch_count)
    return scores


def update_routed_source_weights(model, loader, source_city_ids, device, pollutants, source_city_id_map, args, logger, results_dir, epoch):
    scores = compute_city_pollutant_leave_one_out_scores(
        model,
        loader,
        source_city_ids,
        device,
        len(pollutants),
        max_batches=args.router_meta_max_batches,
    )
    weights = scores_to_route_weights(
        scores,
        source_city_ids,
        temperature=args.router_temperature,
        use_zscore=args.router_use_zscore,
    )
    weights = normalize_source_route_weights(weights, source_city_ids)
    model.set_source_route_weights(weights)
    logger.log(
        f"[Routing] mode=leave_one_city_pollutant_out_nogate epoch={epoch} "
        f"meta_batches={args.router_meta_max_batches} temperature={args.router_temperature} "
        f"zscore={args.router_use_zscore} | "
        + format_route_table(weights, scores, source_city_id_map, pollutants)
    )
    write_route_csv(results_dir / "route_weights_latest.csv", weights, scores, source_city_id_map, pollutants, epoch, append=False)
    write_route_csv(results_dir / "route_weights_history.csv", weights, scores, source_city_id_map, pollutants, epoch, append=True)
    return scores.detach().cpu()


def inverse_pollutants(tensor, scaler, var_dim, device):
    mean = torch.tensor(scaler.mean[:var_dim], dtype=torch.float32, device=device).view(1, 1, var_dim, 1)
    std = torch.tensor(scaler.std[:var_dim], dtype=torch.float32, device=device).view(1, 1, var_dim, 1)
    return tensor * std + mean


def unpack_batch(batch, device):
    batch = [item.to(device) for item in batch]
    if len(batch) == 9:
        x, y, future_x, mask, adj_mx, edge_index, edge_attr, edge_mask, city_ids = batch
    else:
        x, y, future_x, mask, adj_mx, edge_index, edge_attr, edge_mask = batch
        city_ids = None
    return x, y, future_x, mask, adj_mx, edge_index, edge_attr, edge_mask, city_ids


def compute_training_loss(
    model,
    batch,
    args,
    device,
    is_pretrain=False,
    include_auxiliary_losses=False,
    use_source_route_weights=False,
):
    x, y, future_x, mask, adj_mx, edge_index, edge_attr, edge_mask, city_ids = unpack_batch(batch, device)
    pred = model(x, future_x, adj_mx, edge_index, edge_attr, mask, edge_mask, city_ids=city_ids)
    pollutant_weights = source_route_loss_weights(
        model,
        city_ids,
        device,
        y.shape[2],
        use_source_route_weights=use_source_route_weights,
    )
    loss_pred = masked_huber(pred, y, mask, pollutant_weights=pollutant_weights, delta=getattr(args, "huber_delta", 0.5))
    loss = loss_pred

    zero = torch.tensor(0.0, device=device)
    loss_center = zero
    loss_l2 = zero
    loss_residual_aux = zero

    if include_auxiliary_losses and args is not None:
        center_lambda = float(getattr(args, "lambda_source_personal_center", 0.0))
        l2_lambda = float(getattr(args, "lambda_source_personal_l2", 0.0))
        if (
            (center_lambda != 0.0 or l2_lambda != 0.0)
            and stage_enabled(getattr(args, "source_personal_loss_stage", "pretrain"), is_pretrain)
            and hasattr(model, "source_expert_personalization_losses")
        ):
            personal_losses = model.source_expert_personalization_losses(mask=mask)
            loss_center = personal_losses.get("center", zero) * center_lambda
            loss_l2 = personal_losses.get("l2", zero) * l2_lambda
            loss = loss + loss_center + loss_l2

        if (
            bool(getattr(args, "use_source_personal_residual_aux", False))
            and stage_enabled(getattr(args, "source_personal_residual_aux_stage", "pretrain"), is_pretrain)
            and hasattr(model, "source_personal_residual_aux_loss")
        ):
            loss_residual_aux = model.source_personal_residual_aux_loss(
                target=y,
                mask=mask,
                detach_base=bool(getattr(args, "source_personal_residual_detach_base", True)),
            ) * float(getattr(args, "lambda_source_personal_residual_aux", 0.0))
            loss = loss + loss_residual_aux

    return loss, x.shape[0]


def run_loader_epoch(
    model,
    loader,
    optimizer,
    device,
    train,
    max_batches=0,
    args=None,
    is_pretrain=False,
    use_source_route_weights=False,
    replay_loader=None,
):
    model.train(mode=train)
    total_loss = 0.0
    total_count = 0
    replay_iter = iter(replay_loader) if replay_loader is not None else None
    replay_lambda = float(getattr(args, "lambda_source_replay", 0.0)) if args is not None else 0.0
    replay_limit = int(getattr(args, "router_meta_max_batches", 0)) if args is not None else 0

    for batch_idx, batch in enumerate(loader):
        if max_batches and batch_idx >= max_batches:
            break
        if train:
            optimizer.zero_grad(set_to_none=True)

        loss, batch_size = compute_training_loss(
            model,
            batch,
            args,
            device,
            is_pretrain=is_pretrain,
            include_auxiliary_losses=train,
            use_source_route_weights=use_source_route_weights,
        )

        if (
            train
            and (not is_pretrain)
            and replay_loader is not None
            and replay_lambda > 0.0
            and batch_idx < replay_limit
        ):
            try:
                replay_batch = next(replay_iter)
            except StopIteration:
                replay_iter = iter(replay_loader)
                replay_batch = next(replay_iter)
            replay_loss, _ = compute_training_loss(
                model,
                replay_batch,
                args,
                device,
                is_pretrain=False,
                include_auxiliary_losses=False,
                use_source_route_weights=bool(getattr(args, "use_source_route_weighted_loss", True)),
            )
            loss = loss + replay_lambda * replay_loss

        if train:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
        total_loss += float(loss.detach().cpu()) * batch_size
        total_count += batch_size

    return total_loss, total_count


def run_multi_city_epoch(model, city_loaders, optimizer, device, train, max_batches_per_city=0, args=None, is_pretrain=False, use_source_route_weights=False):
    total_loss = 0.0
    total_count = 0
    city_losses = {}
    for city_name, loader in city_loaders.items():
        loss_sum, count = run_loader_epoch(
            model,
            loader,
            optimizer if train else None,
            device,
            train=train,
            max_batches=max_batches_per_city,
            args=args,
            is_pretrain=is_pretrain,
            use_source_route_weights=use_source_route_weights,
        )
        avg = loss_sum / max(count, 1)
        city_losses[city_name] = avg
        total_loss += loss_sum
        total_count += count
    return total_loss / max(total_count, 1), city_losses


@torch.no_grad()
def evaluate_metrics(model, loader, device, scaler, pollutants):
    model.eval()
    pred_chunks = []
    target_chunks = []
    mask_chunks = []
    var_dim = len(pollutants)

    for batch in loader:
        x, y, future_x, mask, adj_mx, edge_index, edge_attr, edge_mask, city_ids = unpack_batch(
            batch, device
        )
        pred = model(x, future_x, adj_mx, edge_index, edge_attr, mask, edge_mask, city_ids=city_ids)
        pred_real = inverse_pollutants(pred, scaler, var_dim, device)
        target_real = inverse_pollutants(y, scaler, var_dim, device)
        pred_chunks.append(pred_real.cpu().numpy())
        target_chunks.append(target_real.cpu().numpy())
        mask_chunks.append(mask.cpu().numpy())

    pred_all = np.concatenate(pred_chunks, axis=0)
    target_all = np.concatenate(target_chunks, axis=0)
    mask_all = np.concatenate(mask_chunks, axis=0) > 0

    rows = []
    for p_idx, name in enumerate(pollutants):
        valid = np.broadcast_to(mask_all[:, :, None], target_all[:, :, p_idx, :].shape)
        y_pred = pred_all[:, :, p_idx, :][valid]
        y_true = target_all[:, :, p_idx, :][valid]
        err = y_pred - y_true
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        mape = float(np.mean(np.abs(err) / np.maximum(np.abs(y_true), 1e-6)) * 100.0)
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else float("nan")
        rows.append({"pollutant": name, "MAE": mae, "RMSE": rmse, "MAPE": mape, "R2": r2})

    all_valid = np.broadcast_to(mask_all[:, :, None, None], target_all.shape)
    y_pred_all = pred_all[all_valid]
    y_true_all = target_all[all_valid]
    err_all = y_pred_all - y_true_all
    ss_res_all = float(np.sum(err_all ** 2))
    ss_tot_all = float(np.sum((y_true_all - np.mean(y_true_all)) ** 2))
    rows.append({
        "pollutant": "AVG",
        "MAE": float(np.mean(np.abs(err_all))),
        "RMSE": float(np.sqrt(np.mean(err_all ** 2))),
        "MAPE": float(np.mean(np.abs(err_all) / np.maximum(np.abs(y_true_all), 1e-6)) * 100.0),
        "R2": float(1.0 - ss_res_all / ss_tot_all) if ss_tot_all > 1e-12 else float("nan"),
    })
    return rows


def write_metrics(path, run_info, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(run_info.keys()) + ["pollutant", "MAE", "RMSE", "MAPE", "R2"]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({**run_info, **row})


def build_city_data(root, city_name, args, features, var_dim, scaler=None):
    data_file, station_file = find_city_files(root, city_name)
    data, mask, times, station_order = load_beijing_tensor(data_file, station_file, features)
    split_indices, split_labels = build_calendar_month_split_indices(
        times,
        args.train_start_month,
        args.train_months,
        args.val_months,
        args.test_months,
    )
    graph_data = build_graph_data(station_file, args.dist_threshold, args.graph_mode, args.knn_k)
    train_ds = BeijingOnlyDataset(data, mask, graph_data, split_indices, "train", args.lag, args.pre_len, var_dim, scaler=scaler)
    val_ds = BeijingOnlyDataset(data, mask, graph_data, split_indices, "val", args.lag, args.pre_len, var_dim, scaler=train_ds.scaler)
    test_ds = BeijingOnlyDataset(data, mask, graph_data, split_indices, "test", args.lag, args.pre_len, var_dim, scaler=train_ds.scaler)
    return {
        "city_name": city_name,
        "data_file": data_file,
        "station_file": station_file,
        "data": data,
        "mask": mask,
        "station_order": station_order,
        "split_indices": split_indices,
        "split_labels": split_labels,
        "train": train_ds,
        "val": val_ds,
        "test": test_ds,
        "graph_stats": graph_data["graph_stats"],
    }


def build_source_global_scaler(source_bundles):
    chunks = []
    for bundle in source_bundles.values():
        split = bundle["split_indices"]
        train_data = bundle["data"][split["train_start"]:split["train_end"]]
        mask = bundle["mask"].astype(bool)
        if mask.ndim == 1 and mask.shape[0] == train_data.shape[1]:
            train_data = train_data[:, mask, :]
        chunks.append(train_data.reshape(-1, train_data.shape[-1]))
    if not chunks:
        raise ValueError("Cannot build source-global scaler without source city data.")
    all_source_train = np.concatenate(chunks, axis=0)
    return StandardScaler(all_source_train.mean(axis=0), all_source_train.std(axis=0))


def pad_clean_batch(batch):
    max_nodes = max(item[0].shape[0] for item in batch)
    max_edges = max(item[5].shape[1] for item in batch)

    padded = []
    city_ids = []
    for item in batch:
        if len(item) == 9:
            x, y, future_x, mask, adj_mx, edge_index, edge_attr, edge_mask, city_id = item
            city_ids.append(torch.as_tensor(city_id, dtype=torch.long))
        else:
            x, y, future_x, mask, adj_mx, edge_index, edge_attr, edge_mask = item
        num_nodes = x.shape[0]
        num_edges = edge_index.shape[1]

        x_pad = x.new_zeros((max_nodes, x.shape[1], x.shape[2]))
        y_pad = y.new_zeros((max_nodes, y.shape[1], y.shape[2]))
        future_pad = future_x.new_zeros((max_nodes, future_x.shape[1], future_x.shape[2]))
        mask_pad = mask.new_zeros((max_nodes,))
        adj_pad = adj_mx.new_zeros((max_nodes, max_nodes))
        edge_index_pad = edge_index.new_zeros((2, max_edges))
        edge_attr_pad = edge_attr.new_zeros((max_edges,) + tuple(edge_attr.shape[1:]))
        edge_mask_pad = edge_mask.new_zeros((max_edges,))

        x_pad[:num_nodes] = x
        y_pad[:num_nodes] = y
        future_pad[:num_nodes] = future_x
        mask_pad[:num_nodes] = mask
        adj_pad[:num_nodes, :num_nodes] = adj_mx
        edge_index_pad[:, :num_edges] = edge_index
        edge_attr_pad[:num_edges] = edge_attr
        edge_mask_pad[:num_edges] = edge_mask

        padded.append((x_pad, y_pad, future_pad, mask_pad, adj_pad, edge_index_pad, edge_attr_pad, edge_mask_pad))

    stacked = tuple(torch.stack(items, dim=0) for items in zip(*padded))
    if city_ids:
        return stacked + (torch.stack(city_ids, dim=0),)
    return stacked


def make_loader(dataset, batch_size, shuffle, collate_fn=None):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False, collate_fn=collate_fn)


def make_mixed_source_loader(source_bundles, split_name, batch_size, shuffle):
    datasets = [bundle[split_name] for bundle in source_bundles.values()]
    return make_loader(ConcatDataset(datasets), batch_size, shuffle=shuffle, collate_fn=pad_clean_batch)


def configure_finetune_parameters(model, mode, keywords, logger):
    mode = str(mode).lower()
    if mode == "all":
        for param in model.parameters():
            param.requires_grad = True
    elif mode == "decoder":
        keyword_list = [item.strip() for item in str(keywords).split(",") if item.strip()]
        for name, param in model.named_parameters():
            param.requires_grad = any(keyword in name for keyword in keyword_list)
    else:
        raise ValueError(f"Unknown finetune_trainable mode: {mode}")

    trainable = [(name, param.numel()) for name, param in model.named_parameters() if param.requires_grad]
    total_trainable = sum(numel for _, numel in trainable)
    if total_trainable <= 0:
        raise RuntimeError(f"No trainable parameters selected for finetune_trainable={mode}")
    logger.log(f"[Finetune Params] mode={mode} trainable_params={total_trainable:,}")
    logger.log("[Finetune Params] trainable_names=" + ", ".join(name for name, _ in trainable))
    return [param for param in model.parameters() if param.requires_grad]


def build_model(args, features, pollutants, source_city_ids, device, decoder_met_indices=None):
    var_dim = len(pollutants)
    return CleanSTVFModel(
        var_dim=var_dim,
        input_dim=len(features),
        hid_dim=args.hid_dim,
        lag=args.lag,
        pre_len=args.pre_len,
        d_k=args.d_k,
        d_model=args.d_model,
        n_heads=args.n_heads,
        dropout=args.dropout,
        num_cities=1 + len(source_city_ids),
        source_city_ids=source_city_ids,
        use_source_expert_residual=True,
        source_expert_hidden_dim=args.source_expert_hidden_dim,
        detach_source_expert_input=args.detach_source_expert_input,
        decoder_met_indices=decoder_met_indices,
    ).to(device)


def parse_args():
    parser = argparse.ArgumentParser(description="Routed residual no-gate Huber baseline: Yibin/London/Wuhan source pretraining + Beijing fine-tuning")
    parser.add_argument("--run_tag", default="ROUTED_RESIDUAL_KNN3_MET5_HUBER_FULL50")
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
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--lag", type=int, default=24)
    parser.add_argument("--pre_len", type=int, default=24)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--hid_dim", type=int, default=256)
    parser.add_argument("--d_k", type=int, default=64)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--graph_mode", default="knn", choices=["knn", "threshold"],
                        help="Graph construction: 'knn' = k nearest neighbours (paper Eq.6-8), 'threshold' = legacy distance threshold")
    parser.add_argument("--knn_k", type=int, default=3, help="Number of nearest neighbours when --graph_mode knn")
    parser.add_argument("--dist_threshold", type=float, default=60.0, help="Distance threshold (km) when --graph_mode threshold")
    parser.add_argument("--train_start_month", type=int, default=1)
    parser.add_argument("--train_months", type=int, default=8)
    parser.add_argument("--val_months", type=int, default=1)
    parser.add_argument("--test_months", type=int, default=3)
    parser.add_argument("--pollutants", default="PM2.5,PM10,O3,NO2")
    parser.add_argument(
        "--met_features",
        default="era5_t2m_c,era5_rh,era5_surface_pressure_hpa,era5_u10,era5_v10",
        help="Meteorological inputs. Default = the five ERA5 variables used in the paper: "
             "2-m air temperature (T2m), relative humidity (RH), surface pressure (SP), "
             "and the 10-m zonal/meridional wind components (u10, v10).",
    )
    parser.add_argument(
        "--decoder_met_features",
        default="",
        help="Subset of --met_features used as FUTURE meteorological conditions of the decoder "
             "(comma separated). Empty = all meteorological channels. Use this to feed only ERA5 "
             "variables into the decoder while the history keeps every auxiliary variable.",
    )
    parser.add_argument("--skip_pretrain", type=parse_bool, default=False)
    parser.add_argument("--pretrained_model", default="")
    parser.add_argument("--target_norm_strategy", default="source_global", choices=["source_global", "target_train"])
    parser.add_argument("--source_batch_mode", default="mixed", choices=["mixed", "sequential"])
    parser.add_argument("--finetune_trainable", default="decoder", choices=["decoder", "all"])
    parser.add_argument("--decoder_trainable_keywords", default="branch_logits,decoder_input_fc,gru_cell,condition_mlp,cross_attn,pred_head")
    parser.add_argument("--source_expert_hidden_dim", type=int, default=64)
    parser.add_argument("--detach_source_expert_input", type=parse_bool, default=True)
    parser.add_argument("--use_source_route_weighted_loss", type=parse_bool, default=False)
    parser.add_argument("--source_personal_loss_stage", default="pretrain", choices=["all", "pretrain", "finetune", "none"])
    parser.add_argument("--lambda_source_personal_center", type=float, default=0.0)
    parser.add_argument("--lambda_source_personal_l2", type=float, default=0.0)
    parser.add_argument("--use_source_personal_residual_aux", type=parse_bool, default=True)
    parser.add_argument("--source_personal_residual_aux_stage", default="pretrain", choices=["all", "pretrain", "finetune", "none"])
    parser.add_argument("--lambda_source_personal_residual_aux", type=float, default=0.005)
    parser.add_argument("--source_personal_residual_detach_base", type=parse_bool, default=True)
    parser.add_argument("--lambda_source_replay", type=float, default=0.0)
    parser.add_argument("--pretrain_max_batches", type=int, default=0)
    parser.add_argument("--pretrain_max_batches_per_city", type=int, default=0)
    parser.add_argument("--finetune_max_batches", type=int, default=0)
    parser.add_argument("--val_max_batches", type=int, default=0)
    parser.add_argument("--router_update_every_epochs", type=int, default=1)
    parser.add_argument("--router_meta_max_batches", type=int, default=8)
    parser.add_argument("--router_temperature", type=float, default=1.0)
    parser.add_argument("--router_use_zscore", type=parse_bool, default=True)
    parser.add_argument("--router_eval_split", default="val", choices=["train", "val"])
    parser.add_argument("--router_start_epoch", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    root = Path(__file__).resolve().parent
    results_dir = root / "results" / args.run_tag
    logs_dir = root / "logs"
    results_dir.mkdir(parents=True, exist_ok=True)
    logger = Logger(logs_dir / f"{args.run_tag}.log")

    try:
        device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
        pollutants = [item.strip() for item in args.pollutants.split(",") if item.strip()]
        met_features = [item.strip() for item in args.met_features.split(",") if item.strip()]
        wind_cols = ["era5_u10", "era5_v10"]
        features = pollutants + [f for f in met_features if f not in wind_cols] + wind_cols
        var_dim = len(pollutants)
        decoder_met = [item.strip() for item in args.decoder_met_features.split(",") if item.strip()]
        if decoder_met:
            unknown = [item for item in decoder_met if item not in features]
            if unknown:
                raise ValueError(f"--decoder_met_features not in the input features: {unknown}")
            decoder_met_indices = [features.index(item) - var_dim for item in decoder_met]
        else:
            decoder_met_indices = None
        source_cities = [item.strip() for item in args.source_cities.split(",") if item.strip()]

        logger.log(f"[Config] run_tag={args.run_tag} device={device}")
        logger.log(f"[Protocol] clean backbone + source personal residual experts; city-pollutant routed residual injection without residual safety gate; no city adapter, no embedding")
        logger.log(f"[Protocol] source_batch_mode={args.source_batch_mode}, finetune_trainable={args.finetune_trainable}, decoder_keywords={args.decoder_trainable_keywords}")
        logger.log(f"[Residual] expert_hidden={args.source_expert_hidden_dim}, detach_input={args.detach_source_expert_input}")
        logger.log(f"[Loss] route_weighted_source_loss={args.use_source_route_weighted_loss}, center_stage={args.source_personal_loss_stage}, center_lambda={args.lambda_source_personal_center}, l2_lambda={args.lambda_source_personal_l2}, residual_aux={args.use_source_personal_residual_aux}, residual_aux_stage={args.source_personal_residual_aux_stage}, residual_aux_lambda={args.lambda_source_personal_residual_aux}, source_replay_lambda={args.lambda_source_replay}")
        logger.log(f"[Routing] mode=leave_one_city_pollutant_out, eval_split={args.router_eval_split}, update_every={args.router_update_every_epochs}, meta_batches={args.router_meta_max_batches}, temperature={args.router_temperature}, zscore={args.router_use_zscore}, start_epoch={args.router_start_epoch}")
        logger.log(f"[Cities] sources={source_cities} target={args.target_city}")
        logger.log(f"[Features] {features}")
        logger.log(
            "[Decoder met] "
            + (
                f"all {len(features) - var_dim} meteorological channels"
                if decoder_met_indices is None
                else f"{len(decoder_met_indices)} channels ({','.join(decoder_met)})"
            )
        )
        logger.log(
            f"[Graph] mode={args.graph_mode} "
            + (f"knn_k={args.knn_k}" if args.graph_mode == "knn" else f"dist_threshold={args.dist_threshold}")
        )

        source_bundles = {city: build_city_data(root, city, args, features, var_dim) for city in source_cities}
        source_global_scaler = build_source_global_scaler(source_bundles)
        target_scaler = source_global_scaler if args.target_norm_strategy == "source_global" else None
        target_bundle = build_city_data(root, args.target_city, args, features, var_dim, scaler=target_scaler)
        source_city_id_map = {city: idx + 1 for idx, city in enumerate(source_cities)}
        target_bundle = attach_city_id(target_bundle, 0)
        source_bundles = {
            city: attach_city_id(bundle, source_city_id_map[city])
            for city, bundle in source_bundles.items()
        }
        logger.log(f"[Normalization] target_norm_strategy={args.target_norm_strategy}; Beijing target scaler={'source_global' if target_scaler is not None else 'target_train'}")
        logger.log(f"[Residual] source_city_id_map={source_city_id_map}; target_city_id=0; target_injection=leave_one_city_pollutant_out_route")

        for city, bundle in [(args.target_city, target_bundle)] + list(source_bundles.items()):
            logger.log(
                f"[Data:{city}] data_file={bundle['data_file']} station_file={bundle['station_file']} "
                f"shape={bundle['data'].shape} stations={len(bundle['station_order'])} "
                f"train={bundle['split_labels']['train']} val={bundle['split_labels']['val']} test={bundle['split_labels']['test']}"
            )
            logger.log(
                f"[Samples:{city}] train={len(bundle['train'])} val={len(bundle['val'])} test={len(bundle['test'])}"
            )
            stats = bundle.get("graph_stats", {})
            if stats:
                logger.log(
                    f"[Graph:{city}] mode={stats['mode']} "
                    + (f"k={stats['knn_k']}" if stats.get("knn_k") is not None else f"dist_threshold={stats.get('dist_threshold')}")
                    + f" nodes={stats['nodes']} edges={stats['edges']} mean_degree={stats['mean_degree']:.2f}"
                )

        if args.source_batch_mode == "mixed":
            source_train_loader = make_mixed_source_loader(source_bundles, "train", args.batch_size, shuffle=True)
            source_val_loader = make_mixed_source_loader(source_bundles, "val", args.batch_size, shuffle=False)
            source_train_loaders = None
            source_val_loaders = None
        else:
            source_train_loader = None
            source_val_loader = None
            source_train_loaders = {
                city: make_loader(bundle["train"], args.batch_size, shuffle=True)
                for city, bundle in source_bundles.items()
            }
            source_val_loaders = {
                city: make_loader(bundle["val"], args.batch_size, shuffle=False)
                for city, bundle in source_bundles.items()
            }
        target_train_loader = make_loader(target_bundle["train"], args.ft_batch_size, shuffle=True)
        target_val_loader = make_loader(target_bundle["val"], args.ft_batch_size, shuffle=False)
        target_test_loader = make_loader(target_bundle["test"], args.ft_batch_size, shuffle=False)

        model = build_model(
            args,
            features,
            pollutants,
            list(source_city_id_map.values()),
            device,
            decoder_met_indices=decoder_met_indices,
        )
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
        logger.log(f"[Model] trainable_params={trainable_params:,} total_params={total_params:,}")

        pretrain_path = Path(args.pretrained_model) if args.pretrained_model else results_dir / "pretrain_best_model.pth"
        pretrain_best_val = float("nan")
        pretrain_best_epoch = 0

        if args.skip_pretrain and pretrain_path.exists():
            checkpoint = torch.load(pretrain_path, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint["model_state_dict"])
            pretrain_best_val = float(checkpoint.get("best_val_mse", float("nan")))
            pretrain_best_epoch = int(checkpoint.get("best_epoch", 0))
            logger.log(f"[Pretrain] skipped; loaded checkpoint={pretrain_path}")
        elif args.skip_pretrain:
            logger.log("[Pretrain] skipped and no checkpoint loaded; fine-tuning starts from random initialization")
        else:
            logger.log("========== Stage 1: Source-city pretraining ==========")
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
            best_val = float("inf")
            best_epoch = 0
            patience = 0
            for epoch in range(1, args.pretrain_epochs + 1):
                if args.source_batch_mode == "mixed":
                    train_loss_sum, train_count = run_loader_epoch(
                        model,
                        source_train_loader,
                        optimizer,
                        device,
                        train=True,
                        max_batches=args.pretrain_max_batches,
                        args=args,
                        is_pretrain=True,
                        use_source_route_weights=args.use_source_route_weighted_loss,
                    )
                    val_loss_sum, val_count = run_loader_epoch(
                        model,
                        source_val_loader,
                        None,
                        device,
                        train=False,
                        max_batches=args.val_max_batches,
                        args=args,
                        is_pretrain=True,
                    )
                    train_loss = train_loss_sum / max(train_count, 1)
                    val_loss = val_loss_sum / max(val_count, 1)
                    source_detail = f"mixed_source_batches train_samples={train_count} val_samples={val_count}"
                else:
                    train_loss, train_city_losses = run_multi_city_epoch(
                        model,
                        source_train_loaders,
                        optimizer,
                        device,
                        train=True,
                        max_batches_per_city=args.pretrain_max_batches_per_city,
                        args=args,
                        is_pretrain=True,
                        use_source_route_weights=args.use_source_route_weighted_loss,
                    )
                    val_loss, val_city_losses = run_multi_city_epoch(
                        model,
                        source_val_loaders,
                        None,
                        device,
                        train=False,
                        max_batches_per_city=args.val_max_batches,
                        args=args,
                        is_pretrain=True,
                    )
                    source_detail = (
                        f"train_city={{{', '.join(f'{k}:{v:.4f}' for k, v in train_city_losses.items())}}} | "
                        f"val_city={{{', '.join(f'{k}:{v:.4f}' for k, v in val_city_losses.items())}}}"
                    )
                branch_weights = model.get_branch_weights()
                logger.log(
                    f"[Pretrain] Epoch {epoch:03d}/{args.pretrain_epochs} | train_loss={train_loss:.6f} | val_loss={val_loss:.6f} | "
                    f"{source_detail} | "
                    f"branch=[T:{branch_weights[0]:.3f}, S:{branch_weights[1]:.3f}, V:{branch_weights[2]:.3f}]"
                )
                if val_loss < best_val - 1e-8:
                    best_val = val_loss
                    best_epoch = epoch
                    patience = 0
                    torch.save({
                        "model_state_dict": model.state_dict(),
                        "args": vars(args),
                        "features": features,
                        "pollutants": pollutants,
                        "source_cities": source_cities,
                        "source_city_id_map": source_city_id_map,
                        "target_city": args.target_city,
                        "best_val_mse": best_val,
                        "best_epoch": best_epoch,
                    }, pretrain_path)
                else:
                    patience += 1
                    if patience >= args.early_stop_patience:
                        logger.log(f"[Pretrain EarlyStop] epoch={epoch}, best_epoch={best_epoch}, best_val_mse={best_val:.6f}")
                        break
            checkpoint = torch.load(pretrain_path, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint["model_state_dict"])
            pretrain_best_val = float(checkpoint.get("best_val_mse", best_val))
            pretrain_best_epoch = int(checkpoint.get("best_epoch", best_epoch))
            logger.log(f"[Pretrain] loaded best checkpoint={pretrain_path}")

        logger.log("========== Stage 2: Beijing fine-tuning ==========")
        finetune_params = configure_finetune_parameters(
            model,
            mode=args.finetune_trainable,
            keywords=args.decoder_trainable_keywords,
            logger=logger,
        )
        optimizer = torch.optim.AdamW(finetune_params, lr=args.ft_learning_rate, weight_decay=args.weight_decay)
        finetune_path = results_dir / "finetune_best_model.pth"
        best_val = float("inf")
        best_epoch = 0
        patience = 0
        router_loader = target_val_loader if args.router_eval_split == "val" else target_train_loader
        source_replay_loader = source_train_loader
        if source_replay_loader is None and float(args.lambda_source_replay) > 0.0:
            source_replay_loader = make_mixed_source_loader(source_bundles, "train", args.batch_size, shuffle=True)
        latest_route_scores = None
        if args.router_start_epoch <= 0:
            latest_route_scores = update_routed_source_weights(
                model,
                router_loader,
                list(source_city_id_map.values()),
                device,
                pollutants,
                source_city_id_map,
                args,
                logger,
                results_dir,
                epoch=0,
            )
        for epoch in range(1, args.finetune_epochs + 1):
            train_loss_sum, train_count = run_loader_epoch(
                model,
                target_train_loader,
                optimizer,
                device,
                train=True,
                max_batches=args.finetune_max_batches,
                args=args,
                is_pretrain=False,
                replay_loader=source_replay_loader if float(args.lambda_source_replay) > 0.0 else None,
            )
            val_loss_sum, val_count = run_loader_epoch(
                model,
                target_val_loader,
                None,
                device,
                train=False,
                max_batches=args.val_max_batches,
                args=args,
                is_pretrain=False,
            )
            train_loss = train_loss_sum / max(train_count, 1)
            val_loss = val_loss_sum / max(val_count, 1)
            branch_weights = model.get_branch_weights()
            logger.log(
                f"[Finetune] Epoch {epoch:03d}/{args.finetune_epochs} | train_loss={train_loss:.6f} | val_loss={val_loss:.6f} | "
                f"branch=[T:{branch_weights[0]:.3f}, S:{branch_weights[1]:.3f}, V:{branch_weights[2]:.3f}]"
            )
            if val_loss < best_val - 1e-8:
                best_val = val_loss
                best_epoch = epoch
                patience = 0
                current_route_weights = model.get_source_route_weights()
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "args": vars(args),
                    "features": features,
                    "pollutants": pollutants,
                    "source_cities": source_cities,
                    "source_city_id_map": source_city_id_map,
                    "target_city": args.target_city,
                    "pretrain_best_val_mse": pretrain_best_val,
                    "pretrain_best_epoch": pretrain_best_epoch,
                    "best_val_mse": best_val,
                    "best_epoch": best_epoch,
                    "target_scaler_mean": target_bundle["train"].scaler.mean,
                    "target_scaler_std": target_bundle["train"].scaler.std,
                    "route_weights": current_route_weights.detach().cpu() if current_route_weights is not None else None,
                    "route_scores": latest_route_scores.detach().cpu() if torch.is_tensor(latest_route_scores) else latest_route_scores,
                }, finetune_path)
                if current_route_weights is not None:
                    write_route_csv(
                        results_dir / "route_weights_best.csv",
                        current_route_weights.detach().cpu(),
                        latest_route_scores if torch.is_tensor(latest_route_scores) else None,
                        source_city_id_map,
                        pollutants,
                        best_epoch,
                        append=False,
                    )
            else:
                patience += 1
                if patience >= args.early_stop_patience:
                    logger.log(f"[Finetune EarlyStop] epoch={epoch}, best_epoch={best_epoch}, best_val_mse={best_val:.6f}")
                    break
            if (
                args.router_update_every_epochs > 0
                and epoch >= args.router_start_epoch
                and epoch % args.router_update_every_epochs == 0
                and epoch < args.finetune_epochs
            ):
                latest_route_scores = update_routed_source_weights(
                    model,
                    router_loader,
                    list(source_city_id_map.values()),
                    device,
                    pollutants,
                    source_city_id_map,
                    args,
                    logger,
                    results_dir,
                    epoch=epoch,
                )

        checkpoint = torch.load(finetune_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        if checkpoint.get("route_weights") is not None:
            model.set_source_route_weights(checkpoint["route_weights"])
        metrics = evaluate_metrics(model, target_test_loader, device, target_bundle["train"].scaler, pollutants)
        branch_weights = model.get_branch_weights()

        run_info = {
            "run_tag": args.run_tag,
            "source_cities": ",".join(source_cities),
            "target_city": args.target_city,
            "source_batch_mode": args.source_batch_mode,
            "finetune_trainable": args.finetune_trainable,
            "decoder_trainable_keywords": args.decoder_trainable_keywords,
            "source_residual_mode": "routed_city_pollutant_leave_one_out_nogate",
            "source_city_id_map": str(source_city_id_map),
            "router_mode": "leave_one_city_pollutant_out",
            "router_eval_split": args.router_eval_split,
            "router_meta_max_batches": args.router_meta_max_batches,
            "router_temperature": args.router_temperature,
            "router_use_zscore": args.router_use_zscore,
            "source_expert_hidden_dim": args.source_expert_hidden_dim,
            "detach_source_expert_input": args.detach_source_expert_input,
            "decoder_met_features": args.decoder_met_features,
            "pretrain_best_epoch": pretrain_best_epoch,
            "pretrain_best_val_mse": pretrain_best_val,
            "finetune_best_epoch": best_epoch,
            "finetune_best_val_mse": best_val,
            "train_months": target_bundle["split_labels"]["train"],
            "val_months": target_bundle["split_labels"]["val"],
            "test_months": target_bundle["split_labels"]["test"],
            "branch_T": float(branch_weights[0]),
            "branch_S": float(branch_weights[1]),
            "branch_V": float(branch_weights[2]),
            "graph_mode": args.graph_mode,
            "graph_knn_k": int(args.knn_k) if args.graph_mode == "knn" else None,
            "graph_dist_threshold": float(args.dist_threshold) if args.graph_mode == "threshold" else None,
        }
        summary_path = results_dir / "routed_source_residual_summary.csv"
        write_metrics(summary_path, run_info, metrics)

        logger.log("[Test Metrics]")
        for row in metrics:
            logger.log(
                f"{row['pollutant']}: MAE={row['MAE']:.4f}, RMSE={row['RMSE']:.4f}, "
                f"MAPE={row['MAPE']:.2f}%, R2={row['R2']:.4f}"
            )
        logger.log(f"[Saved] pretrain_best_model={pretrain_path}")
        logger.log(f"[Saved] finetune_best_model={finetune_path}")
        logger.log(f"[Saved] summary={summary_path}")
    finally:
        logger.close()


if __name__ == "__main__":
    main()