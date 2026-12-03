import csv
import numpy as np
import torch

from spatiotemporal_baselines.core.shared_parameter_manager import (
    tie_shared_parameters,
    unique_parameters,
    verify_private_parameters_distinct,
    get_parameter_by_name,
)
from spatiotemporal_baselines.core.parameter_transfer import (
    classify_parameters,
    extract_shared_state_dict,
    extract_city_private_state_dict,
    load_shared_state_dict,
    parameter_hashes,
)
from spatiotemporal_baselines.core.metrics import pollutant_metrics
from spatiotemporal_baselines.core.losses import finite_gradients


def _epoch_limit(trainer, requested):
    override = int(getattr(trainer.args, 'max_epochs_override', 0) or 0)
    return min(int(requested), override) if override > 0 else int(requested)


def _max_batches(args, name):
    return int(getattr(args, name, 0) or 0)


def _loader_iter(loader, max_batches):
    for i, batch in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        yield i, batch


def _real_mae(pred_real, target_real, mask):
    valid = mask.view(mask.shape[0], mask.shape[1], 1, 1).to(pred_real)
    denom = valid.sum().clamp_min(1.0) * target_real.shape[2] * target_real.shape[3]
    return (torch.abs(pred_real - target_real) * valid).sum() / (denom + 1e-8)


def _save_predictions_npz(path, pred_chunks, target_chunks, mask_chunks, timestamps, station_order):
    prediction = np.transpose(np.concatenate(pred_chunks, axis=0), (0, 1, 3, 2))
    target = np.transpose(np.concatenate(target_chunks, axis=0), (0, 1, 3, 2))
    station_mask = np.concatenate(mask_chunks, axis=0)
    target_mask = np.broadcast_to(
        station_mask[:, :, None, None] > 0,
        target.shape,
    ).astype(np.float32)
    np.savez(
        path,
        prediction=prediction,
        target=target,
        target_mask=target_mask,
        station_mask=station_mask,
        timestamps=np.asarray(timestamps, dtype=object),
        timestamps_future=np.asarray(timestamps, dtype=object),
        station_order=np.asarray(station_order, dtype=object),
    )
