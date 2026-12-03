import hashlib

import torch


def classify_airformer_parameters(model):
    names = [name for name, _ in model.named_parameters()]
    buffers = [name for name, _ in model.named_buffers()]
    city_buffers = [
        name for name in buffers
        if name.endswith("running_mean") or name.endswith("running_var") or name.endswith("num_batches_tracked")
    ]
    unclassified_buffers = sorted(set(buffers).difference(city_buffers))
    # Official AirFormer keeps assignment/mask as tensor attributes, not named buffers.
    # All learnable parameters are shape independent when num_nodes changes because
    # city-specific spatial artifacts are non-learnable assignment/mask tensors.
    return {
        "shared_parameters": sorted(names),
        "city_specific_parameters": [],
        "city_specific_buffers": sorted(city_buffers),
        "unclassified": [],
        "unclassified_buffers": unclassified_buffers,
        "shape_mismatch": [],
    }


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def artifact_hash(array_like):
    if isinstance(array_like, torch.Tensor):
        return tensor_hash(array_like)
    return hashlib.sha256(array_like.tobytes()).hexdigest()


def extract_shared_state_dict(model, names):
    params = dict(model.named_parameters())
    return {name: params[name].detach().cpu().clone() for name in names}


def load_shared_state_dict(model, shared_state):
    params = dict(model.named_parameters())
    report = {"loaded_shared_parameters": [], "missing_keys": [], "shape_mismatch": []}
    with torch.no_grad():
        for name, tensor in shared_state.items():
            if name not in params:
                report["missing_keys"].append(name)
                continue
            if tuple(params[name].shape) != tuple(tensor.shape):
                report["shape_mismatch"].append({
                    "key": name,
                    "source": list(tensor.shape),
                    "target": list(params[name].shape),
                })
                continue
            params[name].copy_(tensor.to(device=params[name].device, dtype=params[name].dtype))
            report["loaded_shared_parameters"].append(name)
    if report["missing_keys"] or report["shape_mismatch"]:
        raise RuntimeError(f"AirFormer shared parameter load failed: {report}")
    report["loaded_shared_parameter_count"] = int(
        sum(params[name].numel() for name in report["loaded_shared_parameters"])
    )
    return report
