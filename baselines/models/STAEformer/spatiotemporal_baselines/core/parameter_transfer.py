import hashlib
import json
from pathlib import Path

import torch

from .shared_parameter_manager import get_parameter_by_name


CITY_PRIVATE_EXACT = {
    'staeformer': {
        'official_model.node_emb',
        'official_model.adaptive_embedding',
    },
    'testam': {
        'official_model.identity_expert.node_features',
        'official_model.gate_network.We1',
        'official_model.gate_network.We2',
    },
}

REQUIRED_SHARED_PREFIXES = {
    'staeformer': (
        'official_model.input_proj.',
        'official_model.tod_embedding.',
        'official_model.dow_embedding.',
        'official_model.attn_layers_t.',
        'official_model.attn_layers_s.',
        'official_model.output_proj.',
    ),
    'testam': (
        'official_model.identity_expert.embedding.',
        'official_model.identity_expert.spd_proj.',
        'official_model.identity_expert.spd_cat.',
        'official_model.identity_expert.attn_layers.',
        'official_model.identity_expert.ff.',
        'official_model.identity_expert.proj.',
        'official_model.adaptive_expert.',
        'official_model.attention_expert.',
        'official_model.gate_network.memory',
        'official_model.gate_network.hid_query.',
        'official_model.gate_network.key.',
        'official_model.gate_network.value.',
        'official_model.gate_network.input_query',
    ),
}

TRANSFER_POLICIES = {
    key: {
        'city_private_exact': sorted(private),
        'required_shared_prefixes': list(REQUIRED_SHARED_PREFIXES[key]),
    }
    for key, private in CITY_PRIVATE_EXACT.items()
}


def classify_parameters(model_key, model, strict_unclassified=True):
    private = set(CITY_PRIVATE_EXACT[model_key])
    names = [name for name, _ in model.named_parameters()]
    missing_private = sorted(private.difference(names))
    if missing_private:
        raise RuntimeError(f"Missing expected city-private parameters for {model_key}: {missing_private}")
    shared = []
    city_specific = []
    unclassified = []
    for name in names:
        if name in private:
            city_specific.append(name)
        elif name.startswith('official_model.'):
            shared.append(name)
        else:
            unclassified.append(name)
    if strict_unclassified and unclassified:
        raise RuntimeError(f"Unclassified parameters for {model_key}: {unclassified}")
    buffers = [name for name, _ in model.named_buffers()]
    _assert_required_prefixes_present(model_key, shared)
    return {
        'model_key': model_key,
        'shared_parameters': sorted(shared),
        'city_specific_parameters': sorted(city_specific),
        'buffers_not_shared': sorted(buffers),
        'unclassified_parameters': sorted(unclassified),
        'shape_mismatch_parameters': [],
    }


def _assert_required_prefixes_present(model_key, shared_names):
    for prefix in REQUIRED_SHARED_PREFIXES[model_key]:
        if not any(name == prefix.rstrip('.') or name.startswith(prefix) for name in shared_names):
            raise RuntimeError(f"Required shared prefix not found for {model_key}: {prefix}")


def tensor_hash(tensor):
    arr = tensor.detach().cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(arr).hexdigest()


def parameter_hashes(model, names):
    return {name: tensor_hash(get_parameter_by_name(model, name)) for name in names}


def extract_shared_state_dict(model, shared_names):
    params = dict(model.named_parameters())
    return {name: params[name].detach().cpu().clone() for name in shared_names}


def extract_city_private_state_dict(model, private_names):
    params = dict(model.named_parameters())
    return {name: params[name].detach().cpu().clone() for name in private_names}


def load_shared_state_dict(model, shared_state_dict):
    params = dict(model.named_parameters())
    report = {'loaded_shared_parameters': [], 'missing_keys': [], 'shape_mismatch_parameters': []}
    with torch.no_grad():
        for name, value in shared_state_dict.items():
            if name not in params:
                report['missing_keys'].append(name)
                continue
            if tuple(params[name].shape) != tuple(value.shape):
                report['shape_mismatch_parameters'].append({'key': name, 'source': list(value.shape), 'target': list(params[name].shape)})
                continue
            params[name].copy_(value.to(params[name].device, dtype=params[name].dtype))
            report['loaded_shared_parameters'].append(name)
    if report['missing_keys'] or report['shape_mismatch_parameters']:
        raise RuntimeError(f"Shared parameter load failed: {report}")
    report['loaded_shared_parameter_count'] = int(sum(params[name].numel() for name in report['loaded_shared_parameters']))
    return report


def save_transfer_report(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
