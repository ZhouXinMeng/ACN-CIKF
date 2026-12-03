import torch


def _descend(module, part):
    if part.isdigit() and hasattr(module, '__getitem__'):
        return module[int(part)]
    if hasattr(module, part):
        return getattr(module, part)
    if hasattr(module, '_modules') and part in module._modules:
        return module._modules[part]
    raise AttributeError(f"Cannot resolve module path component {part!r} in {type(module).__name__}")


def _parent_and_leaf(module, name):
    parts = name.split('.')
    parent = module
    for part in parts[:-1]:
        parent = _descend(parent, part)
    return parent, parts[-1]


def get_parameter_by_name(module, name):
    parent, leaf = _parent_and_leaf(module, name)
    if leaf not in parent._parameters:
        raise KeyError(f"{name} is not a registered parameter")
    return parent._parameters[leaf]


def set_parameter_by_name(module, name, parameter):
    if not isinstance(parameter, torch.nn.Parameter):
        raise TypeError(f"Expected nn.Parameter for {name}, got {type(parameter)}")
    parent, leaf = _parent_and_leaf(module, name)
    if leaf not in parent._parameters:
        raise KeyError(f"{name} is not a registered parameter")
    parent._parameters[leaf] = parameter


def get_buffer_by_name(module, name):
    parent, leaf = _parent_and_leaf(module, name)
    if leaf not in parent._buffers:
        raise KeyError(f"{name} is not a registered buffer")
    return parent._buffers[leaf]


def tie_shared_parameters(canonical_model, city_models, shared_parameter_names):
    for model in city_models.values():
        if model is canonical_model:
            continue
        for name in shared_parameter_names:
            set_parameter_by_name(model, name, get_parameter_by_name(canonical_model, name))
    return verify_tied_parameters(city_models, shared_parameter_names)


def verify_tied_parameters(city_models, shared_parameter_names):
    ids = {}
    for name in shared_parameter_names:
        param_ids = {city: id(get_parameter_by_name(model, name)) for city, model in city_models.items()}
        if len(set(param_ids.values())) != 1:
            raise AssertionError(f"Shared parameter is not tied by object identity: {name} -> {param_ids}")
        ids[name] = param_ids
    return ids


def verify_private_parameters_distinct(city_models, private_parameter_names):
    ids = {}
    for name in private_parameter_names:
        param_ids = {city: id(get_parameter_by_name(model, name)) for city, model in city_models.items()}
        if len(set(param_ids.values())) != len(param_ids):
            raise AssertionError(f"City-private parameter is unexpectedly shared: {name} -> {param_ids}")
        ids[name] = param_ids
    return ids


def unique_parameters(modules):
    seen = set()
    result = []
    for module in modules:
        for parameter in module.parameters():
            if not parameter.requires_grad:
                continue
            parameter_id = id(parameter)
            if parameter_id in seen:
                continue
            seen.add(parameter_id)
            result.append(parameter)
    return result


def named_parameter_dict(module):
    return dict(module.named_parameters())
