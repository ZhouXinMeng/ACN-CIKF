import torch


def _descend(module, part):
    if part.isdigit() and hasattr(module, "__getitem__"):
        return module[int(part)]
    if hasattr(module, part):
        return getattr(module, part)
    if hasattr(module, "_modules") and part in module._modules:
        return module._modules[part]
    raise AttributeError(f"Cannot resolve {part!r} in {type(module).__name__}")


def _parent_and_leaf(module, name):
    parts = name.split(".")
    parent = module
    for part in parts[:-1]:
        parent = _descend(parent, part)
    return parent, parts[-1]


def get_parameter_by_name(module, name):
    parent, leaf = _parent_and_leaf(module, name)
    if leaf not in parent._parameters:
        raise KeyError(name)
    return parent._parameters[leaf]


def set_parameter_by_name(module, name, parameter):
    if not isinstance(parameter, torch.nn.Parameter):
        raise TypeError(f"Expected nn.Parameter for {name}")
    parent, leaf = _parent_and_leaf(module, name)
    if leaf not in parent._parameters:
        raise KeyError(name)
    parent._parameters[leaf] = parameter


def tie_shared_parameters(canonical_model, city_models, shared_parameter_names):
    for model in city_models.values():
        if model is canonical_model:
            continue
        for name in shared_parameter_names:
            set_parameter_by_name(model, name, get_parameter_by_name(canonical_model, name))


def unique_parameters(modules):
    seen = set()
    result = []
    for module in modules:
        for parameter in module.parameters():
            if not parameter.requires_grad:
                continue
            ident = id(parameter)
            if ident in seen:
                continue
            seen.add(ident)
            result.append(parameter)
    return result

