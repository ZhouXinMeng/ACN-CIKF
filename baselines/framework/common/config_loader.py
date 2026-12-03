from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from typing import Any

import yaml

from .data_protocol import CROSSCITY_ROOT


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def load_resolved_config(model_name: str, args: Namespace) -> dict[str, Any]:
    common = load_yaml(CROSSCITY_ROOT / "configs" / "common.yaml")
    model = load_yaml(CROSSCITY_ROOT / "configs" / f"{model_name}.yaml")
    resolved = _deep_merge(common, model)
    cli = {k: v for k, v in vars(args).items() if v is not None}
    return _deep_merge(resolved, cli)

