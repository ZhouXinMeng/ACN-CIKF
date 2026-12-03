from __future__ import annotations

import importlib
import inspect
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


def official_root() -> Path:
    root = Path(__file__).resolve().parents[2] / "TransGTR-main"
    if not root.exists():
        raise FileNotFoundError(f"Official TransGTR root not found: {root}")
    return root


@contextmanager
def official_sys_path() -> Iterator[None]:
    root = str(official_root())
    old = list(sys.path)
    sys.path.insert(0, root)
    try:
        yield
    finally:
        sys.path[:] = old


def import_official_symbol(module_name: str, symbol_name: str):
    with official_sys_path():
        module = importlib.import_module(module_name)
    symbol = getattr(module, symbol_name)
    source = Path(inspect.getsourcefile(symbol) or "").resolve()
    if official_root().resolve() not in source.parents and source != official_root().resolve():
        raise RuntimeError(f"Official symbol {symbol_name} was imported from unexpected file: {source}")
    return symbol


def import_official_model_module():
    with official_sys_path():
        return importlib.import_module("model")

