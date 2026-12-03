import contextlib
import importlib
import sys
from pathlib import Path

from airformer_transfer_baseline.official_integrity import resolve_official_airformer_root


@contextlib.contextmanager
def official_airformer_import_context(source_root):
    source_root = Path(source_root).resolve()
    old_path = list(sys.path)
    old_modules = {
        name: module
        for name, module in sys.modules.items()
        if name == "src" or name.startswith("src.")
    }
    for name in list(sys.modules):
        if name == "src" or name.startswith("src."):
            del sys.modules[name]
    sys.path.insert(0, str(source_root))
    try:
        yield
    finally:
        for name in list(sys.modules):
            if name == "src" or name.startswith("src."):
                del sys.modules[name]
        sys.modules.update(old_modules)
        sys.path[:] = old_path


def import_official_airformer(source_root=None):
    if source_root is None:
        source_root = resolve_official_airformer_root()
    with official_airformer_import_context(source_root):
        module = importlib.import_module("src.models.airformer")
        cls = getattr(module, "AirFormer")
    return cls, Path(source_root) / "src" / "models" / "airformer.py"
