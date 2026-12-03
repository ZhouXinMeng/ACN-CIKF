import importlib
import inspect
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

import torch
import torch.nn as nn

from spatiotemporal_baselines.official_integrity import ensure_source

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def official_import_context(package_root, extra_prefixes=()):
    package_root = str(Path(package_root))
    prefixes = ("model", "src", "lib", "util", "utils", "engine", "train", "dataset", "graph", "frechet", "Knowair") + tuple(extra_prefixes)
    old_modules = {name: module for name, module in sys.modules.items() if name in prefixes or any(name.startswith(p + '.') for p in prefixes)}
    for name in list(old_modules):
        del sys.modules[name]
    old_torchinfo = sys.modules.get('torchinfo')
    if old_torchinfo is None:
        fake = ModuleType('torchinfo')
        fake.summary = lambda *args, **kwargs: None
        sys.modules['torchinfo'] = fake
    sys.path.insert(0, package_root)
    try:
        yield
    finally:
        if sys.path and sys.path[0] == package_root:
            sys.path.pop(0)
        for name in list(sys.modules):
            if name in prefixes or any(name.startswith(p + '.') for p in prefixes):
                del sys.modules[name]
        if old_torchinfo is None:
            sys.modules.pop('torchinfo', None)
        else:
            sys.modules['torchinfo'] = old_torchinfo
        sys.modules.update(old_modules)


def import_official_class(package, module_name, class_name):
    rows = {row['model'].lower(): row for row in __import__('spatiotemporal_baselines.official_integrity', fromlist=['load_manifest']).load_manifest()}
    row = rows[package.lower()]
    package_root = ensure_source(row)
    with official_import_context(package_root):
        module = importlib.import_module(module_name)
        cls = getattr(module, class_name)
        source = inspect.getsourcefile(cls)
    return cls, Path(source).resolve() if source else None


def adapter_output(prediction, aux_losses=None, extra_outputs=None):
    return {"prediction": prediction, "aux_losses": aux_losses or {}, "extra_outputs": extra_outputs or {}}


class OfficialAdapterBase(nn.Module):
    official_module = None
    official_class_name = None
    official_source_file = None

    def official_parameter_count(self):
        return sum(p.numel() for p in self.official_model.parameters()) if hasattr(self, 'official_model') else 0

    def adapter_parameter_count(self):
        total = sum(p.numel() for p in self.parameters())
        return total - self.official_parameter_count()

    def origin(self):
        return {
            'official_module': self.official_module,
            'official_class_name': self.official_class_name,
            'official_source_file': str(self.official_source_file),
            'official_parameter_count': self.official_parameter_count(),
            'adapter_parameter_count': self.adapter_parameter_count(),
        }
