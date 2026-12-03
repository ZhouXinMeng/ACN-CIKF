from __future__ import annotations

import hashlib
from pathlib import Path


IMPLEMENTATION_VERSION = "official_protocol_v8"

ROOT = Path(__file__).resolve().parents[1]


def _iter_versioned_files():
    roots = [
        ROOT / "adapters",
        ROOT / "pipelines",
        ROOT / "core",
        ROOT / "configs",
    ]
    files = [ROOT / "run_crosscity_transfer.py", ROOT / "model_registry.py"]
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            if "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            files.append(path)
    return sorted(files, key=lambda p: p.relative_to(ROOT).as_posix().casefold())


def _hash_files(files: list[Path]) -> str:
    h = hashlib.sha256()
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(path.read_bytes())
    return h.hexdigest()


def compute_adapter_tree_sha256() -> str:
    roots = [ROOT / "adapters", ROOT / "pipelines"]
    files: list[Path] = []
    for root in roots:
        files.extend(
            path for path in root.rglob("*")
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
        )
    return _hash_files(sorted(files, key=lambda p: p.relative_to(ROOT).as_posix().casefold()))


def compute_current_implementation_hash() -> str:
    return _hash_files(_iter_versioned_files())
