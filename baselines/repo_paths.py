"""Central path resolution for this repository.

The code base was reorganised so that every comparison model lives in its own
folder under ``models/`` while shared runtime code lives in ``framework/``.
Python still imports the shared packages by their original names, so both
directories (and every model folder) have to be on ``sys.path``.

``bootstrap()`` performs that setup. Call it once at the top of any entry point
before importing project modules.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FRAMEWORK = ROOT / "framework"
MODELS = ROOT / "models"
DOCS = ROOT / "docs"


def find_root(start: Path | str | None = None) -> Path:
    """Return the repository root by looking for this file upwards."""
    current = Path(start or __file__).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "repo_paths.py").is_file():
            return candidate
    raise RuntimeError(f"repository root not found above {current}")


def search_dirs() -> list[Path]:
    """Directories that hold importable packages.

    Model folders are deliberately not added one by one: several of them contain
    same-named helper modules (``official_integrity``, ``common_protocol``……),
    so only the folders that really host packages are exported here. Each
    runner's own directory is already first on ``sys.path`` when executed.
    """
    dirs = [ROOT, FRAMEWORK, MODELS]
    for name in ("FEPCross", "TransGTR", "STAEformer", "Airformer"):
        candidate = MODELS / name
        if candidate.is_dir():
            dirs.append(candidate)
    return dirs


def bootstrap() -> Path:
    """Put the repository, ``framework`` and the package folders on ``sys.path``.

    The directories are inserted *after* ``sys.path[0]`` so that the folder of the
    running script keeps priority: several model folders contain same-named helper
    modules (``official_integrity``, ``common_protocol``……) and the model's own copy
    must win.
    """
    pending = [d for d in search_dirs() if str(d) not in sys.path]
    for offset, directory in enumerate(pending):
        sys.path.insert(offset + 1, str(directory))
    return ROOT
