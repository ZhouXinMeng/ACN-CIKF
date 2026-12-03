from __future__ import annotations

import csv
import json
import os
import time
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch


def ensure_parent(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_bytes(path: str | Path, writer) -> dict[str, Any]:
    path = ensure_parent(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    try:
        with tmp.open("wb") as f:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
        last = None
        for i in range(20):
            try:
                os.replace(tmp, path)
                last = None
                break
            except PermissionError as exc:
                last = exc
                time.sleep(0.1 * (i + 1))
        if last is not None:
            raise last
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return {"path": str(path), "size_bytes": path.stat().st_size, "sha256": file_sha256(path)}


def atomic_torch_save(payload: Any, path: str | Path) -> dict[str, Any]:
    return _atomic_bytes(path, lambda f: torch.save(payload, f))


def safe_torch_load(path: str | Path, map_location: Any = None) -> Any:
    with Path(path).open("rb") as f:
        return torch.load(f, map_location=map_location)


def atomic_write_json(data: Any, path: str | Path) -> dict[str, Any]:
    text = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
    return _atomic_bytes(path, lambda f: f.write(text))


def atomic_write_csv(rows: list[dict[str, Any]], path: str | Path) -> dict[str, Any]:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)

    def write(f):
        import io
        wrapper = io.TextIOWrapper(f, encoding="utf-8-sig", newline="")
        try:
            writer = csv.DictWriter(wrapper, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
            wrapper.flush()
        finally:
            wrapper.detach()

    return _atomic_bytes(path, write)


def atomic_save_npz(path: str | Path, **arrays: Any) -> dict[str, Any]:
    return _atomic_bytes(path, lambda f: np.savez_compressed(f, **arrays))

