from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile




def _repo_root() -> "Path":
    """Locate the repository root (the folder that contains repo_paths.py)."""
    _here = Path(__file__).resolve()
    for _cand in _here.parents:
        if (_cand / "repo_paths.py").is_file():
            return _cand
    raise RuntimeError("repository root not found above %s" % _here)


def _official_archive(name: str) -> Path:
    """Locate an official source archive (framework/official_archives by default)."""
    _root = _repo_root()
    for _base in (_root / "framework" / "official_archives", _root / "framework", _root):
        _cand = _base / name
        if _cand.exists():
            return _cand
    return _root / "framework" / "official_archives" / name


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
OFFICIAL_ROOT = ROOT / "_official"
MANIFEST_PATH = ROOT / "OFFICIAL_PACKAGE_MANIFEST.json"


class OfficialIntegrityError(RuntimeError):
    pass

ARCHIVES = {
    "MTPB": ["MTPB-master.zip", "MTPB.zip"],
    "FEPCross": ["FEPCross-master.zip", "FEPCross.zip"],
    "ST-GFSL": ["ST-GFSL-main.zip", "ST-GFSL.zip"],
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tree(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    files = sorted(path.rglob("*.py"), key=lambda p: p.relative_to(path).as_posix().casefold())
    for file in files:
        rel = file.relative_to(path).as_posix().casefold()
        h.update(rel.encode("utf-8"))
        h.update(file.read_bytes())
    return h.hexdigest(), len(files)


def find_archive(model: str) -> Path | None:
    for name in ARCHIVES[model]:
        p = _official_archive(name)
        if p.exists():
            return p
    return None


def _safe_extract_zip(archive: Path, target: Path) -> None:
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            member = Path(info.filename)
            if member.is_absolute() or ".." in member.parts:
                raise RuntimeError(f"Unsafe archive member: {info.filename}")
        zf.extractall(target)


def ensure_extracted(model: str) -> Path | None:
    out = OFFICIAL_ROOT / model
    if out.exists() and any(out.rglob("*.py")):
        return out
    archive = find_archive(model)
    if archive is None:
        return None
    tmp = OFFICIAL_ROOT / f"{model}_tmp"
    if tmp.exists():
        import shutil
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    _safe_extract_zip(archive, tmp)
    dirs = [p for p in tmp.iterdir() if p.is_dir()]
    src = dirs[0] if len(dirs) == 1 else tmp
    if out.exists():
        import shutil
        shutil.rmtree(out)
    import shutil
    shutil.move(str(src), str(out))
    if tmp.exists():
        shutil.rmtree(tmp)
    return out


def build_manifest(force: bool = False) -> list[dict]:
    if MANIFEST_PATH.exists() and not force:
        raise FileExistsError(f"{MANIFEST_PATH} exists; pass --force to overwrite.")
    rows = []
    OFFICIAL_ROOT.mkdir(parents=True, exist_ok=True)
    for model in ARCHIVES:
        archive = find_archive(model)
        source = ensure_extracted(model)
        if archive is None or source is None:
            raise OfficialIntegrityError(f"Official archive for {model} is missing.")
        tree_hash, py_count = sha256_tree(source)
        entry = next(iter(sorted(source.rglob("*.py"), key=lambda p: p.as_posix().casefold())), None)
        rows.append({
            "model": model,
            "archive": archive.name,
            "archive_sha256": sha256_file(archive),
            "extracted_root": f"_official/{model}",
            "python_file_count": py_count,
            "python_tree_sha256": tree_hash,
            "entry_file": entry.relative_to(source).as_posix() if entry else "",
            "entry_file_sha256": sha256_file(entry) if entry else "",
        })
    MANIFEST_PATH.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows


def load_manifest() -> list[dict]:
    if not MANIFEST_PATH.exists():
        raise OfficialIntegrityError(
            f"Official package manifest is missing: {MANIFEST_PATH}. "
            "Initialize it explicitly with "
            "`python crosscity_transfer_baselines/official_integrity.py --initialize-manifest`."
        )
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def check_official_integrity(models: list[str] | None = None) -> list[dict]:
    manifest = load_manifest()
    selected = set(models) if models else None
    results = []
    for row in manifest:
        model = row["model"]
        if selected and model not in selected:
            continue
        if row.get("status") == "missing_official_archive":
            raise OfficialIntegrityError(f"Official archive for {model} is missing.")
        archive = _official_archive(row["archive"])
        source = ROOT / row["extracted_root"]
        if not source.exists():
            raise OfficialIntegrityError(
                f"Official source directory is missing for {model}: {source}. "
                "Do not auto-refresh official integrity during training; "
                "extract and initialize the manifest explicitly."
            )
        # Archives are git-ignored local artefacts, so a clone normally carries
        # only the extracted trees.  When an archive is absent, verify the tree
        # alone instead of failing the run.
        archive_available = archive.exists()
        archive_hash = sha256_file(archive) if archive_available else None
        tree_hash, py_count = sha256_tree(source)
        entry_file = source / row.get("entry_file", "")
        entry_hash = sha256_file(entry_file) if entry_file.exists() else ""
        modified = (
            (archive_available and archive_hash != row["archive_sha256"])
            or tree_hash != row["python_tree_sha256"]
            or py_count != row["python_file_count"]
            or entry_hash != row.get("entry_file_sha256", entry_hash)
        )
        result = {
            "model": model,
            "official_source_path": str(source.resolve()),
            "archive_available": archive_available,
            "archive_sha256": archive_hash,
            "python_file_count": py_count,
            "python_tree_sha256": tree_hash,
            "entry_file_sha256": entry_hash,
            "modified": modified,
        }
        results.append(result)
        if modified:
            raise OfficialIntegrityError(f"Official source integrity failed for {model}: {result}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--initialize-manifest", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--models", default="")
    args = parser.parse_args()
    if args.initialize_manifest:
        rows = build_manifest(force=args.force)
    else:
        models = [m.strip() for m in args.models.split(",") if m.strip()] or None
        rows = check_official_integrity(models)
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
