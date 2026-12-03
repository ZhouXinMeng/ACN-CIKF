import argparse
import hashlib
import json
import zipfile
from pathlib import Path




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


ALIGNED_ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = ALIGNED_ROOT / "OFFICIAL_PACKAGE_MANIFEST.json"
PROJECT_ROOT = ALIGNED_ROOT.parent
OFFICIAL_ROOT = ALIGNED_ROOT / "_official"


ARCHIVES = {
    "DASTNet": "DASTNet_official.zip",
    "STONE": "STONE_official.zip",
    "TESTAM": "TESTAM_official.zip",
    "TimeFilter": "TimeFilter_official.zip",
    "TimeXer": "TimeXer_official.zip",
    "TransGTR": "TransGTR_official.zip",
}


MODEL_TO_PACKAGE = {
    "dastnet": "DASTNet",
    "stone": "STONE",
    "testam": "TESTAM",
    "timefilter": "TimeFilter",
    "timexer": "TimeXer",
    "transgtr": "TransGTR",
    "staeformer": "STAEformer",
}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalise_relative_path(path):
    return str(path).replace("\\", "/")


def source_tree_hash_from_records(records):
    normalised = [(_normalise_relative_path(rel), file_hash) for rel, file_hash in records]
    normalised.sort(key=lambda item: item[0].casefold())
    payload = "\n".join(f"{rel}\n{file_hash}" for rel, file_hash in normalised)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest(), len(normalised)


def compute_source_tree_hash(root):
    root = Path(root)
    records = []
    for file_path in root.rglob("*.py"):
        rel = file_path.relative_to(root).as_posix()
        records.append((rel, sha256_file(file_path)))
    return source_tree_hash_from_records(records)


def _resolve_manifest_path(path_value):
    path = Path(path_value)
    if path.is_absolute():
        return path
    return MANIFEST_PATH.parent / path


def _archive_path(row):
    return _official_archive(row["archive"])


def _safe_extract_archive(archive_path, destination):
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as zf:
        for member in zf.infolist():
            member_path = Path(member.filename)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise RuntimeError(f"Unsafe path in official archive {archive_path}: {member.filename}")
        zf.extractall(destination)


def load_manifest():
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Missing official package manifest: {MANIFEST_PATH}")
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8-sig"))


def _selected_packages(models):
    if not models:
        return None
    selected = set()
    for item in models:
        key = str(item).strip()
        if not key:
            continue
        selected.add(MODEL_TO_PACKAGE.get(key.lower(), key))
    return {item.lower() for item in selected}


def _row_matches(row, selected):
    if selected is None:
        return True
    return row["model"].lower() in selected


def _legacy_incorrect_extract_path(row):
    legacy = ALIGNED_ROOT / row["model"]
    if legacy.exists() and legacy.is_dir():
        return legacy
    return None


def _ensure_source_exists(row):
    source_root = _resolve_manifest_path(row["extracted_root"])
    if source_root.exists() and any(source_root.rglob("*.py")):
        return source_root
    archive_path = _archive_path(row)
    if not archive_path.exists():
        raise FileNotFoundError(f"Missing official archive for {row['model']}: {archive_path}")
    _safe_extract_archive(archive_path, OFFICIAL_ROOT)
    if not source_root.exists() or not any(source_root.rglob("*.py")):
        legacy = _legacy_incorrect_extract_path(row)
        legacy_note = f" Found legacy incorrectly extracted directory: {legacy}." if legacy else ""
        raise FileNotFoundError(
            f"Archive {archive_path} did not create expected official source root {source_root}." + legacy_note
        )
    return source_root


def check_official_integrity(models=None):
    selected = _selected_packages(models)
    rows = []
    for row in load_manifest():
        if not _row_matches(row, selected):
            continue
        source_root = _ensure_source_exists(row)
        archive_path = _archive_path(row)
        # Archives are git-ignored local artefacts, so a clone normally carries
        # only the extracted trees.  When an archive is absent, verify the tree
        # alone instead of failing the run.
        archive_available = archive_path.exists()
        current_archive_hash = sha256_file(archive_path) if archive_available else None
        current_tree_hash, py_count = compute_source_tree_hash(source_root)
        archive_modified = archive_available and current_archive_hash != row["archive_sha256"]
        source_modified = current_tree_hash != row["source_tree_sha256"] or py_count != int(row["python_file_count"])
        checked = dict(row)
        checked["official_source_path"] = str(source_root)
        checked["archive_path"] = str(archive_path)
        checked["archive_available"] = archive_available
        checked["current_archive_sha256"] = current_archive_hash
        checked["current_python_file_count"] = py_count
        checked["current_source_tree_sha256"] = current_tree_hash
        checked["archive_modified"] = bool(archive_modified)
        checked["source_modified"] = bool(source_modified)
        checked["modified"] = bool(archive_modified or source_modified)
        legacy = _legacy_incorrect_extract_path(row)
        if legacy is not None:
            checked["legacy_incorrectly_extracted_dir"] = str(legacy)
            checked["expected_official_source_dir"] = str(source_root)
        rows.append(checked)
    if selected is not None and not rows:
        raise KeyError(f"No official package manifest rows matched: {sorted(selected)}")
    modified_rows = [row for row in rows if row["modified"]]
    if modified_rows:
        details = "; ".join(
            f"{row['model']} archive_expected={row['archive_sha256']} archive_current={row['current_archive_sha256']} "
            f"tree_expected={row['source_tree_sha256']} tree_current={row['current_source_tree_sha256']}"
            for row in modified_rows
        )
        raise RuntimeError(f"Official package/source integrity check failed: {details}")
    return rows


def log_integrity_rows(rows, logger, prefix="[Official Integrity]"):
    for row in rows:
        if row.get("legacy_incorrectly_extracted_dir"):
            logger.log(
                "[Warning] Found legacy incorrectly extracted directory: "
                f"{row['legacy_incorrectly_extracted_dir']} Expected: {row['expected_official_source_dir']}"
            )
        logger.log(
            f"{prefix} package={row['model']} archive={row['archive']} source={row['extracted_root']} "
            f"python_files={row['current_python_file_count']} "
            f"archive_hash={row['current_archive_sha256']} tree_hash={row['current_source_tree_sha256']} "
            f"modified={row['modified']}"
        )


def build_manifest_rows(models=None):
    selected = _selected_packages(models)
    rows = []
    for model, archive_name in ARCHIVES.items():
        if selected is not None and model.lower() not in selected:
            continue
        archive_path = _official_archive(archive_name)
        extracted_root = Path("_official") / model
        source_root = ALIGNED_ROOT / extracted_root
        if not archive_path.exists():
            raise FileNotFoundError(f"Missing official archive: {archive_path}")
        if not source_root.exists() or not any(source_root.rglob("*.py")):
            _safe_extract_archive(archive_path, OFFICIAL_ROOT)
        tree_hash, py_count = compute_source_tree_hash(source_root)
        rows.append({
            "model": model,
            "archive": archive_name,
            "archive_sha256": sha256_file(archive_path),
            "extracted_root": extracted_root.as_posix(),
            "python_file_count": py_count,
            "source_tree_sha256": tree_hash,
            "modified": False,
        })
    return rows


def write_manifest(models=None):
    rows = build_manifest_rows(models=models)
    MANIFEST_PATH.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return rows


def main():
    parser = argparse.ArgumentParser(description="Check official package archive and source-tree integrity.")
    parser.add_argument("--models", default="", help="Comma-separated package/model names to check.")
    parser.add_argument("--refresh", action="store_true", help="Rewrite OFFICIAL_PACKAGE_MANIFEST.json using relative paths.")
    args = parser.parse_args()
    models = [item.strip() for item in args.models.split(",") if item.strip()] or None
    rows = write_manifest(models) if args.refresh else check_official_integrity(models)
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
