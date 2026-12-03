import hashlib
import json
import tarfile
import argparse
from pathlib import Path




def _official_archive(name: str) -> Path:
    """Locate an official source archive (framework/official_archives by default)."""
    _root = _repo_root()
    for _base in (_root / "framework" / "official_archives", _root / "framework", _root):
        _cand = _base / name
        if _cand.exists():
            return _cand
    return _root / "framework" / "official_archives" / name


def _repo_root() -> "Path":
    """Locate the repository root (the folder that contains repo_paths.py)."""
    _here = Path(__file__).resolve()
    for _cand in _here.parents:
        if (_cand / "repo_paths.py").is_file():
            return _cand
    raise RuntimeError("repository root not found above %s" % _here)


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = _repo_root()
MANIFEST_PATH = ROOT / "OFFICIAL_PACKAGE_MANIFEST.json"
OFFICIAL_ROOT = ROOT / "_official"
ARCHIVE_PATH = _official_archive("AirFormer_official.tar.gz")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def python_files(source_root):
    return sorted(
        Path(source_root).rglob("*.py"),
        key=lambda p: p.relative_to(source_root).as_posix().casefold(),
    )


def source_tree_sha256(source_root):
    source_root = Path(source_root)
    digest = hashlib.sha256()
    for path in python_files(source_root):
        rel = path.relative_to(source_root).as_posix()
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def safe_extract_tar(archive_path, target_dir):
    target_dir = Path(target_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:*") as archive:
        for member in archive.getmembers():
            member_path = Path(member.name)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise RuntimeError(f"Unsafe archive member: {member.name}")
        archive.extractall(target_dir)


def resolve_official_airformer_root() -> Path:
    candidates = [
        ROOT / "_official" / "AirFormer",
        _repo_root() / "framework" / "spatiotemporal_baselines" / "_official" / "AirFormer",
    ]
    for candidate in candidates:
        if candidate.exists() and any(candidate.rglob("*.py")):
            return candidate.resolve()
    if ARCHIVE_PATH.exists():
        safe_extract_tar(ARCHIVE_PATH, OFFICIAL_ROOT)
        local = OFFICIAL_ROOT / "AirFormer"
        if local.exists():
            return local.resolve()
        candidates = [p for p in OFFICIAL_ROOT.iterdir() if p.is_dir()]
        if len(candidates) == 1:
            candidates[0].rename(local)
            return local.resolve()
    raise FileNotFoundError(
        "Cannot find official AirFormer source. Expected "
        "spatiotemporal_baselines/_official/AirFormer or AirFormer_official.tar.gz."
    )


def resolve_official_source():
    return resolve_official_airformer_root()


def build_manifest_row():
    source_root = resolve_official_source()
    entry_file = source_root / "src" / "models" / "airformer.py"
    row = {
        "model": "AirFormer",
        "archive": "AirFormer_official.tar.gz" if ARCHIVE_PATH.exists() else None,
        "archive_sha256": sha256_file(ARCHIVE_PATH) if ARCHIVE_PATH.exists() else None,
        "extracted_root": (
            str(source_root.relative_to(ROOT))
            if source_root.is_relative_to(ROOT)
            else str(source_root.relative_to(PROJECT_ROOT))
        ).replace("\\", "/"),
        "python_file_count": len(python_files(source_root)),
        "source_tree_sha256": source_tree_sha256(source_root),
        "official_entry_file": str(entry_file.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "official_entry_file_sha256": sha256_file(entry_file),
        "modified": False,
    }
    return row


def write_manifest(force=False):
    if MANIFEST_PATH.exists() and not force:
        raise FileExistsError(
            f"{MANIFEST_PATH} already exists. Pass --force to overwrite the official baseline manifest."
        )
    row = build_manifest_row()
    MANIFEST_PATH.write_text(json.dumps([row], indent=2, ensure_ascii=False), encoding="utf-8")
    return row


def load_manifest():
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"{MANIFEST_PATH} does not exist. Run official_integrity.py --initialize-manifest first."
        )
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def source_from_manifest(row):
    rel = Path(row["extracted_root"])
    candidate = ROOT / rel
    if candidate.exists():
        return candidate
    candidate = PROJECT_ROOT / rel
    if candidate.exists():
        return candidate
    return resolve_official_source()


def check_official_integrity():
    rows = load_manifest()
    if len(rows) != 1 or rows[0]["model"] != "AirFormer":
        raise RuntimeError("Invalid AirFormer manifest.")
    row = rows[0]
    if row.get("archive") and ARCHIVE_PATH.exists():
        current_archive = sha256_file(ARCHIVE_PATH)
        if current_archive != row["archive_sha256"]:
            raise RuntimeError("AirFormer official archive SHA256 changed.")
    source_root = source_from_manifest(row)
    current_tree = source_tree_sha256(source_root)
    current_entry = sha256_file(source_root / "src" / "models" / "airformer.py")
    if current_tree != row["source_tree_sha256"]:
        raise RuntimeError("AirFormer official source tree SHA256 changed.")
    if current_entry != row["official_entry_file_sha256"]:
        raise RuntimeError("AirFormer official model entry SHA256 changed.")
    return {
        "official_source_path": str(source_root),
        "python_file_count": len(python_files(source_root)),
        "source_tree_sha256": current_tree,
        "official_entry_file_sha256": current_entry,
        "modified": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--initialize-manifest", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.initialize_manifest:
        print(json.dumps(write_manifest(force=args.force), indent=2, ensure_ascii=False))
    print(json.dumps(check_official_integrity(), indent=2, ensure_ascii=False))
