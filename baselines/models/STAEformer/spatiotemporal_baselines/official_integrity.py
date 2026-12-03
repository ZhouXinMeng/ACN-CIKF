import argparse
import hashlib
import json
import tarfile
import zipfile
from pathlib import Path


def _official_archive(name: str) -> Path:
    """Locate an official source archive (framework/official_archives by default)."""
    _root = _repo_root()
    for _base in (_root / "framework" / "official_archives", _root / "framework", _root):
        _cand = _base / name
        if _cand.exists():
            return _cand
    return _root / "framework" / "official_archives" / name


ROOT = Path(__file__).resolve().parent

def _repo_root() -> "Path":
    """Locate the repository root (the folder that contains repo_paths.py)."""
    _here = Path(__file__).resolve()
    for _cand in _here.parents:
        if (_cand / "repo_paths.py").is_file():
            return _cand
    raise RuntimeError("repository root not found above %s" % _here)


PROJECT_ROOT = ROOT.parent
OFFICIAL_ROOT = ROOT / '_official'
MANIFEST_PATH = ROOT / 'OFFICIAL_PACKAGE_MANIFEST.json'

ARCHIVES = {
    'AirFormer': 'AirFormer_official.tar.gz',
    'STAEformer': 'STAEformer_official.zip',
    'TESTAM': 'TESTAM_official.zip',
    'STONE': 'STONE_official.zip',
}

MODEL_ALIASES = {
    'airformer': 'AirFormer',
    'staeformer': 'STAEformer',
    'testam': 'TESTAM',
    'stone': 'STONE',
}


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _normalise_rel(path):
    return str(path).replace('\\', '/')


def source_tree_hash_from_records(records):
    items = [(_normalise_rel(rel), digest) for rel, digest in records]
    items.sort(key=lambda x: x[0].casefold())
    payload = '\n'.join(f'{rel}\n{digest}' for rel, digest in items)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest(), len(items)


def compute_source_tree_hash(root):
    root = Path(root)
    records = []
    for py in root.rglob('*.py'):
        records.append((py.relative_to(root).as_posix(), sha256_file(py)))
    return source_tree_hash_from_records(records)


def _safe_members_tar(tf):
    for member in tf.getmembers():
        member_path = Path(member.name)
        if member_path.is_absolute() or '..' in member_path.parts:
            raise RuntimeError(f'Unsafe path in tar archive: {member.name}')


def _safe_members_zip(zf):
    for member in zf.infolist():
        member_path = Path(member.filename)
        if member_path.is_absolute() or '..' in member_path.parts:
            raise RuntimeError(f'Unsafe path in zip archive: {member.filename}')


def safe_extract_archive(archive_path, destination):
    archive_path = Path(archive_path)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    suffixes = ''.join(archive_path.suffixes).lower()
    if suffixes.endswith('.tar.gz') or suffixes.endswith('.tgz'):
        with tarfile.open(archive_path, 'r:gz') as tf:
            _safe_members_tar(tf)
            tf.extractall(destination)
    else:
        with zipfile.ZipFile(archive_path) as zf:
            _safe_members_zip(zf)
            zf.extractall(destination)


def load_manifest():
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f'Missing manifest: {MANIFEST_PATH}')
    return json.loads(MANIFEST_PATH.read_text(encoding='utf-8-sig'))


def _selected(models):
    if not models:
        return None
    out = set()
    for item in models:
        key = str(item).strip()
        if key:
            out.add(MODEL_ALIASES.get(key.lower(), key).lower())
    return out


def _resolve_root(row):
    p = Path(row['extracted_root'])
    return p if p.is_absolute() else ROOT / p


def _archive_path(row):
    return _official_archive(row['archive'])


def ensure_source(row):
    source_root = _resolve_root(row)
    if source_root.exists() and any(source_root.rglob('*.py')):
        return source_root
    archive = _archive_path(row)
    if not archive.exists():
        raise FileNotFoundError(f'Missing official archive: {archive}')
    safe_extract_archive(archive, OFFICIAL_ROOT)
    if not source_root.exists() or not any(source_root.rglob('*.py')):
        raise FileNotFoundError(f'Archive {archive} did not create expected source root {source_root}')
    return source_root


def check_official_integrity(models=None):
    selected = _selected(models)
    rows = []
    for row in load_manifest():
        if selected is not None and row['model'].lower() not in selected:
            continue
        source_root = ensure_source(row)
        _archive_file = _archive_path(row)
        archive_hash = sha256_file(_archive_file) if Path(_archive_file).is_file() else None
        tree_hash, py_count = compute_source_tree_hash(source_root)
        checked = dict(row)
        checked.update({
            'official_source_path': str(source_root),
            'current_archive_sha256': archive_hash,
            'current_source_tree_sha256': tree_hash,
            'current_python_file_count': py_count,
            'archive_verified': archive_hash is not None,
            'archive_modified': (archive_hash is not None
                                 and archive_hash != row['archive_sha256']),
            'source_modified': tree_hash != row['source_tree_sha256'] or py_count != int(row['python_file_count']),
        })
        checked['modified'] = checked['archive_modified'] or checked['source_modified']
        rows.append(checked)
    if selected is not None and not rows:
        raise KeyError(f'No manifest rows matched {sorted(selected)}')
    bad = [r for r in rows if r['modified']]
    if bad:
        detail = '; '.join(f"{r['model']} archive={r['current_archive_sha256']} tree={r['current_source_tree_sha256']}" for r in bad)
        raise RuntimeError(f'Official source integrity failed: {detail}')
    return rows


def build_manifest_rows(models=None):
    selected = _selected(models)
    rows = []
    for model, archive_name in ARCHIVES.items():
        if selected is not None and model.lower() not in selected:
            continue
        archive = _official_archive(archive_name)
        if not archive.exists():
            raise FileNotFoundError(f'Missing archive: {archive}')
        rel_root = Path('_official') / model
        source_root = ROOT / rel_root
        if not source_root.exists() or not any(source_root.rglob('*.py')):
            safe_extract_archive(archive, OFFICIAL_ROOT)
        tree_hash, py_count = compute_source_tree_hash(source_root)
        rows.append({
            'model': model,
            'archive': archive_name,
            'archive_sha256': sha256_file(archive),
            'extracted_root': rel_root.as_posix(),
            'python_file_count': py_count,
            'source_tree_sha256': tree_hash,
            'modified': False,
        })
    return rows


def write_manifest(models=None):
    rows = build_manifest_rows(models)
    MANIFEST_PATH.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', default='')
    parser.add_argument('--refresh', action='store_true')
    args = parser.parse_args()
    models = [x.strip() for x in args.models.split(',') if x.strip()] or None
    rows = write_manifest(models) if args.refresh else check_official_integrity(models)
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
