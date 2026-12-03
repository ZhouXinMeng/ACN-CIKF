# --- repository bootstrap (keeps model/framework imports working) ---
import sys as _sys
from pathlib import Path as _Path

_root_dir = next((_c for _c in _Path(__file__).resolve().parents
                  if (_c / "repo_paths.py").is_file()), None)
if _root_dir is not None:
    if str(_root_dir) not in _sys.path:
        _sys.path.append(str(_root_dir))
    import repo_paths as _repo_paths

    _repo_paths.bootstrap()
# --- end bootstrap ---

import subprocess
import sys
from pathlib import Path



def _repo_root() -> "Path":
    """Locate the repository root (the folder that contains repo_paths.py)."""
    _here = Path(__file__).resolve()
    for _cand in _here.parents:
        if (_cand / "repo_paths.py").is_file():
            return _cand
    raise RuntimeError("repository root not found above %s" % _here)


ROOT = _repo_root()
cmd = [
    sys.executable,
    str(ROOT / "framework" / "fair_reselected_protocol.py"),
    "--adapter-file",
    str(Path(__file__).resolve().parent / "crosstres_fair_adapter.py"),
    "--adapter-class",
    "CrossTReSFairAdapter",
    "--model-name",
    "crosstres",
    "--display-name",
    "CrossTReS-Fair",
    "--output-dir",
    str(Path(__file__).resolve().parent / "results"),
    *sys.argv[1:],
]
raise SystemExit(subprocess.call(cmd, cwd=str(ROOT / "framework")))
