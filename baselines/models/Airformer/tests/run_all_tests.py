import importlib.util
import inspect
from pathlib import Path
import sys
import traceback



def _repo_root() -> "Path":
    """Locate the repository root (the folder that contains repo_paths.py)."""
    _here = Path(__file__).resolve()
    for _cand in _here.parents:
        if (_cand / "repo_paths.py").is_file():
            return _cand
    raise RuntimeError("repository root not found above %s" % _here)


ROOT = _repo_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TEST_DIR = Path(__file__).resolve().parent


def _load_module(path):
    name = "airformer_transfer_test_" + path.stem
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    total = 0
    failed = 0
    for path in sorted(TEST_DIR.glob("test_*.py")):
        if path.name == "test_smoke_artifacts.py":
            continue
        module = _load_module(path)
        for name, func in sorted(vars(module).items()):
            if name.startswith("test_") and callable(func):
                total += 1
                label = f"{path.name}::{name}"
                try:
                    if inspect.signature(func).parameters:
                        raise RuntimeError("run_all_tests supports zero-argument tests only")
                    func()
                    print(f"PASS {label}", flush=True)
                except Exception as exc:
                    failed += 1
                    print(f"FAIL {label}: {exc}", flush=True)
                    traceback.print_exc()
    print(f"RESULT passed={total - failed} failed={failed} total={total}", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
