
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

def _repo_root() -> "Path":
    """Locate the repository root (the folder that contains repo_paths.py)."""
    _here = Path(__file__).resolve()
    for _cand in _here.parents:
        if (_cand / "repo_paths.py").is_file():
            return _cand
    raise RuntimeError("repository root not found above %s" % _here)


import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = _repo_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Airformer.trainers.airformer_trainer import AirFormerTrainer


def parse_args():
    parser = argparse.ArgumentParser(description="Run the independent AirFormer transfer baseline.")
    parser.add_argument("--experiment_mode", default="multisource_pretrain_finetune", choices=["multisource_pretrain_finetune"])
    parser.add_argument("--run_tag", default="AIRFORMER_TRANSFER")
    parser.add_argument("--source_cities", default="\u5b9c\u5bbe,\u4f26\u6566,\u6b66\u6c49")
    parser.add_argument("--target_city", default="\u5317\u4eac")
    parser.add_argument("--lag", type=int, default=24)
    parser.add_argument("--pre_len", type=int, default=24)
    parser.add_argument("--pretrain_epochs", type=int, default=50)
    parser.add_argument("--finetune_epochs", type=int, default=50)
    parser.add_argument("--early_stop_patience", type=int, default=10)
    parser.add_argument("--early_stop_min_delta", type=float, default=0.0)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--ft_batch_size", type=int, default=8)
    parser.add_argument("--normalization", default="source_global")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--training_protocol", default="official", choices=["official", "aligned_huber"])
    parser.add_argument("--dartboard", default="50_200")
    parser.add_argument("--weather_category_mode", default="constant_available_unknown")
    parser.add_argument("--timestamp_semantics", default="local")
    parser.add_argument("--allow_history_cross_split", action="store_true")
    parser.add_argument("--force_rebuild_cache", action="store_true")
    parser.add_argument("--cache_mismatch", default="rebuild", choices=["rebuild", "error"])
    parser.add_argument("--debug_validate_every_batch", action="store_true")
    parser.add_argument("--eval_mc_samples", type=int, default=10)
    parser.add_argument("--max_epochs_override", type=int, default=0)
    parser.add_argument("--pretrain_max_batches", type=int, default=0)
    parser.add_argument("--finetune_max_batches", type=int, default=0)
    parser.add_argument("--val_max_batches", type=int, default=0)
    parser.add_argument("--test_max_batches", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    trainer = AirFormerTrainer(args)
    trainer.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
