from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path



def _repo_root() -> "Path":
    """Locate the repository root (the folder that contains repo_paths.py)."""
    _here = Path(__file__).resolve()
    for _cand in _here.parents:
        if (_cand / "repo_paths.py").is_file():
            return _cand
    raise RuntimeError("repository root not found above %s" % _here)


@dataclass(frozen=True)
class TransGTRAirQualityConfig:
    seed: int = 2026
    lag: int = 24
    pre_len: int = 24
    input_dim: int = 13
    pollutant_count: int = 4
    source_cities: tuple[str, ...] = ()
    target_city: str = ""
    batch_size: int = 1
    lr: float = 5e-4
    weight_decay: float = 1e-5
    degree_reg: float = 0.1
    coral_reg: float = 0.001
    distill_reg: float = 1.0
    reconstruction_reg: float = 0.001
    gradient_clip: float = 3.0
    official_patch_size: int = 12
    virtual_history_length: int = 864
    virtual_repeat_factor: int = 36
    official_num_token: int = 72
    embed_dim: int = 96
    num_heads: int = 4
    mlp_ratio: int = 4
    dropout: float = 0.3
    mask_ratio: float = 0.75
    encoder_depth: int = 3
    decoder_depth: int = 1
    gwn_blocks: int = 4
    gwn_layers: int = 3
    gwn_kernel_size: int = 2
    output_layout: str = "horizon_major"
    run_tag: str = "TRANSGTR_PHASE2_MINIMAL_SMOKE"


def project_root_from_here() -> Path:
    return _repo_root()


def candidate_root_from_here() -> Path:
    return Path(__file__).resolve().parents[2]

