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


PROJECT_ROOT = _repo_root()

# Per-city inputs are expected under ``<PROJECT_ROOT>/data/<city>/``.  That tree
# is not tracked by git (see .gitignore) and has to be supplied before running.
DATA_ROOT = PROJECT_ROOT
CROSSCITY_ROOT = Path(__file__).resolve().parents[1]


POLLUTANTS = ("PM2.5", "PM10", "O3", "NO2")
MET_FEATURES = (
    "Pressure",
    "Temperature",
    "Humidity",
    "Wind_dir",
    "Wind_speed",
    "era5_tp_mm",
    "era5_rh",
    "era5_u10",
    "era5_v10",
)
FEATURES = POLLUTANTS + MET_FEATURES


@dataclass(frozen=True)
class CrossCityProtocol:
    source_cities: tuple[str, ...] = ("宜宾", "伦敦", "武汉")
    target_city: str = "北京"
    lag: int = 24
    pre_len: int = 24
    features: tuple[str, ...] = FEATURES
    pollutants: tuple[str, ...] = POLLUTANTS
    source_train_months: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8)
    source_val_months: tuple[int, ...] = (9,)
    target_train_months: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8)
    target_val_months: tuple[int, ...] = (9,)
    target_test_months: tuple[int, ...] = (10, 11, 12)
    normalization: str = "source_global"
    graph_mode: str = "distance_gaussian_knn"
    graph_k: int = 8
    seed: int = 2026

    @property
    def input_dim(self) -> int:
        return len(self.features)

    @property
    def output_dim(self) -> int:
        return len(self.pollutants)


STATUS_IMPLEMENTATION_PENDING = "implementation_pending"
STATUS_PENDING_OFFICIAL_INTEGRATION = "implementation_pending_official_model_integration"
STATUS_PENDING_PROTOCOL_VALIDATION = "implementation_pending_protocol_validation"
STATUS_PENDING_FINAL_VALIDATION = "implementation_pending_final_validation"
STATUS_PENDING_MOMENTUM_EVAL_VALIDATION = "implementation_pending_momentum_eval_validation"
STATUS_PENDING_META_VALIDATION_ISOLATION = "implementation_pending_meta_validation_isolation"
STATUS_MISSING_ARCHIVE = "missing_official_archive"
STATUS_SUPPORTED_MTPB = "supported_multisource_pattern_bank_transfer"
STATUS_SUPPORTED_FEPCROSS = "supported_multisource_frequency_pretrain_finetune"
STATUS_SUPPORTED_STGFSL = "supported_multisource_meta_train_finetune"
STATUS_UNSUPPORTED_CONTRACT = "unsupported_incomplete_official_contract"
STATUS_UNSUPPORTED_PARAMETER_GENERATION = "unsupported_parameter_generation_not_active"
STATUS_UNSUPPORTED_MULTIVARIATE = "unsupported_multivariate_adaptation_failed"
STATUS_UNSUPPORTED_INPUT_CONTRACT = "unsupported_official_input_contract"
STATUS_UNSUPPORTED_OUTPUT_CONTRACT = "unsupported_official_output_contract"
STATUS_UNSUPPORTED_TRAINING_PIPELINE = "unsupported_incomplete_official_training_pipeline"
STATUS_UNSUPPORTED_GRAPH_CONTRACT = "unsupported_official_graph_contract"
