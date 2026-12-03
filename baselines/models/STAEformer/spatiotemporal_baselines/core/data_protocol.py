from dataclasses import dataclass, field
from pathlib import Path




def _repo_root() -> "Path":
    """Locate the repository root (the folder that contains repo_paths.py)."""
    _here = Path(__file__).resolve()
    for _cand in _here.parents:
        if (_cand / "repo_paths.py").is_file():
            return _cand
    raise RuntimeError("repository root not found above %s" % _here)


@dataclass
class SpatiotemporalProtocol:
    project_root: Path = _repo_root()
    data_root: Path = field(default_factory=_repo_root)
    source_cities: tuple = ("\u5b9c\u5bbe", "\u4f26\u6566", "\u6b66\u6c49")
    target_city: str = "\u5317\u4eac"
    lag: int = 24
    pre_len: int = 24
    train_start_month: int = 1
    train_months: int = 8
    val_months: int = 1
    test_months: int = 3
    pollutants: tuple = ("PM2.5", "PM10", "O3", "NO2")
    met_features: tuple = ("Pressure", "Temperature", "Humidity", "Wind_dir", "Wind_speed", "era5_tp_mm", "era5_rh", "era5_u10", "era5_v10")
    normalization: str = "source_global"
    timestamp_semantics: str = "local"
    seed: int = 2026
    pretrain_epochs: int = 50
    finetune_epochs: int = 50
    early_stop_patience: int = 10
    learning_rate: float = 5e-5
    ft_learning_rate: float = 1e-5
    huber_delta: float = 0.5
    batch_size: int = 16
    ft_batch_size: int = 8
    dist_threshold: float = 60.0

    @property
    def features(self):
        wind_cols = {"era5_u10", "era5_v10"}
        return list(self.pollutants) + [f for f in self.met_features if f not in wind_cols] + ["era5_u10", "era5_v10"]

    @property
    def var_dim(self):
        return len(self.pollutants)
