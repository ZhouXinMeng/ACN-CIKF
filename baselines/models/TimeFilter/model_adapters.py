import importlib
import importlib.util
import inspect
import json
import shutil
import sys
import zipfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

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




PROJECT_ROOT = _repo_root()
ALIGNED_ROOT = Path(__file__).resolve().parent
OFFICIAL_ROOT = ALIGNED_ROOT / "_official"


FULL_OFFICIAL_ARCHIVES = {
    "dastnet": ("DASTNet", "DASTNet_official.zip"),
    "stone": ("STONE", "STONE_official.zip"),
    "testam": ("TESTAM", "TESTAM_official.zip"),
    "timefilter": ("TimeFilter", "TimeFilter_official.zip"),
    "timexer": ("TimeXer", "TimeXer_official.zip"),
    "transgtr": ("TransGTR", "TransGTR_official.zip"),
}


MODEL_STATUSES = {
    "timexer": "supported",
    "timefilter": "supported",
    "testam": "unsupported_without_model_change",
    "transgtr": "unsupported_without_model_change",
    "dastnet": "unsupported_for_3source_1target_without_model_change",
    "stone": "ood_protocol_only_not_implemented",
    "staeformer": "unsupported_without_model_change",
}


UNSUPPORTED_OFFICIAL_MODELS = {
    "testam": (
        "Official TESTAM has only a partial scaffold in aligned_baselines/trainers/testam_trainer.py; it is not an "
        "exact official trainer yet, and its node-specific parameters make the current three-source mixed-city "
        "transfer protocol invalid without a defined migration rule."
    ),
    "transgtr": (
        "Official TransGTR is a staged pairwise transfer pipeline requiring TSFormer long-history pkl/index/scaler "
        "files and hard-coded dataset registry resolution. The old transgtr_gwnet substitute is disabled."
    ),
    "transgtr_gwnet": "Removed: this was a custom Graph WaveNet substitute and must not be reported as TransGTR.",
    "dastnet": (
        "Official DASTNet is fixed to three PEMS domains with node2vec and a 3-class domain classifier; "
        "three sources plus Beijing would require changing official model logic."
    ),
    "stone": (
        "Official KnowAir STONE is an OOD node/time protocol requiring Frechet spatial semantic embeddings and "
        "observed/unobserved node splits, not the main source-pretrain/target-finetune runner."
    ),
    "staeformer": (
        "The previous adapter was a local reimplementation with core embeddings disabled. Official STAEformer needs "
        "a fixed-node transfer rule before it can be used in this mixed-city protocol."
    ),
}


SUPPORTED_MODELS = {
    "timexer": None,
    "timefilter": None,
}


def _safe_extract_archive(archive_path, destination):
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as zf:
        for member in zf.infolist():
            member_path = Path(member.filename)
            if member_path.is_absolute() or ".." in member_path.parts:
                raise RuntimeError(f"Unsafe path in official archive {archive_path}: {member.filename}")
        zf.extractall(destination)


def ensure_full_official_sources(package):
    key = package.lower()
    if key not in FULL_OFFICIAL_ARCHIVES:
        raise ValueError(f"Unknown official package: {package}")
    folder_name, archive_name = FULL_OFFICIAL_ARCHIVES[key]
    target = OFFICIAL_ROOT / folder_name
    archive = _official_archive(archive_name)
    if not archive.exists():
        raise FileNotFoundError(f"Missing official archive: {archive}")
    if target.exists() and any(target.rglob("*.py")):
        return target
    _safe_extract_archive(archive, OFFICIAL_ROOT)
    if not target.exists():
        raise FileNotFoundError(f"Archive {archive} did not create expected root {target}")
    return target


@contextmanager
def official_import_context(package_root):
    package_root = str(Path(package_root))
    prefixes = (
        "models", "layers", "utils", "data_provider", "exp", "model", "engine", "util", "train",
        "src", "Knowair",
    )
    old_modules = {
        name: module
        for name, module in sys.modules.items()
        if name in prefixes or any(name.startswith(prefix + ".") for prefix in prefixes)
    }
    for name in list(old_modules):
        del sys.modules[name]
    sys.path.insert(0, package_root)
    try:
        yield
    finally:
        if sys.path and sys.path[0] == package_root:
            sys.path.pop(0)
        for name in list(sys.modules):
            if name in prefixes or any(name.startswith(prefix + ".") for prefix in prefixes):
                del sys.modules[name]
        sys.modules.update(old_modules)


def import_official_class(package, module_name, attr_name):
    package_root = ensure_full_official_sources(package)
    with official_import_context(package_root):
        module = importlib.import_module(module_name)
        cls = getattr(module, attr_name)
        source_file = inspect.getsourcefile(cls)
    return cls, Path(source_file).resolve() if source_file else None


def require_python_packages(packages, install_command):
    missing = [name for name in packages if importlib.util.find_spec(name) is None]
    if missing:
        raise ImportError(
            "Missing required Python package(s) for official TimeXer: "
            + ", ".join(missing)
            + f". Install them in the active environment, for example: {install_command}"
        )


def check_timexer_dependencies():
    require_python_packages(
        ["reformer_pytorch", "einops"],
        "pip install reformer-pytorch einops",
    )


def _safe_patch_len(seq_len, requested):
    requested = max(1, int(requested))
    if seq_len % requested == 0:
        return requested
    for value in range(min(requested, seq_len), 0, -1):
        if seq_len % value == 0:
            return value
    return 1


def _adapter_output(prediction, aux_losses=None, extra_outputs=None):
    return {
        "prediction": prediction,
        "aux_losses": aux_losses or {},
        "extra_outputs": extra_outputs or {},
    }


def _apply_node_mask(prediction, mask):
    return prediction * mask.view(mask.shape[0], mask.shape[1], 1, 1)


def flatten_valid_nodes(x, mask):
    """Flatten [B, N, C, L] to official-model samples and keep only mask > 0 nodes."""
    batch_size, num_nodes, channels, length = x.shape
    flat_x = (
        x.permute(0, 1, 3, 2)
        .contiguous()
        .reshape(batch_size * num_nodes, length, channels)
    )
    valid_nodes = mask.reshape(-1) > 0
    if not torch.any(valid_nodes):
        raise RuntimeError("Batch contains no valid stations.")
    return flat_x[valid_nodes], valid_nodes, batch_size, num_nodes


def scatter_valid_predictions(valid_prediction, valid_nodes, batch_size, num_nodes, pred_len, var_dim, reference):
    """Scatter [Nvalid, pred_len, var_dim] back to [B, N, var_dim, pred_len]."""
    flat_output = reference.new_zeros(batch_size * num_nodes, pred_len, var_dim)
    flat_output[valid_nodes] = valid_prediction
    return (
        flat_output
        .reshape(batch_size, num_nodes, pred_len, var_dim)
        .permute(0, 1, 3, 2)
        .contiguous()
    )


def _valid_node_count(valid_nodes):
    return int(valid_nodes.sum().item())


class OfficialAdapterBase(nn.Module):
    official_package = None
    official_module = None
    official_class_name = None
    official_source_file = None

    def __init__(self):
        super().__init__()
        self._valid_node_filtering_logged = False

    def log_valid_node_filtering_once(self, mask, extra_message=None):
        if self._valid_node_filtering_logged:
            return
        batch_size, num_nodes = mask.shape
        valid_per_sample = mask.gt(0).sum(dim=1).detach().cpu().tolist()
        padded_per_sample = [int(num_nodes - count) for count in valid_per_sample]
        valid_sequences = int(mask.gt(0).sum().item())
        print(
            "[Valid Node Filtering] "
            f"batch_size={batch_size} "
            f"padded_nodes_per_sample={padded_per_sample} "
            f"valid_node_sequences={valid_sequences} "
            f"total_node_slots={batch_size * num_nodes}",
            flush=True,
        )
        if extra_message:
            print(extra_message, flush=True)
        self._valid_node_filtering_logged = True

    def adapter_parameter_names(self):
        official_prefix = "models." if isinstance(getattr(self, "models", None), nn.ModuleList) else "model."
        return [name for name, _ in self.named_parameters() if not name.startswith(official_prefix)]

    def official_parameter_count(self):
        modules = getattr(self, "models", None)
        if modules is None:
            modules = getattr(self, "model", None)
        if modules is None:
            return 0
        return sum(p.numel() for p in modules.parameters())


class TimeXerAdapter(OfficialAdapterBase):
    official_package = "TimeXer"
    official_module = "models.TimeXer"
    official_class_name = "Model"

    def __init__(self, input_dim, var_dim, lag, pre_len, d_model=64, d_ff=256, n_heads=4, e_layers=2, dropout=0.1, patch_len=6):
        super().__init__()
        check_timexer_dependencies()
        TimeXerModel, source_file = import_official_class("timexer", "models.TimeXer", "Model")
        self.official_source_file = source_file
        patch_len = _safe_patch_len(lag, patch_len)
        configs = SimpleNamespace(
            task_name="long_term_forecast",
            features="M",
            seq_len=lag,
            pred_len=pre_len,
            enc_in=input_dim,
            d_model=d_model,
            embed="timeF",
            freq="h",
            dropout=dropout,
            factor=3,
            n_heads=n_heads,
            d_ff=d_ff,
            e_layers=e_layers,
            activation="gelu",
            use_norm=True,
            patch_len=patch_len,
        )
        self.input_dim = int(input_dim)
        self.var_dim = int(var_dim)
        self.pre_len = int(pre_len)
        self.model = TimeXerModel(configs)

    def forward(self, x, future_x, adj_mx, edge_index, edge_attr, mask, edge_mask, hist_time=None, dec_time=None, dec_x=None, target=None, city_ids=None):
        batch_size, num_nodes, input_dim, lag = x.shape
        node_x, valid_nodes, batch_size, num_nodes = flatten_valid_nodes(x, mask)
        valid_count = _valid_node_count(valid_nodes)
        self.log_valid_node_filtering_once(mask)
        if hist_time is None:
            raise ValueError("TimeXer requires real x_mark_enc derived from timestamps.")
        flat_x_mark = (
            hist_time[:, None, :, :4]
            .expand(batch_size, num_nodes, lag, 4)
            .contiguous()
            .reshape(batch_size * num_nodes, lag, 4)
        )
        x_mark = flat_x_mark[valid_nodes]
        if dec_x is None:
            x_dec = node_x.new_zeros((valid_count, self.pre_len, input_dim))
        else:
            flat_dec_x = (
                dec_x.permute(0, 1, 3, 2)
                .contiguous()
                .reshape(batch_size * num_nodes, dec_x.shape[-1], input_dim)
            )
            x_dec = flat_dec_x[valid_nodes]
        if dec_time is None:
            x_mark_dec = node_x.new_zeros((valid_count, x_dec.shape[1], 4))
        else:
            flat_dec_mark = (
                dec_time[:, None, :, :4]
                .expand(batch_size, num_nodes, dec_time.shape[1], 4)
                .contiguous()
                .reshape(batch_size * num_nodes, dec_time.shape[1], 4)
            )
            x_mark_dec = flat_dec_mark[valid_nodes]
        assert node_x.shape[0] == x_mark.shape[0] == x_dec.shape[0] == x_mark_dec.shape[0] == valid_count
        valid_out = self.model(node_x, x_mark, x_dec, x_mark_dec)
        if valid_out.shape[1] != self.pre_len:
            raise RuntimeError(f"TimeXer official output length {valid_out.shape[1]} != pre_len {self.pre_len}")
        valid_out = valid_out[..., :self.var_dim]
        assert valid_out.shape[0] == valid_count
        out = scatter_valid_predictions(valid_out, valid_nodes, batch_size, num_nodes, self.pre_len, self.var_dim, x)
        assert out.shape == (batch_size, num_nodes, self.var_dim, self.pre_len)
        return _adapter_output(
            _apply_node_mask(out, mask),
            aux_losses={},
            extra_outputs={
                "features": "M",
                "valid_node_sequences": valid_count,
                "total_node_slots": batch_size * num_nodes,
            },
        )


def official_timefilter_mask(seq_len, c_out, patch_len, device=None, dtype=torch.float32):
    # Adapter-side exact translation of TimeFilter/exp/exp_long_term_forecasting.py::_get_mask.
    L = int(seq_len) * int(c_out) // int(patch_len)
    N = int(seq_len) // int(patch_len)
    masks = []
    arange = torch.arange(L, device=device)
    for k in range(L):
        S = ((arange % N == k % N) & (arange != k)).to(dtype=dtype)
        T = ((arange >= k // N * N) & (arange < k // N * N + N) & (arange != k)).to(dtype=dtype)
        ST = torch.ones(L, device=device, dtype=dtype) - S - T
        ST[k] = 0.0
        masks.append(torch.stack([S, T, ST], dim=0))
    return torch.stack(masks, dim=0)


def validate_timefilter_mask_against_official(seq_len, c_out, patch_len, device):
    package_root = ensure_full_official_sources("timefilter")
    with official_import_context(package_root):
        # TimeFilter's exp module imports optional dataset utilities before _get_mask is available.
        # _get_mask itself does not use patoolib, so a temporary placeholder keeps this validation dependency-free.
        old_patoolib = sys.modules.get("patoolib")
        old_sktime = sys.modules.get("sktime")
        old_sktime_datasets = sys.modules.get("sktime.datasets")
        if old_patoolib is None:
            sys.modules["patoolib"] = type(sys)("patoolib")
        if old_sktime is None:
            sys.modules["sktime"] = type(sys)("sktime")
        if old_sktime_datasets is None:
            datasets_module = type(sys)("sktime.datasets")
            datasets_module.load_from_tsfile_to_dataframe = lambda *args, **kwargs: (_ for _ in ()).throw(
                RuntimeError("sktime dataset loader is unavailable and should not be called during mask validation")
            )
            sys.modules["sktime.datasets"] = datasets_module
        try:
            module = importlib.import_module("exp.exp_long_term_forecasting")
            cls = getattr(module, "Exp_Long_Term_Forecast")
            obj = object.__new__(cls)
            obj.args = SimpleNamespace(seq_len=seq_len, c_out=c_out, patch_len=patch_len)
            obj.device = device
            official_mask = cls._get_mask(obj)
        finally:
            if old_patoolib is None:
                sys.modules.pop("patoolib", None)
            else:
                sys.modules["patoolib"] = old_patoolib
            if old_sktime_datasets is None:
                sys.modules.pop("sktime.datasets", None)
            else:
                sys.modules["sktime.datasets"] = old_sktime_datasets
            if old_sktime is None:
                sys.modules.pop("sktime", None)
            else:
                sys.modules["sktime"] = old_sktime
    adapter_mask = official_timefilter_mask(seq_len, c_out, patch_len, device=device, dtype=official_mask.dtype)
    if not torch.equal(official_mask, adapter_mask):
        raise AssertionError("TimeFilter adapter mask is not equal to official _get_mask output.")
    return True


class TimeFilterAdapter(OfficialAdapterBase):
    official_package = "TimeFilter"
    official_module = "models.TimeFilter"
    official_class_name = "Model"

    def __init__(self, input_dim, var_dim, lag, pre_len, d_model=64, d_ff=256, n_heads=4, e_layers=2, dropout=0.1, patch_len=6):
        super().__init__()
        TimeFilterModel, source_file = import_official_class("timefilter", "models.TimeFilter", "Model")
        self.official_source_file = source_file
        patch_len = _safe_patch_len(lag, patch_len)
        configs = SimpleNamespace(
            task_name="long_term_forecast",
            seq_len=lag,
            pred_len=pre_len,
            enc_in=input_dim,
            c_out=input_dim,
            d_model=d_model,
            d_ff=d_ff,
            patch_len=patch_len,
            alpha=0.1,
            top_p=0.5,
            pos=True,
            n_heads=n_heads,
            e_layers=e_layers,
            dropout=dropout,
        )
        self.input_dim = int(input_dim)
        self.var_dim = int(var_dim)
        self.pre_len = int(pre_len)
        self.patch_len = int(patch_len)
        self.moe_loss_weight = 0.05
        self.model = TimeFilterModel(configs)
        validate_timefilter_mask_against_official(lag, input_dim, patch_len, torch.device("cpu"))
        masks = official_timefilter_mask(lag, input_dim, patch_len, device=torch.device("cpu"))
        self.register_buffer("masks", masks, persistent=False)

    def forward(self, x, future_x, adj_mx, edge_index, edge_attr, mask, edge_mask, hist_time=None, dec_time=None, dec_x=None, target=None, city_ids=None):
        valid_x, valid_nodes, batch_size, num_nodes = flatten_valid_nodes(x, mask)
        valid_count = _valid_node_count(valid_nodes)
        self.log_valid_node_filtering_once(
            mask,
            extra_message="[TimeFilter MoE] moe_loss computed from valid station sequences only",
        )
        masks = self.masks.to(device=x.device, dtype=x.dtype)
        valid_out, moe_loss = self.model(valid_x, masks=masks, is_training=self.training)
        if valid_out.shape[1] != self.pre_len:
            raise RuntimeError(f"TimeFilter official output length {valid_out.shape[1]} != pre_len {self.pre_len}")
        valid_out = valid_out[..., :self.var_dim]
        assert valid_out.shape[0] == valid_count
        out = scatter_valid_predictions(valid_out, valid_nodes, batch_size, num_nodes, self.pre_len, self.var_dim, x)
        assert out.shape == (batch_size, num_nodes, self.var_dim, self.pre_len)
        return _adapter_output(
            _apply_node_mask(out, mask),
            aux_losses={"moe_loss": moe_loss},
            extra_outputs={
                "moe_loss_weight": self.moe_loss_weight,
                "valid_node_sequences": valid_count,
                "total_node_slots": batch_size * num_nodes,
            },
        )


SUPPORTED_MODELS["timexer"] = TimeXerAdapter
SUPPORTED_MODELS["timefilter"] = TimeFilterAdapter


def build_aligned_model(model_name, *, num_nodes, input_dim, var_dim, lag, pre_len, args):
    name = model_name.lower()
    if name in UNSUPPORTED_OFFICIAL_MODELS:
        raise NotImplementedError(f"{name}: {UNSUPPORTED_OFFICIAL_MODELS[name]}")
    if name not in SUPPORTED_MODELS:
        raise KeyError(f"Unknown model '{model_name}'. Supported official adapters: {', '.join(sorted(SUPPORTED_MODELS))}")

    cls = SUPPORTED_MODELS[name]
    common = {
        "input_dim": input_dim,
        "var_dim": var_dim,
        "lag": lag,
        "pre_len": pre_len,
        "d_model": args.baseline_d_model,
        "d_ff": args.baseline_d_ff,
        "n_heads": args.baseline_heads,
        "e_layers": args.baseline_layers,
        "dropout": args.dropout,
    }
    if name in {"timexer", "timefilter"}:
        common["patch_len"] = args.patch_len
    return cls(**common)


def describe_model_origin(model):
    return {
        "official_class_module": getattr(model, "official_module", None),
        "official_class_name": getattr(model, "official_class_name", None),
        "official_source_file": str(getattr(model, "official_source_file", None)),
        "adapter_class": type(model).__name__,
        "official_parameters": model.official_parameter_count() if hasattr(model, "official_parameter_count") else None,
        "adapter_parameter_names": model.adapter_parameter_names() if hasattr(model, "adapter_parameter_names") else [],
        "state_dict_keys_head": list(model.state_dict().keys())[:20],
    }


