import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

def _repo_root() -> "Path":
    """Locate the repository root (the folder that contains repo_paths.py)."""
    _here = Path(__file__).resolve()
    for _cand in _here.parents:
        if (_cand / "repo_paths.py").is_file():
            return _cand
    raise RuntimeError("repository root not found above %s" % _here)



PROJECT_ROOT_FOR_IMPORT = _repo_root()
if str(PROJECT_ROOT_FOR_IMPORT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT_FOR_IMPORT))

from Airformer.official_integrity import check_official_integrity, resolve_official_airformer_root
from Airformer.preprocess.build_airformer_features import air_embedding_contract


ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = _repo_root()
CONTRACT_PATH = ROOT / "AIRFORMER_OFFICIAL_CONTRACT.md"
AUDIT_PATH = ROOT / "AIRFORMER_ADAPTATION_AUDIT.md"


def _text(path):
    return Path(path).read_text(encoding="utf-8")


def _tiny_data_summary(source_root):
    zip_path = Path(source_root) / "data" / "data.zip"
    if not zip_path.exists():
        return {"available": False}
    summary = {"available": True, "splits": {}, "partitions": {}}
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(tmp)
        base = Path(tmp)
        for split in ("train", "val", "test"):
            with np.load(base / "AIR_TINY" / f"{split}.npz") as data:
                x = data["x"]
                y = data["y"]
            summary["splits"][split] = {
                "x_shape": list(x.shape),
                "y_shape": list(y.shape),
                "input_dim": int(x.shape[-1]),
                "output_dim": int(y.shape[-1]),
                "categorical_unique_values": {
                    str(i): np.unique(x[..., i]).astype(float).tolist()
                    for i in range(11, 15)
                },
            }
        for part in ("50", "50-200", "50-200-500"):
            assignment = np.load(base / "local_partition" / part / "assignment.npy")
            mask = np.load(base / "local_partition" / part / "mask.npy")
            summary["partitions"][part] = {
                "assignment_shape": list(assignment.shape),
                "assignment_dtype": str(assignment.dtype),
                "mask_shape": list(mask.shape),
                "mask_dtype": str(mask.dtype),
                "num_sectors": int(assignment.shape[-1]),
            }
    return summary


def audit_contract(write_files=False):
    source_root = resolve_official_airformer_root()
    integrity = check_official_integrity()
    airformer_py = Path(source_root) / "src" / "models" / "airformer.py"
    embedding_py = Path(source_root) / "src" / "layers" / "embedding.py"
    trainer_py = Path(source_root) / "src" / "trainers" / "airformer_stochastic_trainer.py"
    args_py = Path(source_root) / "src" / "utils" / "args.py"
    main_py = Path(source_root) / "experiments" / "airformer" / "main.py"
    tiny = _tiny_data_summary(source_root)
    contract = {
        "status": "supported_adapted_multisource_pretrain_finetune",
        "official_source_root": str(source_root),
        "official_model_entry": str(airformer_py.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "official_model_class": "src.models.airformer.AirFormer",
        "constructor_args": [
            "dropout",
            "spatial_flag",
            "stochastic_flag",
            "hidden_channels",
            "end_channels",
            "blocks",
            "mlp_expansion",
            "num_heads",
            "dartboard",
            "name",
            "dataset",
            "device",
            "num_nodes",
            "seq_len",
            "horizon",
            "input_dim",
            "output_dim",
        ],
        "forward_input_shape": "[B, seq_len, N, input_dim]",
        "forward_outputs_training": "stochastic=True returns x_hat, x_rec, kl_loss",
        "forward_prediction_shape": "[B, horizon * output_dim, N, 1]",
        "supports_used": "Accepted for API consistency; AirFormer forward does not use supports.",
        "air_embedding": air_embedding_contract(),
        "adapted_partition": {
            "partition_source": "paper_reimplementation",
            "partition_algorithm": "paper_reimplementation_centered_8_sector",
            "exact_official_preprocessing": False,
            "note": "Official source only loads precomputed AIR_TINY assignment/mask. AirFormer-Adapted implements the paper-level concentric distance-ring and 8-sector dartboard.",
        },
        "official_loss": {
            "prediction_loss": "src.utils.metrics.masked_mae(pred, label, 0.0)",
            "reconstruction_loss": "nn.L1Loss()(X_rec[..., :6], X[..., :6])",
            "kl_loss": "torch.distributions.kl_divergence(q, p).mean() * model.alpha",
            "trainer_total": "pred_loss + trainer.alpha * (rec_loss + kl_loss)",
            "model_alpha": 10,
            "trainer_alpha": 1,
        },
        "optimizer": {
            "type": "Adam",
            "base_lr": 5e-4,
            "scheduler": "MultiStepLR",
            "lr_decay_ratio": 0.5,
            "steps_from_main": [3, 6, 9],
            "gradient_clip": 5.0,
        },
        "tiny_data_summary": tiny,
        "integrity": integrity,
        "unpublished_official_preprocessing": [
            "City-specific dartboard/local partition generation function.",
            "Weather categorical feature encoding table for 18 weather classes.",
            "Official preprocessing code that maps raw city meteorology into AirFormer inputs[..., 11:15].",
        ],
        "source_files_checked": [
            str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
            for path in (airformer_py, embedding_py, trainer_py, args_py, main_py)
        ],
    }
    if write_files:
        _write_docs(contract)
    return contract


def _write_docs(contract):
    missing = "\n".join(f"- {item}" for item in contract["unpublished_official_preprocessing"])
    contract_md = f"""# AirFormer Official Contract

Status: `supported_adapted_multisource_pretrain_finetune`

## Official Entry

- Model class: `{contract['official_model_class']}`
- Source file: `{contract['official_model_entry']}`
- Forward input: `{contract['forward_input_shape']}`
- Training output: `{contract['forward_outputs_training']}`
- Prediction tensor before adapter: `{contract['forward_prediction_shape']}`
- `supports`: {contract['supports_used']}

## AirEmbedding Contract

Official `src/layers/embedding.py::AirEmbedding` reads `inputs[..., 11:15].long()`:

| Offset | Feature | Range | Embedding dim |
|---:|---|---|---:|
| 11 | wind direction category | 0..10 | 3 |
| 12 | weather category | 0..17 | 4 |
| 13 | hour of day | 0..23 | 3 |
| 14 | day of week | 0..6 | 5 |

The official repository does not include the weather-category mapping table. AirFormer-Adapted uses `constant_available_unknown` when no real weather field is available; this keeps the official 18-class embedding layer unchanged without inventing weather labels from pollutants.

## Dartboard / Local Partition

Official `AirFormer.get_dartboard_info` loads precomputed files:

- `data/local_partition/<dartboard>/assignment.npy`
- `data/local_partition/<dartboard>/mask.npy`

The official repository does not include the coordinate-to-dartboard generation function. The tiny data archive only contains precomputed files for `AIR_TINY`.

AirFormer-Adapted therefore implements a transparent paper-level dartboard:

- `50`: center + 8 sectors, 9 regions
- `50_200`: center + 0-50 km 8 sectors + 50-200 km 8 sectors, 17 regions
- `50_200_500`: center + three 8-sector distance rings, 25 regions
- distance: haversine great-circle distance
- direction: initial bearing, sector `floor(((bearing + 22.5) % 360) / 45)`
- mask: `True` means empty region, matching official attention masking.

## Official Loss

- Prediction loss: `{contract['official_loss']['prediction_loss']}`
- Reconstruction loss: `{contract['official_loss']['reconstruction_loss']}`
- KL loss: `{contract['official_loss']['kl_loss']}`
- Total loss: `{contract['official_loss']['trainer_total']}`

## Optimizer

- Optimizer: Adam
- Base LR: 5e-4
- Scheduler: MultiStepLR
- Steps in official main: [3, 6, 9]
- LR decay ratio: 0.5
- Gradient clipping: 5.0

## Unpublished Official Preprocessing Reimplemented Transparently

{missing}

This is not an exact reproduction of the authors' unpublished preprocessing files.
"""
    audit_md = f"""# AirFormer Adaptation Audit

Current status: `supported_adapted_multisource_pretrain_finetune`

AirFormer-Adapted keeps the official AirFormer network structure unchanged and adapts only the unpublished preprocessing layer needed for this project's four cities. It does not claim exact official preprocessing reproduction.

The implementation preserves official AirEmbedding, DS-MSA, CT-MSA, stochastic generative/inference modules, reconstruction module, and KL regularization. Because the official repository does not publish arbitrary-city assignment/mask generation or weather-code mapping, this project uses a paper-level dartboard reimplementation and a transparent available-weather category adaptation.

## Checked Official Files

{chr(10).join('- `' + item + '`' for item in contract['source_files_checked'])}

## Tiny Data Evidence

```json
{json.dumps(contract['tiny_data_summary'], ensure_ascii=False, indent=2)[:6000]}
```

## Adaptation Differences

{missing}

- Official reconstruction uses six pollutant channels; AirFormer-Adapted reconstructs the four available pollutants: PM2.5, PM10, O3, NO2.
- Official raw input view has 17 channels in this project: 13 continuous variables plus four categorical channels inserted at indices 11-14.
- The official model constructor `input_dim` is set to 28 because AirEmbedding replaces four categorical raw channels with 15 embedding dimensions.
"""
    CONTRACT_PATH.write_text(contract_md, encoding="utf-8")
    AUDIT_PATH.write_text(audit_md, encoding="utf-8")


def main():
    contract = audit_contract(write_files=True)
    print(json.dumps(contract, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
