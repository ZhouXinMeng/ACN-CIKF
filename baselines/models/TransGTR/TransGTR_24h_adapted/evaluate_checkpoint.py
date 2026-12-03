from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch

THIS = Path(__file__).resolve()
ADAPTED_ROOT = THIS.parents[0]
CANDIDATE_ROOT = THIS.parents[1]
PROJECT_ROOT = THIS.parents[2]

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(CANDIDATE_ROOT))

from TransGTR_adapted.data.canonical_city_dataset import load_canonical_transgtr_data
from TransGTR_24h_adapted.step2_four_pollutants import build_single_pollutant_config, build_transgtr24_single_pollutant, pollutant_schema_mapping
from TransGTR_24h_adapted.step3_one_epoch_smoke import evaluate_full_validation
from TransGTR_24h_adapted.step1_pm25_prototype import write_csv, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a saved TransGTR fair checkpoint on validation or test split.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--pollutant", required=True, choices=["PM2.5", "PM10", "O3", "NO2"])
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", default="")
    return parser.parse_args()


def selected_device(name: str) -> torch.device:
    if name == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(name)


def main() -> int:
    args = parse_args()
    device = selected_device(args.device)
    checkpoint = Path(args.checkpoint)
    output_dir = Path(args.output_dir) if args.output_dir else checkpoint.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    payload = load_canonical_transgtr_data(batch_size=args.batch_size)
    mapping = pollutant_schema_mapping(payload["schema"])
    cfg = build_single_pollutant_config(args.pollutant, mapping[args.pollutant]["target_index"])
    model = build_transgtr24_single_pollutant(args.pollutant, cfg, device)
    ckpt = torch.load(checkpoint, map_location="cpu")
    if ckpt.get("pollutant") != args.pollutant:
        raise RuntimeError(f"Checkpoint pollutant={ckpt.get('pollutant')!r}, requested={args.pollutant!r}")
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    result = evaluate_full_validation(model, payload["loaders"][(payload["protocol"].target_city, args.split)], payload["scaler"], cfg, device)

    metric_row = {
        "model": "TransGTR-24h-Fair",
        "pollutant": args.pollutant,
        "split": args.split,
        "checkpoint": str(checkpoint),
        "best_epoch": ckpt.get("best_epoch", ""),
        "best_validation_R2": ckpt.get("best_validation_R2", ""),
        "windows": int(result["prediction"].shape[0]),
        **result["metrics"],
    }
    stem = args.pollutant.lower().replace(".", "").replace(" ", "")
    write_csv(output_dir / f"{args.split}_metrics_transgtr_{stem}.csv", [metric_row])
    np.savez(
        output_dir / f"{args.split}_predictions_transgtr_{stem}.npz",
        predictions=result["prediction"],
        targets=result["target"],
        target_mask=result["mask"],
        timestamps=result["timestamps"],
        node_ids=np.asarray(result["node_ids"], dtype=object),
        pollutant=args.pollutant,
        normalization_state="physical_scale",
    )
    write_json(output_dir / f"{args.split}_evaluation_transgtr_{stem}.json", metric_row)
    print(json.dumps(metric_row, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
