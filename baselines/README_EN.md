# Baseline Models — How to Run

This directory contains the eight baseline models reported in Table 2 of the paper:
two time-series methods, three spatiotemporal methods and three cross-city transfer methods.
Each model lives in its own folder; `framework/` holds the data-loading, training and
evaluation code shared by all of them.

**Run every command from this directory (the `baselines/` root).**

---

## 1. Environment

```bash
pip install -r requirements.txt
```

Environment used in the paper: Python 3.9+, PyTorch 1.12.1, NVIDIA RTX 4090 (12 GB of GPU
memory is enough). CUDA is used automatically when available.

---

## 2. Data preparation

Put the data under `baselines/data/<city>/`. The four city folder names are fixed:

```
data/
├── 北京/       target city (Beijing)
├── 武汉/       source city (Wuhan)
├── 伦敦/       source city (London)
└── 宜宾/       source city (Yibin)
```

Two files per city are enough; they are detected automatically:

| File | Requirement |
|---|---|
| Hourly observation table | `*.csv` or `*.xlsx`, file name containing `数据` or `timeseries`; columns for time, station, PM2.5/PM10/O3/NO2 and the meteorological variables |
| Station table | `*.csv` or `*.xlsx`, file name containing `站点` or `station`; must contain station IDs and coordinates |

The data split is fixed — no manual splitting is needed:
24 h of history → the next 24 h; target city trains on months 1–8, validates on month 9 and
tests on months 10–12; source cities use the same months; random seed 2026.

---

## 3. Run commands

| Model | Entry script |
|---|---|
| TimeFilter | `models/TimeFilter/run_timefilter_formal.py` |
| TimeXer | `models/TimeXer/run_timexer_formal.py` |
| PM2.5-GNN | `models/PM25_GNN/run_pm25_gnn_fair.py` |
| AirFormer | `models/Airformer/run_airformer_transfer.py` |
| STAEformer | `models/STAEformer/run_staeformer_formal.py` |
| CrossTReS | `models/CrossTReS/run_crosstres_fair.py` |
| TransGTR | `models/TransGTR/TransGTR_24h_adapted/formal_fair_train.py` |
| FEPCross | `models/FEPCross/FEPCross_fair/run_fepcross_fair.py` |

### Time-series methods

```bash
python models/TimeFilter/run_timefilter_formal.py \
  --run_tag PHASE5_TIMEFILTER_SEED2026 \
  --pretrain_epochs 50 --finetune_epochs 50 --batch_size 32 --ft_batch_size 8

python models/TimeXer/run_timexer_formal.py \
  --run_tag PHASE5_TIMEXER_SEED2026 \
  --pretrain_epochs 50 --finetune_epochs 50 --batch_size 32 --ft_batch_size 8
```

### Spatiotemporal methods

```bash
# PM2.5-GNN (trained pollutant by pollutant; the runner loops over the four pollutants)
python models/PM25_GNN/run_pm25_gnn_fair.py \
  --run-tag PM25_GNN_FAIR_SEED2026 \
  --batch-size 16 --pretrain-epochs 50 --finetune-epochs 50 --patience 10

# AirFormer
python models/Airformer/run_airformer_transfer.py \
  --run_tag AIRFORMER_TRANSFER_4P_50PLUS50_SEED2026 \
  --pretrain_epochs 50 --finetune_epochs 50 --batch_size 16 --ft_batch_size 8

# STAEformer (two steps: train + validate, then evaluate the test set)
python models/STAEformer/run_staeformer_formal.py --mode train_validate \
  --run_tag STAEFORMER_TRANSFER_4P_50PLUS50_SEED2026 \
  --pretrain_epochs 50 --finetune_epochs 50 --batch_size 16 --ft_batch_size 8

python models/STAEformer/run_staeformer_formal.py --mode final_test \
  --run_tag STAEFORMER_TRANSFER_4P_50PLUS50_SEED2026
```

### Cross-city transfer methods

```bash
# CrossTReS
python models/CrossTReS/run_crosstres_fair.py \
  --run-tag CROSSTRES_OFFICIAL_TRANSFER_NOLEAK_SEED2026_BS128_P5 \
  --batch-size 128 --pretrain-epochs 50 --finetune-epochs 50 --patience 5 --loss huber

# TransGTR (run twice in the paper: PM2.5 first, then PM10/O3/NO2)
python models/TransGTR/TransGTR_24h_adapted/formal_fair_train.py \
  --run-tag TRANSGTR24_FAIR_TRANSFER_4P_50PLUS50_SEED2026 \
  --pollutants PM2.5 --batch-size 128

python models/TransGTR/TransGTR_24h_adapted/formal_fair_train.py \
  --run-tag TRANSGTR24_FAIR_TRANSFER_PM10_O3_NO2_SEED2026 \
  --pollutants PM10,O3,NO2 --batch-size 128

# FEPCross
python models/FEPCross/FEPCross_fair/run_fepcross_fair.py \
  --run-tag FEPCROSS_OFFICIAL_FAIR_SEED2026 \
  --batch-size 32 --pretrain-epochs 50 --finetune-epochs 50 \
  --pretrain-patience 5 --finetune-patience 5
```

> All arguments have defaults: passing only `--run_tag` reproduces the hyper-parameters used
> in the paper. Shared options: `--source-cities 宜宾,伦敦,武汉`, `--target-city 北京`,
> `--lag 24 --pre_len 24`, `--seed 2026`.

---

## 4. Where the results are written

Each model creates a sub-folder named after its `run_tag`:

| Model | Output |
|---|---|
| TimeFilter / TimeXer | `models/<model>/results/<run_tag>/<model>/aligned_summary.csv` |
| PM2.5-GNN | `models/PM25_GNN/results/<run_tag>/pm25_gnn/aligned_summary.csv` |
| AirFormer | `models/Airformer/results/<run_tag>/airformer/aligned_summary.csv` |
| STAEformer | `models/STAEformer/outputs/<run_tag>/metrics/` |
| CrossTReS | `models/CrossTReS/results/<run_tag>/crosstres/aligned_summary.csv` |
| TransGTR | `models/TransGTR/TransGTR_24h_formal_fair/<run_tag>/` |
| FEPCross | `models/FEPCross/FEPCross_fair/results/<run_tag>/fepcross/aligned_summary.csv` |

`aligned_summary.csv` holds the MAE / R² values reported in Table 2 (one row per pollutant:
PM2.5, PM10, O3, NO2).
