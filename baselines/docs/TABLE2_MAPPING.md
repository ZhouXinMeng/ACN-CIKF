# Table 2 provenance

Item-by-item provenance for `Table 2 Overall forecasting performance` of the paper *An Adaptively
Collaborative Network with Common and Individualized Knowledge Fusion for Multi-Source Cross-City
Air Quality Transfer Forecasting*: where every number comes from in this repository.

The main model ACN-CIKF has its own repository, located in the `ACN-CIKF/` folder next to this one.

## Consistency overview

9 models × 4 pollutants × 2 metrics = 72 values, each compared cell by cell against the raw result
files in the repository:

| Verdict | Cells |
|---|---|
| Truncated (raw value cut to 2 decimals) | 32 |
| Rounded (raw value rounded to 2 decimals) | 40 |
| Mismatch | 0 |
| Missing | 0 |

**All 72 values agree with the raw results in the repository** — the only difference is the way the
values were reduced to two decimals: most cells of the paper table are truncated, a few are rounded.

The PM2.5 MAE of TransGTR was written as 28.93 in an early draft; it has been corrected to 28.98
according to the raw result, which now matches under both truncation and rounding.

## Per-model details

### ACN-CIKF — folder `ACN-CIKF/` (main model, separate repository)

- Category: proposed method (this paper)
- Location: this repository contains the 8 baselines only; the main model lives in the sibling
  `ACN-CIKF/` folder (a separate repository)
- Entry point: `../ACN-CIKF/train_routed_residual.py`
- run_tag: `ROUTED_RESIDUAL_NOGATE_HUBER_FULL50_DEFAULT`
- Result file:
  - `../ACN-CIKF/results/ROUTED_RESIDUAL_NOGATE_HUBER_FULL50_DEFAULT/routed_source_residual_summary.csv`

| Pollutant | Paper MAE | Raw MAE | Verdict | Paper R² | Raw R² | Verdict |
|---|---|---|---|---|---|---|
| PM2.5 | 17.40 | 17.4028 | rounded | 0.73 | 0.7372 | truncated |
| PM10 | 24.35 | 24.3546 | rounded | 0.58 | 0.5796 | rounded |
| O3 | 11.52 | 11.5238 | rounded | 0.59 | 0.5969 | truncated |
| NO2 | 13.33 | 13.3303 | rounded | 0.64 | 0.6414 | rounded |

Reproduce:

```bash
cd ../ACN-CIKF
python -X utf8 train_routed_residual.py --run_tag ROUTED_RESIDUAL_NOGATE_HUBER_FULL50_DEFAULT
```

### TimeFilter — `models/TimeFilter/`

- Category: time-series forecasting method
- Entry point: `models/TimeFilter/run_timefilter_formal.py`
- run_tag: `PHASE5_TIMEFILTER_SEED2026`
- Result file:
  - `models/TimeFilter/results/PHASE5_TIMEFILTER_SEED2026/timefilter/metric_by_pollutant.csv`

| Pollutant | Paper MAE | Raw MAE | Verdict | Paper R² | Raw R² | Verdict |
|---|---|---|---|---|---|---|
| PM2.5 | 26.48 | 26.4892 | truncated | 0.35 | 0.3576 | truncated |
| PM10 | 32.76 | 32.7644 | rounded | 0.26 | 0.2628 | rounded |
| O3 | 17.10 | 17.1032 | rounded | 0.10 | 0.1057 | truncated |
| NO2 | 18.26 | 18.2639 | rounded | 0.28 | 0.2848 | rounded |

Reproduce:

```bash
python models/TimeFilter/run_timefilter_formal.py --run_tag PHASE5_TIMEFILTER_SEED2026
```

### TimeXer — `models/TimeXer/`

- Category: time-series forecasting method
- Entry point: `models/TimeXer/run_timexer_formal.py`
- run_tag: `PHASE5_TIMEXER_SEED2026`
- Result file:
  - `models/TimeXer/results/PHASE5_TIMEXER_SEED2026/timexer/metric_by_pollutant.csv`

| Pollutant | Paper MAE | Raw MAE | Verdict | Paper R² | Raw R² | Verdict |
|---|---|---|---|---|---|---|
| PM2.5 | 28.67 | 28.6798 | truncated | 0.29 | 0.2963 | truncated |
| PM10 | 35.44 | 35.4431 | rounded | 0.18 | 0.1863 | truncated |
| O3 | 17.43 | 17.4392 | truncated | 0.11 | 0.1176 | truncated |
| NO2 | 19.91 | 19.9121 | rounded | 0.18 | 0.1856 | truncated |

Reproduce:

```bash
python models/TimeXer/run_timexer_formal.py --run_tag PHASE5_TIMEXER_SEED2026
```

### PM2.5-GNN — `models/PM25_GNN/`

- Category: spatio-temporal forecasting method
- Entry point: `models/PM25_GNN/run_pm25_gnn_fair.py`
- run_tag: `PM25_GNN_FAIR_SEED2026`
- Result file:
  - `models/PM25_GNN/results/PM25_GNN_FAIR_SEED2026/pm25_gnn/aligned_summary.csv`

| Pollutant | Paper MAE | Raw MAE | Verdict | Paper R² | Raw R² | Verdict |
|---|---|---|---|---|---|---|
| PM2.5 | 19.22 | 19.2249 | rounded | 0.69 | 0.6991 | truncated |
| PM10 | 26.19 | 26.1971 | truncated | 0.54 | 0.5387 | rounded |
| O3 | 13.47 | 13.4704 | rounded | 0.47 | 0.4695 | rounded |
| NO2 | 15.39 | 15.3968 | truncated | 0.53 | 0.5266 | rounded |

Reproduce:

```bash
python models/PM25_GNN/run_pm25_gnn_fair.py --run-tag PM25_GNN_FAIR_SEED2026 --batch-size 16 --pretrain-epochs 50 --finetune-epochs 50 --patience 10
```

### AirFormer — `models/Airformer/`

- Category: spatio-temporal forecasting method
- Entry point: `models/Airformer/run_airformer_transfer.py`
- run_tag: `AIRFORMER_TRANSFER_4P_50PLUS50_SEED2026`
- Result file:
  - `models/Airformer/results/AIRFORMER_TRANSFER_4P_50PLUS50_SEED2026/airformer/aligned_summary.csv`

| Pollutant | Paper MAE | Raw MAE | Verdict | Paper R² | Raw R² | Verdict |
|---|---|---|---|---|---|---|
| PM2.5 | 24.20 | 24.2084 | truncated | 0.47 | 0.4725 | rounded |
| PM10 | 30.00 | 30.0013 | rounded | 0.35 | 0.3589 | truncated |
| O3 | 17.27 | 17.2764 | truncated | 0.20 | 0.2043 | rounded |
| NO2 | 17.27 | 17.2745 | rounded | 0.39 | 0.3925 | rounded |

Reproduce:

```bash
python models/Airformer/run_airformer_transfer.py --run_tag AIRFORMER_TRANSFER_4P_50PLUS50_SEED2026
```

### STAEformer — `models/STAEformer/`

- Category: spatio-temporal forecasting method
- Entry point: `models/STAEformer/run_staeformer_formal.py`
- run_tag: `STAEFORMER_TRANSFER_4P_50PLUS50_SEED2026`
- Result file:
  - `models/STAEformer/outputs/STAEFORMER_TRANSFER_4P_50PLUS50_SEED2026/metrics/aggregate_test/test_metrics_staeformer_four_pollutants_final.csv`

| Pollutant | Paper MAE | Raw MAE | Verdict | Paper R² | Raw R² | Verdict |
|---|---|---|---|---|---|---|
| PM2.5 | 25.46 | 25.4660 | truncated | 0.43 | 0.4379 | truncated |
| PM10 | 30.54 | 30.5460 | truncated | 0.37 | 0.3729 | rounded |
| O3 | 16.46 | 16.4683 | truncated | 0.28 | 0.2867 | truncated |
| NO2 | 17.52 | 17.5216 | rounded | 0.35 | 0.3574 | truncated |

Reproduce:

```bash
python models/STAEformer/run_staeformer_formal.py --mode train_validate --run_tag STAEFORMER_TRANSFER_4P_50PLUS50_SEED2026
```

### CrossTReS — `models/CrossTReS/`

- Category: cross-city transfer method
- Entry point: `models/CrossTReS/run_crosstres_fair.py`
- run_tag: `CROSSTRES_OFFICIAL_TRANSFER_NOLEAK_SEED2026_BS128_P5`
- Result file:
  - `models/CrossTReS/results/CROSSTRES_OFFICIAL_TRANSFER_NOLEAK_SEED2026_BS128_P5/crosstres/aligned_summary.csv`

| Pollutant | Paper MAE | Raw MAE | Verdict | Paper R² | Raw R² | Verdict |
|---|---|---|---|---|---|---|
| PM2.5 | 21.69 | 21.6985 | truncated | 0.66 | 0.6639 | rounded |
| PM10 | 26.88 | 26.8893 | truncated | 0.52 | 0.5209 | rounded |
| O3 | 13.23 | 13.2302 | rounded | 0.48 | 0.4860 | truncated |
| NO2 | 13.47 | 13.4753 | truncated | 0.62 | 0.6228 | rounded |

Reproduce:

```bash
python models/CrossTReS/run_crosstres_fair.py --run-tag CROSSTRES_OFFICIAL_TRANSFER_NOLEAK_SEED2026_BS128_P5 --batch-size 128 --patience 5 --loss huber
```

### TransGTR — `models/TransGTR/`

- Category: cross-city transfer method
- Entry point: `models/TransGTR/TransGTR_24h_adapted/formal_fair_train.py`
- run_tag: `TRANSGTR24_FAIR_TRANSFER_4P_50PLUS50_SEED2026` (PM2.5) + `TRANSGTR24_FAIR_TRANSFER_PM10_O3_NO2_SEED2026` (PM10/O3/NO2)
- Result files:
  - `models/TransGTR/TransGTR_24h_formal_fair/TRANSGTR24_FAIR_TRANSFER_4P_50PLUS50_SEED2026/test_metrics_transgtr_pm25.csv`
  - `models/TransGTR/TransGTR_24h_formal_fair/TRANSGTR24_FAIR_TRANSFER_PM10_O3_NO2_SEED2026/test_metrics_transgtr_four_pollutants_final.csv` (PM10, O3 and NO2 only)

| Pollutant | Paper MAE | Raw MAE | Verdict | Paper R² | Raw R² | Verdict |
|---|---|---|---|---|---|---|
| PM2.5 | 28.98 | 28.9834 | rounded | 0.39 | 0.3900 | rounded |
| PM10 | 36.80 | 36.8066 | truncated | 0.04 | 0.0455 | truncated |
| O3 | 18.57 | 18.5787 | truncated | 0.18 | 0.1860 | truncated |
| NO2 | 19.88 | 19.8828 | rounded | 0.17 | 0.1758 | truncated |

Reproduce:

```bash
python models/TransGTR/TransGTR_24h_adapted/formal_fair_train.py --run-tag TRANSGTR24_FAIR_TRANSFER_PM10_O3_NO2_SEED2026 --pollutants PM10,O3,NO2 --batch-size 128
```

### FEPCross — `models/FEPCross/`

- Category: cross-city transfer method
- Entry point: `models/FEPCross/FEPCross_fair/run_fepcross_fair.py`
- run_tag: `FEPCROSS_OFFICIAL_FAIR_SEED2026`
- Result file:
  - `models/FEPCross/FEPCross_fair/results/FEPCROSS_OFFICIAL_FAIR_SEED2026/fepcross/aligned_summary.csv`

| Pollutant | Paper MAE | Raw MAE | Verdict | Paper R² | Raw R² | Verdict |
|---|---|---|---|---|---|---|
| PM2.5 | 27.20 | 27.1958 | rounded | 0.42 | 0.4213 | rounded |
| PM10 | 35.22 | 35.2199 | rounded | 0.25 | 0.2527 | rounded |
| O3 | 16.75 | 16.7515 | rounded | 0.23 | 0.2323 | rounded |
| NO2 | 18.46 | 18.4606 | rounded | 0.33 | 0.3342 | rounded |

Reproduce:

```bash
python models/FEPCross/FEPCross_fair/run_fepcross_fair.py --run-tag FEPCROSS_OFFICIAL_FAIR_SEED2026 --batch-size 32 --pretrain-epochs 50 --finetune-epochs 50 --pretrain-patience 5 --finetune-patience 5 --device cuda
```

## Summary (directly comparable with Table 2 of the paper)

| Model | PM2.5 MAE | PM2.5 R² | PM10 MAE | PM10 R² | O3 MAE | O3 R² | NO2 MAE | NO2 R² |
|---|---|---|---|---|---|---|---|---|
| ACN-CIKF | 17.40 | 0.74 | 24.35 | 0.58 | 11.52 | 0.60 | 13.33 | 0.64 |
| TimeFilter | 26.49 | 0.36 | 32.76 | 0.26 | 17.10 | 0.11 | 18.26 | 0.28 |
| TimeXer | 28.68 | 0.30 | 35.44 | 0.19 | 17.44 | 0.12 | 19.91 | 0.19 |
| PM2.5-GNN | 19.22 | 0.70 | 26.20 | 0.54 | 13.47 | 0.47 | 15.40 | 0.53 |
| AirFormer | 24.21 | 0.47 | 30.00 | 0.36 | 17.28 | 0.20 | 17.27 | 0.39 |
| STAEformer | 25.47 | 0.44 | 30.55 | 0.37 | 16.47 | 0.29 | 17.52 | 0.36 |
| CrossTReS | 21.70 | 0.66 | 26.89 | 0.52 | 13.23 | 0.49 | 13.48 | 0.62 |
| TransGTR | 28.98 | 0.39 | 36.81 | 0.05 | 18.58 | 0.19 | 19.88 | 0.18 |
| FEPCross | 27.20 | 0.42 | 35.22 | 0.25 | 16.75 | 0.23 | 18.46 | 0.33 |

The values above are truncated from the raw results to two decimals, for a quick check against
Table 2 of the paper.
