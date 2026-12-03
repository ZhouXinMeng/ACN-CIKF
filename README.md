# ACN-CIKF

### An Adaptively Collaborative Network with Common and Individualized Knowledge Fusion for Multi-Source Cross-City Air Quality Transfer Forecasting

<font face="Times new roman" size=4>

This repo is the implementation of our manuscript entitled *An Adaptively Collaborative Network with
Common and Individualized Knowledge Fusion for Multi-Source Cross-City Air Quality Transfer
Forecasting*. The code is based on PyTorch 1.12.1, and tested on a GeForce RTX 4090 GPU.

Accurate air quality forecasting usually relies on long historical observations, which many cities
with newly established monitoring networks simply do not have. Cross-city transfer learning
addresses this by transferring knowledge from data-rich source cities to a data-scarce target city.
Pollution patterns, however, are both **shared** across cities (similar diurnal and seasonal cycles,
similar responses to meteorology) and **city-specific** (different emission sources, terrain and
pollution levels). Moreover, the usefulness of a source city differs from one pollutant to another:
a source city that helps PM2.5 forecasting may contribute little to O3.

This repository implements **ACN-CIKF**, which addresses the two problems with three components:
a **Shared Forecasting Backbone (SFB)** that learns transferable temporal, spatial and
inter-pollutant patterns and produces base predictions; **Source-city Individualized Residual
Experts (SIRE)** that learn pollutant-specific corrections which explicitly compensate for the
errors of the shared prediction; and a **Target-benefit-driven Adaptive Routing Module (TARM)** that
measures the benefit of every source-city expert on target-city validation data and assigns
pollutant-specific routing weights. The framework contains two stages: source-city pretraining
(Stage 1) and target-city fine-tuning and forecasting (Stage 2).

Using Beijing as the target city and Yibin, London and Wuhan as source cities, ACN-CIKF reduces MAE
by **9.47%, 7.03%, 12.93% and 1.04%** for PM2.5, PM10, O3 and NO2 compared with the strongest
baseline, and remains advantageous when the target city has only one month of observations.

</font>

## Framework

![ACN-CIKF](./Fig/ACN-CIKF.jpg)

**Stage 1 — source-city pretraining**: multi-source inputs (pollutants + ERA5 meteorology) go through
the three-branch shared encoder (TemFEM / SpaFEM / VarFEM), are fused with learnable branch weights
and decoded by a meteorology-conditioned autoregressive decoder into base predictions. Every sample
activates only the residual expert of its own source city, and the training objective combines the
Huber forecast loss with an auxiliary residual loss.

**Knowledge transfer**: the shared parameters and all source-city experts are kept; only the fusion
module and decoder are trainable in Stage 2.

**Stage 2 — target-city fine-tuning and forecasting**: the target-city base predictions are produced by
the fine-tuned decoder, while every source-city expert proposes a candidate residual. TARM evaluates
them with a leave-one-source-pollutant-out procedure, converts the benefit scores into routing weights
(z-score + temperature softmax) and injects the weighted residual into the base prediction.

## Requirements

- PyTorch 1.12.1 and its dependencies
- NumPy, pandas, scikit-learn, openpyxl, PyYAML, tqdm, einops, reformer-pytorch, haversine
- CUDA 11.x (a 12 GB GPU is sufficient)

```bash
pip install -r baselines/requirements.txt
```

## Folder Structure

```
ACN-CIKF/
├── Fig/                        framework figure used by this README
├── main_model/                 the proposed ACN-CIKF
│   ├── model_clean.py              SFB + SIRE
│   ├── SpaFEM_Optimized.py / TemFEM.py / VarFEM.py
│   ├── train_routed_residual.py    training entry
│   └── README.md
└── baselines/                  the eight comparison models of Table 2
    ├── models/                     TimeFilter, TimeXer, PM25_GNN, Airformer,
    │                               STAEformer, CrossTReS, TransGTR, FEPCross
    ├── framework/                  shared data / training / evaluation code
    └── README.md / README_EN.md
```

More details, including every command, are in [`main_model/README.md`](./main_model/README.md) and
[`baselines/README.md`](./baselines/README.md).

## Data

The data is not committed. Put it under the `data/` folder of each part:

```
main_model/data/{北京,武汉,伦敦,宜宾}/
baselines/data/{北京,武汉,伦敦,宜宾}/
```

Each city folder needs one hourly observation table (`*.xlsx` / `*.csv`) and one station table with
station coordinates.

## Experimental Setup

| Item | Setting |
|---|---|
| Source cities | Yibin (宜宾), London (伦敦), Wuhan (武汉) |
| Target city | Beijing (北京) |
| Input / horizon | past 24 h → next 24 h |
| Split | target city: months 1–8 train, month 9 validation, months 10–12 test |
| Normalisation | source-global scaler |
| Random seed | 2026 |
| Metrics | MAE, R² |

## Results

Table 2 of the paper (Beijing test set, MAE / R²):

| Model | PM2.5 | PM10 | O3 | NO2 |
|---|---|---|---|---|
| TimeFilter | 26.48 / 0.35 | 32.76 / 0.26 | 17.10 / 0.10 | 18.26 / 0.28 |
| TimeXer | 28.67 / 0.29 | 35.44 / 0.18 | 17.43 / 0.11 | 19.91 / 0.18 |
| PM2.5-GNN | 19.22 / 0.69 | 26.19 / 0.54 | 13.47 / 0.47 | 15.39 / 0.53 |
| AirFormer | 24.20 / 0.47 | 30.00 / 0.35 | 17.27 / 0.20 | 17.27 / 0.39 |
| STAEformer | 25.46 / 0.43 | 30.54 / 0.37 | 16.46 / 0.28 | 17.52 / 0.35 |
| TransGTR | 28.98 / 0.39 | 36.80 / 0.04 | 18.57 / 0.18 | 19.88 / 0.17 |
| CrossTReS | 21.69 / 0.66 | 26.88 / 0.52 | 13.23 / 0.48 | 13.47 / 0.62 |
| FEPCross | 27.20 / 0.42 | 35.22 / 0.25 | 16.75 / 0.23 | 18.46 / 0.33 |
| **ACN-CIKF** | **17.40 / 0.73** | **24.35 / 0.58** | **11.52 / 0.59** | **13.33 / 0.64** |

A cell-by-cell provenance of this table (which run and which result file produced each number) is
given in [`baselines/docs/TABLE2_MAPPING.md`](./baselines/docs/TABLE2_MAPPING.md).

## Citation

If you find this code useful, please cite our manuscript:

```bibtex
@article{acncikf,
  title  = {An Adaptively Collaborative Network with Common and Individualized Knowledge Fusion
            for Multi-Source Cross-City Air Quality Transfer Forecasting},
  author = {Zhou, Xinmeng and others},
  year   = {2026}
}
```

## Acknowledgement

The baseline implementations are adapted from the public code released by their authors
(PM2.5-GNN, AirFormer, STAEformer, TimeXer, TimeFilter, CrossTReS, TransGTR and FEPCross). Only the
input/output interface and the data pipeline are adapted here; the core architectures are kept
unchanged.
