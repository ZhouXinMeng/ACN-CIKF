# ACN-CIKF main model

The proposed model: **SFB** (Shared Forecasting Backbone) + **SIRE** (Source-city Individualized
Residual Experts) + **TARM** (Target-benefit-driven Adaptive Routing Module).

## Files

| File | Role |
|---|---|
| `model_clean.py` | SFB and SIRE |
| `SpaFEM_Optimized.py` | spatial branch: graph convolution on the city-specific 3-NN graph |
| `TemFEM.py` | temporal branch: self-attention along the time axis of each station |
| `VarFEM.py` | variable branch: attention across the pollutant dimension |
| `Layers.py` | three parallel branches and their learnable fusion |
| `CrossAttention.py` / `Embedding.py` | decoder components |
| `dataset_clean.py` / `get_adjacency_matrix.py` | data loading and adjacency construction |
| `train_routed_residual.py` | training entry point |

## Run

Run from inside the **`main_model/`** folder:

```bash
python train_routed_residual.py \
  --run_tag ROUTED_RESIDUAL_NOGATE_HUBER_FULL50_DEFAULT \
  --source_cities 宜宾,伦敦,武汉 --target_city 北京 \
  --pretrain_epochs 50 --finetune_epochs 50 \
  --batch_size 32 --ft_batch_size 8
```

Only `--run_tag` is required; every other default matches the paper
(50 pretraining epochs, 50 fine-tuning epochs, batch 32/8, learning rate 5e-5/1e-5, dropout 0.5,
Huber δ = 0.5, seed 2026).

The pipeline is: source-city pretraining → TARM leave-one-out routing evaluation on the Beijing
validation set → Beijing fine-tuning → test-set evaluation.

## Data

The data goes into `data/<city>/` below this folder:

```
main_model/data/
├── 北京/    hourly observation table + station table
├── 武汉/
├── 伦敦/
└── 宜宾/
```

The observation file name must contain `timeseries` or `数据`, the station file name must contain
`站点` or `station`.

## Outputs

- metrics: `results/<run_tag>/routed_source_residual_summary.csv`
- routing weights: `results/<run_tag>/route_weights_best.csv`, `route_weights_history.csv`
- training log: `logs/<run_tag>.log`

The results of `results/ROUTED_RESIDUAL_NOGATE_HUBER_FULL50_DEFAULT/` are included in this
repository; they correspond to the ACN-CIKF row of Table 2
(PM2.5 17.40, PM10 24.35, O3 11.52, NO2 13.33).
