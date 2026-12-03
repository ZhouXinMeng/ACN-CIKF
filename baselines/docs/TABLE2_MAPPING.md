# 论文表 2 逐项溯源（Table 2 provenance）

论文《An Adaptively Collaborative Network with Common and Individualized Knowledge Fusion for Multi-Source Cross-City Air Quality Transfer Forecasting》的 `表 2 Overall forecasting performance`，每个数字在仓库中的来源。主模型 ACN-CIKF 单独成库，位于与本仓库并列的 `ACN-CIKF/` 目录。

## 一致性总览

9 个模型 × 4 种污染物 × 2 个指标 = 72 个数值，逐格与仓库里的原始结果比对：

| 判定 | 单元格数 |
|---|---|
| 截断一致（原始值向下取 2 位） | 32 |
| 四舍五入一致 | 40 |
| 不一致 | 0 |
| 缺失 | 0 |

**72 个数值全部与仓库中的原始结果一致**（差异只来自保留两位小数的取整方式）。论文表格多数单元格向下截断，少数单元格四舍五入。
TransGTR 的 PM2.5 MAE 曾在早期版本写作 28.93，已按原始结果修正为 28.98，现在是截断/四舍五入都能对齐的数值。

## 逐模型明细

### ACN-CIKF　（并列目录 `ACN-CIKF/`，主模型单独成库）

- 类别：提出方法（本文模型）
- 位置：本仓库只包含 8 个对比模型；主模型位于与本仓库并列的 `ACN-CIKF/` 目录（独立仓库）
- 复现入口：`../ACN-CIKF/train_routed_residual.py`
- run_tag：`ROUTED_RESIDUAL_NOGATE_HUBER_FULL50_DEFAULT`
- 结果文件：
  - `../ACN-CIKF/results/ROUTED_RESIDUAL_NOGATE_HUBER_FULL50_DEFAULT/routed_source_residual_summary.csv`

| 污染物 | 论文 MAE | 原始 MAE | 判定 | 论文 R² | 原始 R² | 判定 |
|---|---|---|---|---|---|---|
| PM2.5 | 17.40 | 17.4028 | 四舍五入一致 | 0.73 | 0.7372 | 截断一致 |
| PM10 | 24.35 | 24.3546 | 四舍五入一致 | 0.58 | 0.5796 | 四舍五入一致 |
| O3 | 11.52 | 11.5238 | 四舍五入一致 | 0.59 | 0.5969 | 截断一致 |
| NO2 | 13.33 | 13.3303 | 四舍五入一致 | 0.64 | 0.6414 | 四舍五入一致 |

复现命令：

```bash
cd ../ACN-CIKF
python -X utf8 train_routed_residual.py --run_tag ROUTED_RESIDUAL_NOGATE_HUBER_FULL50_DEFAULT
```

### TimeFilter　（`models/TimeFilter/`）

- 类别：时序预测方法
- 复现入口：`models/TimeFilter/run_timefilter_formal.py`
- run_tag：`PHASE5_TIMEFILTER_SEED2026`
- 结果文件：
  - `models/TimeFilter/results/PHASE5_TIMEFILTER_SEED2026/timefilter/metric_by_pollutant.csv`

| 污染物 | 论文 MAE | 原始 MAE | 判定 | 论文 R² | 原始 R² | 判定 |
|---|---|---|---|---|---|---|
| PM2.5 | 26.48 | 26.4892 | 截断一致 | 0.35 | 0.3576 | 截断一致 |
| PM10 | 32.76 | 32.7644 | 四舍五入一致 | 0.26 | 0.2628 | 四舍五入一致 |
| O3 | 17.10 | 17.1032 | 四舍五入一致 | 0.10 | 0.1057 | 截断一致 |
| NO2 | 18.26 | 18.2639 | 四舍五入一致 | 0.28 | 0.2848 | 四舍五入一致 |

复现命令：

```bash
python models/TimeFilter/run_timefilter_formal.py --run_tag PHASE5_TIMEFILTER_SEED2026
```

### TimeXer　（`models/TimeXer/`）

- 类别：时序预测方法
- 复现入口：`models/TimeXer/run_timexer_formal.py`
- run_tag：`PHASE5_TIMEXER_SEED2026`
- 结果文件：
  - `models/TimeXer/results/PHASE5_TIMEXER_SEED2026/timexer/metric_by_pollutant.csv`

| 污染物 | 论文 MAE | 原始 MAE | 判定 | 论文 R² | 原始 R² | 判定 |
|---|---|---|---|---|---|---|
| PM2.5 | 28.67 | 28.6798 | 截断一致 | 0.29 | 0.2963 | 截断一致 |
| PM10 | 35.44 | 35.4431 | 四舍五入一致 | 0.18 | 0.1863 | 截断一致 |
| O3 | 17.43 | 17.4392 | 截断一致 | 0.11 | 0.1176 | 截断一致 |
| NO2 | 19.91 | 19.9121 | 四舍五入一致 | 0.18 | 0.1856 | 截断一致 |

复现命令：

```bash
python models/TimeXer/run_timexer_formal.py --run_tag PHASE5_TIMEXER_SEED2026
```

### PM2.5-GNN　（`models/PM25_GNN/`）

- 类别：时空预测方法
- 复现入口：`models/PM25_GNN/run_pm25_gnn_fair.py`
- run_tag：`PM25_GNN_FAIR_SEED2026`
- 结果文件：
  - `models/PM25_GNN/results/PM25_GNN_FAIR_SEED2026/pm25_gnn/aligned_summary.csv`

| 污染物 | 论文 MAE | 原始 MAE | 判定 | 论文 R² | 原始 R² | 判定 |
|---|---|---|---|---|---|---|
| PM2.5 | 19.22 | 19.2249 | 四舍五入一致 | 0.69 | 0.6991 | 截断一致 |
| PM10 | 26.19 | 26.1971 | 截断一致 | 0.54 | 0.5387 | 四舍五入一致 |
| O3 | 13.47 | 13.4704 | 四舍五入一致 | 0.47 | 0.4695 | 四舍五入一致 |
| NO2 | 15.39 | 15.3968 | 截断一致 | 0.53 | 0.5266 | 四舍五入一致 |

复现命令：

```bash
python models/PM25_GNN/run_pm25_gnn_fair.py --run-tag PM25_GNN_FAIR_SEED2026 --batch-size 16 --pretrain-epochs 50 --finetune-epochs 50 --patience 10
```

### AirFormer　（`models/Airformer/`）

- 类别：时空预测方法
- 复现入口：`models/Airformer/run_airformer_transfer.py`
- run_tag：`AIRFORMER_TRANSFER_4P_50PLUS50_SEED2026`
- 结果文件：
  - `models/Airformer/results/AIRFORMER_TRANSFER_4P_50PLUS50_SEED2026/airformer/aligned_summary.csv`

| 污染物 | 论文 MAE | 原始 MAE | 判定 | 论文 R² | 原始 R² | 判定 |
|---|---|---|---|---|---|---|
| PM2.5 | 24.20 | 24.2084 | 截断一致 | 0.47 | 0.4725 | 四舍五入一致 |
| PM10 | 30.00 | 30.0013 | 四舍五入一致 | 0.35 | 0.3589 | 截断一致 |
| O3 | 17.27 | 17.2764 | 截断一致 | 0.20 | 0.2043 | 四舍五入一致 |
| NO2 | 17.27 | 17.2745 | 四舍五入一致 | 0.39 | 0.3925 | 四舍五入一致 |

复现命令：

```bash
python models/Airformer/run_airformer_transfer.py --run_tag AIRFORMER_TRANSFER_4P_50PLUS50_SEED2026
```

### STAEformer　（`models/STAEformer/`）

- 类别：时空预测方法
- 复现入口：`models/STAEformer/run_staeformer_formal.py`
- run_tag：`STAEFORMER_TRANSFER_4P_50PLUS50_SEED2026`
- 结果文件：
  - `models/STAEformer/outputs/STAEFORMER_TRANSFER_4P_50PLUS50_SEED2026/metrics/aggregate_test/test_metrics_staeformer_four_pollutants_final.csv`

| 污染物 | 论文 MAE | 原始 MAE | 判定 | 论文 R² | 原始 R² | 判定 |
|---|---|---|---|---|---|---|
| PM2.5 | 25.46 | 25.4660 | 截断一致 | 0.43 | 0.4379 | 截断一致 |
| PM10 | 30.54 | 30.5460 | 截断一致 | 0.37 | 0.3729 | 四舍五入一致 |
| O3 | 16.46 | 16.4683 | 截断一致 | 0.28 | 0.2867 | 截断一致 |
| NO2 | 17.52 | 17.5216 | 四舍五入一致 | 0.35 | 0.3574 | 截断一致 |

复现命令：

```bash
python models/STAEformer/run_staeformer_formal.py --mode train_validate --run_tag STAEFORMER_TRANSFER_4P_50PLUS50_SEED2026
```

### CrossTReS　（`models/CrossTReS/`）

- 类别：跨城市迁移方法
- 复现入口：`models/CrossTReS/run_crosstres_fair.py`
- run_tag：`CROSSTRES_OFFICIAL_TRANSFER_NOLEAK_SEED2026_BS128_P5`
- 结果文件：
  - `models/CrossTReS/results/CROSSTRES_OFFICIAL_TRANSFER_NOLEAK_SEED2026_BS128_P5/crosstres/aligned_summary.csv`

| 污染物 | 论文 MAE | 原始 MAE | 判定 | 论文 R² | 原始 R² | 判定 |
|---|---|---|---|---|---|---|
| PM2.5 | 21.69 | 21.6985 | 截断一致 | 0.66 | 0.6639 | 四舍五入一致 |
| PM10 | 26.88 | 26.8893 | 截断一致 | 0.52 | 0.5209 | 四舍五入一致 |
| O3 | 13.23 | 13.2302 | 四舍五入一致 | 0.48 | 0.4860 | 截断一致 |
| NO2 | 13.47 | 13.4753 | 截断一致 | 0.62 | 0.6228 | 四舍五入一致 |

复现命令：

```bash
python models/CrossTReS/run_crosstres_fair.py --run-tag CROSSTRES_OFFICIAL_TRANSFER_NOLEAK_SEED2026_BS128_P5 --batch-size 128 --patience 5 --loss huber
```

### TransGTR　（`models/TransGTR/`）

- 类别：跨城市迁移方法
- 复现入口：`models/TransGTR/TransGTR_24h_adapted/formal_fair_train.py`
- run_tag：`TRANSGTR24_FAIR_TRANSFER_4P_50PLUS50_SEED2026（PM2.5） + TRANSGTR24_FAIR_TRANSFER_PM10_O3_NO2_SEED2026（PM10/O3/NO2）`
- 结果文件：
  - `models/TransGTR/TransGTR_24h_formal_fair/TRANSGTR24_FAIR_TRANSFER_4P_50PLUS50_SEED2026/test_metrics_transgtr_pm25.csv`
  - `models/TransGTR/TransGTR_24h_formal_fair/TRANSGTR24_FAIR_TRANSFER_PM10_O3_NO2_SEED2026/test_metrics_transgtr_four_pollutants_final.csv`（只取 PM10,O3,NO2）

| 污染物 | 论文 MAE | 原始 MAE | 判定 | 论文 R² | 原始 R² | 判定 |
|---|---|---|---|---|---|---|
| PM2.5 | 28.98 | 28.9834 | 四舍五入一致 | 0.39 | 0.3900 | 四舍五入一致 |
| PM10 | 36.80 | 36.8066 | 截断一致 | 0.04 | 0.0455 | 截断一致 |
| O3 | 18.57 | 18.5787 | 截断一致 | 0.18 | 0.1860 | 截断一致 |
| NO2 | 19.88 | 19.8828 | 四舍五入一致 | 0.17 | 0.1758 | 截断一致 |

复现命令：

```bash
python models/TransGTR/TransGTR_24h_adapted/formal_fair_train.py --run-tag TRANSGTR24_FAIR_TRANSFER_PM10_O3_NO2_SEED2026 --pollutants PM10,O3,NO2 --batch-size 128
```

### FEPCross　（`models/FEPCross/`）

- 类别：跨城市迁移方法
- 复现入口：`models/FEPCross/FEPCross_fair/run_fepcross_fair.py`
- run_tag：`FEPCROSS_OFFICIAL_FAIR_SEED2026`
- 结果文件：
  - `models/FEPCross/FEPCross_fair/results/FEPCROSS_OFFICIAL_FAIR_SEED2026/fepcross/aligned_summary.csv`

| 污染物 | 论文 MAE | 原始 MAE | 判定 | 论文 R² | 原始 R² | 判定 |
|---|---|---|---|---|---|---|
| PM2.5 | 27.20 | 27.1958 | 四舍五入一致 | 0.42 | 0.4213 | 四舍五入一致 |
| PM10 | 35.22 | 35.2199 | 四舍五入一致 | 0.25 | 0.2527 | 四舍五入一致 |
| O3 | 16.75 | 16.7515 | 四舍五入一致 | 0.23 | 0.2323 | 四舍五入一致 |
| NO2 | 18.46 | 18.4606 | 四舍五入一致 | 0.33 | 0.3342 | 四舍五入一致 |

复现命令：

```bash
python models/FEPCross/FEPCross_fair/run_fepcross_fair.py --run-tag FEPCROSS_OFFICIAL_FAIR_SEED2026 --batch-size 32 --pretrain-epochs 50 --finetune-epochs 50 --pretrain-patience 5 --finetune-patience 5 --device cuda
```

## 汇总（可直接对照论文表 2）

| 模型 | PM2.5 MAE | PM2.5 R² | PM10 MAE | PM10 R² | O3 MAE | O3 R² | NO2 MAE | NO2 R² |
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

以上数值由原始结果直接取两位小数，用于快速核对论文表 2。
