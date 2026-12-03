# ACN-CIKF 主模型

本文提出的主模型：**SFB**（共享预测主干）+ **SIRE**（源城市个性化残差专家）+ **TARM**（目标收益驱动的自适应路由）。

## 文件

| 文件 | 作用 |
|---|---|
| `model_clean.py` | SFB 与 SIRE 主体 |
| `SpaFEM_Optimized.py` | 空间分支：城市专属 3-NN 图上的图卷积 |
| `TemFEM.py` | 时间分支：站点内时间轴自注意力 |
| `VarFEM.py` | 变量分支：污染物维度上的注意力 |
| `Layers.py` | 三支编码器与可学习融合 |
| `CrossAttention.py` / `Embedding.py` | 解码器组件 |
| `dataset_clean.py` / `get_adjacency_matrix.py` | 数据读取、邻接矩阵 |
| `train_routed_residual.py` | 训练入口 |

## 运行

在 **`main_model/` 目录下**执行：

```bash
python train_routed_residual.py \
  --run_tag ROUTED_RESIDUAL_NOGATE_HUBER_FULL50_DEFAULT \
  --source_cities 宜宾,伦敦,武汉 --target_city 北京 \
  --pretrain_epochs 50 --finetune_epochs 50 \
  --batch_size 32 --ft_batch_size 8
```

只写 `--run_tag` 也能跑，其余参数默认就是论文中的设置
（预训练/微调各 50 epoch、batch 32/8、学习率 5e-5/1e-5、dropout 0.5、Huber δ=0.5、seed 2026）。

运行流程：源城市预训练 → 在北京验证集上做 TARM 留一法路由评估 → 北京微调 → 测试集评估。

## 数据

放在本目录下的 `data/<城市>/`：

```
main_model/data/
├── 北京/    逐小时数据表 + 站点信息表
├── 武汉/
├── 伦敦/
└── 宜宾/
```

数据表文件名需含 `timeseries` 或「数据」，站点表文件名需含「站点」或 `station`。

## 输出

- 指标汇总：`results/<run_tag>/routed_source_residual_summary.csv`
- 路由权重：`results/<run_tag>/route_weights_best.csv`、`route_weights_history.csv`
- 训练日志：`logs/<run_tag>.log`

仓库中已包含 `results/ROUTED_RESIDUAL_NOGATE_HUBER_FULL50_DEFAULT/` 的结果，
对应论文表 2 中 ACN-CIKF 一行（PM2.5 17.40、PM10 24.35、O3 11.52、NO2 13.33）。
