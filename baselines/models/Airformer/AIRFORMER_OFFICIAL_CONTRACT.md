# AirFormer Official Contract

Status: `supported_adapted_multisource_pretrain_finetune`

## Official Entry

- Model class: `src.models.airformer.AirFormer`
- Source file: `spatiotemporal_baselines/_official/AirFormer/src/models/airformer.py`
- Forward input: `[B, seq_len, N, input_dim]`
- Training output: `stochastic=True returns x_hat, x_rec, kl_loss`
- Prediction tensor before adapter: `[B, horizon * output_dim, N, 1]`
- `supports`: Accepted for API consistency; AirFormer forward does not use supports.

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

- Prediction loss: `src.utils.metrics.masked_mae(pred, label, 0.0)`
- Reconstruction loss: `nn.L1Loss()(X_rec[..., :6], X[..., :6])`
- KL loss: `torch.distributions.kl_divergence(q, p).mean() * model.alpha`
- Total loss: `pred_loss + trainer.alpha * (rec_loss + kl_loss)`

## Optimizer

- Optimizer: Adam
- Base LR: 5e-4
- Scheduler: MultiStepLR
- Steps in official main: [3, 6, 9]
- LR decay ratio: 0.5
- Gradient clipping: 5.0

## Unpublished Official Preprocessing Reimplemented Transparently

- City-specific dartboard/local partition generation function.
- Weather categorical feature encoding table for 18 weather classes.
- Official preprocessing code that maps raw city meteorology into AirFormer inputs[..., 11:15].

This is not an exact reproduction of the authors' unpublished preprocessing files.
