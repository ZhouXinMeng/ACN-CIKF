# AirFormer Adaptation Audit

Current status: `supported_adapted_multisource_pretrain_finetune`

AirFormer-Adapted keeps the official AirFormer network structure unchanged and adapts only the unpublished preprocessing layer needed for this project's four cities. It does not claim exact official preprocessing reproduction.

The implementation preserves official AirEmbedding, DS-MSA, CT-MSA, stochastic generative/inference modules, reconstruction module, and KL regularization. Because the official repository does not publish arbitrary-city assignment/mask generation or weather-code mapping, this project uses a paper-level dartboard reimplementation and a transparent available-weather category adaptation.

## Checked Official Files

- `spatiotemporal_baselines/_official/AirFormer/src/models/airformer.py`
- `spatiotemporal_baselines/_official/AirFormer/src/layers/embedding.py`
- `spatiotemporal_baselines/_official/AirFormer/src/trainers/airformer_stochastic_trainer.py`
- `spatiotemporal_baselines/_official/AirFormer/src/utils/args.py`
- `spatiotemporal_baselines/_official/AirFormer/experiments/airformer/main.py`

## Tiny Data Evidence

```json
{
  "available": true,
  "splits": {
    "train": {
      "x_shape": [
        20,
        24,
        1085,
        16
      ],
      "y_shape": [
        20,
        24,
        1085,
        1
      ],
      "input_dim": 16,
      "output_dim": 1,
      "categorical_unique_values": {
        "11": [
          0.0,
          1.0,
          2.0,
          3.0,
          4.0,
          5.0,
          6.0,
          7.0,
          8.0,
          9.0,
          10.0
        ],
        "12": [
          0.0,
          1.0,
          2.0,
          11.0,
          12.0,
          14.0,
          17.0
        ],
        "13": [
          0.0,
          1.0,
          2.0,
          3.0,
          4.0,
          5.0,
          6.0,
          7.0,
          8.0,
          9.0,
          10.0,
          11.0,
          12.0,
          13.0,
          14.0,
          15.0,
          16.0,
          17.0,
          18.0,
          19.0,
          20.0,
          21.0,
          22.0,
          23.0
        ],
        "14": [
          3.0,
          4.0,
          5.0,
          6.0
        ]
      }
    },
    "val": {
      "x_shape": [
        20,
        24,
        1085,
        16
      ],
      "y_shape": [
        20,
        24,
        1085,
        1
      ],
      "input_dim": 16,
      "output_dim": 1,
      "categorical_unique_values": {
        "11": [
          0.0,
          1.0,
          2.0,
          3.0,
          4.0,
          6.0,
          7.0,
          8.0,
          9.0,
          10.0
        ],
        "12": [
          0.0,
          1.0,
          2.0,
          3.0,
          4.0,
          5.0,
          6.0,
          9.0,
          10.0,
          11.0,
          14.0,
          17.0
        ],
        "13": [
          0.0,
          1.0,
          2.0,
          3.0,
          4.0,
          5.0,
          6.0,
          7.0,
          8.0,
          9.0,
          10.0,
          11.0,
          12.0,
          13.0,
          14.0,
          15.0,
          16.0,
          17.0,
          18.0,
          19.0,
          20.0,
          21.0,
          22.0,
          23.0
        ],
        "14": [
          0.0,
          1.0,
          2.0,
          5.0,
          6.0
        ]
      }
    },
    "test": {
      "x_shape": [
        20,
        24,
        1085,
        16
      ],
      "y_shape": [
        20,
        24,
        1085,
        1
      ],
      "input_dim": 16,
      "output_dim": 1,
      "categorical_unique_values": {
        "11": [
          0.0,
          1.0,
          2.0,
          3.0,
          4.0,
          6.0,
          7.0,
          8.0,
          9.0,
          10.0
        ],
        "12": [
          0.0,
          1.0,
          2.0,
          3.0,
          4.0,
          5.0,
          9.0,
          10.0,
          11.0,
          12.0,
          13.0,
          14.0,
          16.0,
          17.0
        ],
        "13": [
          0.0,
          1.0,
          2.0,
          3.0,
          4.0,
          5.0,
          6.0,
          7.0,
          8.0,
          9.0,
          10.0,
          11.0,
          12.0,
          13.0,
          14.0,
          15.0,
          16.0,
          17.0,
          18.0,
          19.0,
          20.0,
          21.0,
          22.0,
          23.0
        ],
        "14": [
          0.0,
          1.0,
          2.0,
          3.0,
          4.0
        ]
      }
    }
  },
  "partitions": {
    "50": {
      "assignment_shape": [
        1085,
        1085,
        9
      ],
      "assignment_dtype": "float64",
      "mask_shape": [
        1085,
        9
      ],
      "mask_dtype": "float64",
      "num_sectors": 9
    },
    "50-200": {
      "assignment_shape": [
        1085,
        1085,
        17
      ],
      "assignment_dtype": "float64",
      "mask_shape": [
        1085,
        17
      ],
      "mask_dtype": "float64",
      "num_sectors": 17
    },
    "50-200-500": {
      "assignment_shape": [
        1085,
        1085,
        25
      ],
      "assignment_dtype": "float64",
      "mask_shape": [
        1085,
        25
      ],
      "mask_dtype": "float64",
      "num_sectors": 25
    }
  }
}
```

## Adaptation Differences

- City-specific dartboard/local partition generation function.
- Weather categorical feature encoding table for 18 weather classes.
- Official preprocessing code that maps raw city meteorology into AirFormer inputs[..., 11:15].

- Official reconstruction uses six pollutant channels; AirFormer-Adapted reconstructs the four available pollutants: PM2.5, PM10, O3, NO2.
- Official raw input view has 17 channels in this project: 13 continuous variables plus four categorical channels inserted at indices 11-14.
- The official model constructor `input_dim` is set to 28 because AirEmbedding replaces four categorical raw channels with 15 embedding dimensions.
