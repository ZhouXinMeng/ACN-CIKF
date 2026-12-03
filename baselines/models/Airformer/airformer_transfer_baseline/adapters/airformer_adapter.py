from pathlib import Path

import numpy as np
import torch
from torch import nn

from airformer_transfer_baseline.adapters.official_import import import_official_airformer
from airformer_transfer_baseline.core.data_protocol import (
    MODEL_START_CONV_INPUT_DIM,
    RAW_OFFICIAL_INPUT_DIM,
)


class AirFormerAdapter(nn.Module):
    display_name = "AirFormer-Adapted"

    def __init__(
        self,
        city_artifact_dir,
        device="cpu",
        seq_len=24,
        horizon=24,
        output_dim=4,
        model_kwargs=None,
        official_source_root=None,
    ):
        super().__init__()
        self.city_artifact_dir = Path(city_artifact_dir)
        self.device_name = str(device)
        self.seq_len = seq_len
        self.horizon = horizon
        self.output_dim = output_dim
        self.assignment = self._load_array("assignment.npy").astype(np.float32)
        self.mask = self._load_array("mask.npy").astype(bool)
        self.region_index = self._load_array("region_index.npy")
        self.num_nodes = int(self.assignment.shape[0])
        if self.assignment.shape != (self.num_nodes, self.num_nodes, self.mask.shape[1]):
            raise RuntimeError(f"Bad assignment/mask shape: {self.assignment.shape}, {self.mask.shape}")
        self.official_class, self.official_source_file = import_official_airformer(official_source_root)
        self.official_model = self._build_official_model(model_kwargs or {})
        self.to(device)

    def _load_array(self, name):
        path = self.city_artifact_dir / name
        if not path.exists():
            raise FileNotFoundError(f"Missing AirFormer city artifact: {path}")
        return np.load(path, allow_pickle=False)

    def _build_official_model(self, model_kwargs):
        cls = self.official_class
        old_get = cls.get_dartboard_info
        assignment = torch.from_numpy(self.assignment).float()
        mask = torch.from_numpy(self.mask).bool()

        def injected_get_dartboard_info(instance, dartboard):
            instance.assignment = assignment.to(instance.device)
            instance.mask = mask.to(instance.device)

        cls.get_dartboard_info = injected_get_dartboard_info
        try:
            model = cls(
                name="AirFormer-Adapted",
                dataset="AirFormerAdapted",
                device=torch.device(self.device_name),
                num_nodes=self.num_nodes,
                seq_len=self.seq_len,
                horizon=self.horizon,
                input_dim=MODEL_START_CONV_INPUT_DIM,
                output_dim=self.output_dim,
                dartboard=0,
                **model_kwargs,
            )
        finally:
            cls.get_dartboard_info = old_get
        if model.start_conv.in_channels != MODEL_START_CONV_INPUT_DIM:
            raise RuntimeError(
                f"Official AirFormer start_conv expected {MODEL_START_CONV_INPUT_DIM}, "
                f"got {model.start_conv.in_channels}"
            )
        if model.output_dim != self.output_dim:
            raise RuntimeError(f"Official AirFormer output_dim={model.output_dim}, expected {self.output_dim}")
        return model

    def forward(self, batch):
        x = batch["official_raw_input"]
        if x.shape[-1] != RAW_OFFICIAL_INPUT_DIM:
            raise RuntimeError(f"AirFormer raw official input must have 17 channels, got {x.shape[-1]}")
        if not torch.isfinite(x).all():
            raise FloatingPointError("AirFormer official raw input contains NaN/Inf after dataset filling.")
        categorical = x[..., 11:15]
        ranges = [(0, 0, 10), (1, 0, 17), (2, 0, 23), (3, 0, 6)]
        for offset, low, high in ranges:
            values = categorical[..., offset]
            if torch.any(values < low) or torch.any(values > high):
                raise RuntimeError(f"AirFormer categorical channel {11 + offset} outside [{low}, {high}].")
        raw_output = self.official_model(x, supports=None)
        if isinstance(raw_output, tuple):
            pred_raw, reconstruction, kl_loss = raw_output
        else:
            pred_raw = raw_output
            reconstruction = None
            kl_loss = x.new_zeros(())
        batch_size = pred_raw.shape[0]
        expected_channels = self.horizon * self.output_dim
        if pred_raw.shape[1] != expected_channels:
            raise RuntimeError(f"AirFormer output channels {pred_raw.shape[1]} != {expected_channels}")
        prediction = (
            pred_raw.reshape(batch_size, self.horizon, self.output_dim, self.num_nodes)
            .permute(0, 3, 2, 1)
            .contiguous()
        )
        return {
            "prediction": prediction,
            "reconstruction": reconstruction,
            "kl_loss": kl_loss,
            "raw_official_output": raw_output,
        }
