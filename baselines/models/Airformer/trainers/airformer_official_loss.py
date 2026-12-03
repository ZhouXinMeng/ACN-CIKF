from dataclasses import dataclass

import torch
from torch import nn

from Airformer.core.losses import official_masked_mae
from Airformer.core.city_loader import inverse_pollutants_tensor


@dataclass(frozen=True)
class AirFormerOfficialLossConfig:
    alpha: float = 1.0
    prediction_null_value: float = 0.0
    reconstructed_feature_count: int = 4
    official_reconstructed_feature_count: int = 6
    source: str = "src/trainers/airformer_stochastic_trainer.py::Trainer.train_batch"


class AirFormerOfficialLoss:
    """Official stochastic AirFormer loss formula.

    Formula from official `airformer_stochastic_trainer.py`:
    `loss = pred_loss + alpha * (rec_loss + kl_loss)`, with
    `pred_loss = masked_mae(pred, label, 0.0)`, `rec_loss = L1(X_rec[..., :6], X[..., :6])`,
    and `alpha = 1` in the official stochastic trainer. AirFormer-Adapted preserves the
    formula and alpha but reconstructs the four available pollutant channels instead of
    treating Pressure/Temperature as the fifth and sixth pollutants.
    """

    def __init__(self, config=None):
        self.config = config or AirFormerOfficialLossConfig()

    def _masked_l1(self, prediction, target, mask):
        mask = mask.to(device=prediction.device, dtype=prediction.dtype)
        loss = torch.abs(prediction - target) * mask
        denom = mask.sum().clamp_min(1.0)
        return loss.sum() / denom

    def __call__(self, prediction, label, reconstruction, history_input, kl_loss, scaler=None, target_mask=None, history_observation_mask=None):
        if scaler is not None:
            prediction_for_loss = inverse_pollutants_tensor(prediction, scaler, pollutant_count=4, variable_dim=2)
            label_for_loss = inverse_pollutants_tensor(label, scaler, pollutant_count=4, variable_dim=2)
        else:
            prediction_for_loss = prediction
            label_for_loss = label
        if target_mask is not None:
            real_valid = (label_for_loss > self.config.prediction_null_value).to(prediction.dtype)
            combined_mask = target_mask.to(prediction.device, prediction.dtype) * real_valid
            pred_loss = self._masked_l1(prediction_for_loss, label_for_loss, combined_mask)
            valid_count = combined_mask.sum()
        else:
            pred_loss = official_masked_mae(
                prediction_for_loss,
                label_for_loss,
                null_val=self.config.prediction_null_value,
            )
            valid_count = (label_for_loss > self.config.prediction_null_value + 0.1).sum()
        # Official reconstruction is on normalized historical input; AirFormer-Adapted uses
        # the first four pollutant channels only and excludes originally missing observations.
        rec_pred = reconstruction[..., : self.config.reconstructed_feature_count]
        rec_target = history_input[..., : self.config.reconstructed_feature_count]
        if history_observation_mask is not None:
            rec_mask = history_observation_mask.to(rec_pred.device, rec_pred.dtype)
            rec_loss = self._masked_l1(rec_pred, rec_target, rec_mask)
        else:
            rec_loss = torch.mean(torch.abs(rec_pred - rec_target))
        if not torch.is_tensor(kl_loss):
            kl_loss = prediction.new_tensor(float(kl_loss))
        total = pred_loss + self.config.alpha * (rec_loss + kl_loss)
        return {
            "prediction_loss_real_scale": pred_loss,
            "reconstruction_loss_normalized_scale": rec_loss,
            "kl_loss": kl_loss,
            "kl_weight": prediction.new_tensor(self.config.alpha),
            "total_loss": total,
            "valid_prediction_count": valid_count.detach().to(dtype=torch.float32),
        }
