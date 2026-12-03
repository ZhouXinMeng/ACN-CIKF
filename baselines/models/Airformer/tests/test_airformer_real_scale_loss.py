import numpy as np
import torch

from Airformer.core.city_loader import SourceGlobalScaler, inverse_pollutants_tensor
from Airformer.trainers.airformer_official_loss import AirFormerOfficialLoss


def test_prediction_loss_uses_inverse_transformed_real_scale():
    scaler = SourceGlobalScaler(
        mean=np.array([10.0, 20.0, 30.0, 40.0] + [0.0] * 9, dtype=np.float32),
        std=np.array([2.0, 3.0, 4.0, 5.0] + [1.0] * 9, dtype=np.float32),
    )
    pred = torch.zeros(1, 1, 4, 1)
    target = torch.tensor([[[[-1.0], [-1.0], [-1.0], [-1.0]]]])
    target_mask = torch.ones_like(target)
    reconstruction = torch.zeros(1, 24, 1, 28)
    history = torch.zeros(1, 24, 1, 17)
    hist_mask = torch.ones(1, 24, 1, 4)
    terms = AirFormerOfficialLoss()(pred, target, reconstruction, history, torch.tensor(0.0), scaler=scaler, target_mask=target_mask, history_observation_mask=hist_mask)
    real_target = inverse_pollutants_tensor(target, scaler, 4, variable_dim=2)
    assert torch.all(real_target > 0)
    normalized_l1 = torch.mean(torch.abs(pred - target))
    assert not torch.allclose(terms["prediction_loss_real_scale"], normalized_l1)
    assert float(terms["valid_prediction_count"]) == 4.0

