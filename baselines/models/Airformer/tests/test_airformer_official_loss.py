import torch

from Airformer.trainers.airformer_official_loss import AirFormerOfficialLoss


def test_airformer_official_loss_formula():
    pred = torch.tensor([[[[2.0]], [[4.0]]]])
    label = torch.tensor([[[[1.0]], [[3.0]]]])
    rec = torch.ones(1, 2, 1, 6)
    hist = torch.zeros(1, 2, 1, 6)
    kl = torch.tensor(0.5)
    terms = AirFormerOfficialLoss()(pred, label, rec, hist, kl)
    expected = terms["prediction_loss_real_scale"] + terms["reconstruction_loss_normalized_scale"] + terms["kl_loss"]
    torch.testing.assert_close(terms["total_loss"], expected)
    assert float(terms["kl_weight"]) == 1.0


def test_airformer_adapted_reconstructs_only_four_pollutants():
    pred = torch.ones(1, 1, 4, 1)
    label = torch.ones(1, 1, 4, 1)
    rec = torch.zeros(1, 24, 1, 28)
    hist = torch.zeros(1, 24, 1, 17)
    hist[..., :4] = 2.0
    hist[..., 4:6] = 1000.0
    terms = AirFormerOfficialLoss()(pred, label, rec, hist, torch.tensor(0.0))
    torch.testing.assert_close(terms["reconstruction_loss_normalized_scale"], torch.tensor(2.0))
