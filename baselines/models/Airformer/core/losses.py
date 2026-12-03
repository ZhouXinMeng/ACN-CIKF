import torch


def official_masked_mae(preds, labels, null_val=0.0):
    mask = (labels > null_val + 0.1).to(device=preds.device, dtype=preds.dtype)
    mask_mean = mask.mean()
    if not torch.isfinite(mask_mean):
        raise FloatingPointError("AirFormer masked MAE mask mean is not finite.")
    if mask_mean <= 0:
        return (preds * 0.0).sum()
    mask = mask / mask_mean
    loss = torch.abs(preds - labels) * mask
    loss = torch.where(torch.isfinite(loss), loss, torch.zeros_like(loss))
    return loss.mean()


def finite_gradients(module):
    for parameter in module.parameters():
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            return False
    return True

