import torch
import torch.nn.functional as F


def masked_huber(pred, target, mask=None, delta=0.5):
    raw = F.huber_loss(pred, target, delta=float(delta), reduction="none")
    if mask is None:
        return raw.mean()
    valid = mask.view(mask.shape[0], mask.shape[1], 1, 1).to(raw)
    denom = valid.sum().clamp_min(1.0) * target.shape[2] * target.shape[3]
    return (raw * valid).sum() / (denom + 1e-8)


def finite_gradients(module):
    for p in module.parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():
            return False
    return True

