from __future__ import annotations

import torch


def core_effect_on_prediction(model, batch, adjacency) -> dict:
    model.eval()
    with torch.no_grad():
        normal = model.forward_target(batch, adjacency, update_momentum=False, return_diagnostics=True)
        combined = model.official_combined
        old_w = combined.aggregate.weight.detach().clone()
        old_b = combined.aggregate.bias.detach().clone()
        combined.aggregate.weight.zero_()
        combined.aggregate.bias.zero_()
        ablated = model.forward_target(batch, adjacency, update_momentum=False, return_diagnostics=True)
        combined.aggregate.weight.copy_(old_w)
        combined.aggregate.bias.copy_(old_b)
    diff = normal["prediction"] - ablated["prediction"]
    emb = normal["backend_embedding"]
    return {
        "core_module_name": "official FEPCross encoder aggregate embedding into FEPCross_combined momentum/GWN predictor",
        "combined_calls": int(model.monitor.get("combined_calls", 0)),
        "backend_calls": int(model.monitor.get("backend_calls", 0)),
        "backend_embedding_shape": list(emb.shape),
        "backend_embedding_std": float(emb.std().detach().cpu()),
        "prediction_l1_change_when_core_zeroed": float(diff.abs().mean().detach().cpu()),
        "prediction_l2_change_when_core_zeroed": float(torch.sqrt(torch.mean(diff ** 2)).detach().cpu()),
        "affects_prediction": bool(torch.sqrt(torch.mean(diff ** 2)).detach().cpu() > 1e-8),
    }

