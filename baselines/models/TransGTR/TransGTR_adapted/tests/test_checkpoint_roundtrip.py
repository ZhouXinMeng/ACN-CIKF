from __future__ import annotations

import torch


def test_torch_roundtrip_state_dict(tmp_path) -> None:
    model = torch.nn.Linear(3, 2)
    path = tmp_path / "ckpt.pth"
    torch.save({"model_state_dict": model.state_dict()}, path)
    loaded = torch.nn.Linear(3, 2)
    loaded.load_state_dict(torch.load(path, map_location="cpu")["model_state_dict"])
    x = torch.ones(1, 3)
    torch.testing.assert_close(model(x), loaded(x))

