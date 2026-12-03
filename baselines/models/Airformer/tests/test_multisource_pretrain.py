import tempfile
from pathlib import Path

import numpy as np

from Airformer.adapters.airformer_adapter import AirFormerAdapter
from Airformer.core.shared_parameter_manager import tie_shared_parameters, unique_parameters
from Airformer.trainers.airformer_trainer import AirFormerTrainer
from Airformer.preprocess.build_local_partition import build_paper_dartboard_partition


class Args:
    run_tag = "UNIT_ADAPTED"
    experiment_mode = "multisource_pretrain_finetune"


def _artifact(path, offset):
    coords = np.array([[116.0 + offset, 39.0], [116.1 + offset, 39.0], [116.0 + offset, 39.1]], dtype=np.float32)
    partition = build_paper_dartboard_partition(coords, dartboard="50_200")
    np.save(path / "assignment.npy", partition["assignment"])
    np.save(path / "mask.npy", partition["mask"])
    np.save(path / "region_index.npy", partition["region_index"])


def test_trainer_status_is_adapted_supported():
    trainer = AirFormerTrainer(Args())
    assert trainer.status == "supported_adapted_multisource_pretrain_finetune"
    assert trainer.display_name == "AirFormer-Adapted"


def test_shared_parameter_object_identity():
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        pa = Path(a)
        pb = Path(b)
        _artifact(pa, 0.0)
        _artifact(pb, 1.0)
        ma = AirFormerAdapter(pa, device="cpu", model_kwargs={"hidden_channels": 4, "end_channels": 8, "blocks": 1, "num_heads": 1})
        mb = AirFormerAdapter(pb, device="cpu", model_kwargs={"hidden_channels": 4, "end_channels": 8, "blocks": 1, "num_heads": 1})
        names = [name for name, _ in ma.named_parameters()]
        tie_shared_parameters(ma, {"other": mb}, names)
        for name, param in ma.named_parameters():
            assert id(param) == id(dict(mb.named_parameters())[name])
        ids = [id(p) for p in unique_parameters([ma, mb])]
        assert len(ids) == len(set(ids))

