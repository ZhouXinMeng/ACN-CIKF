import tempfile
from pathlib import Path

import numpy as np

from Airformer.adapters.airformer_adapter import AirFormerAdapter
from Airformer.core.parameter_transfer import artifact_hash, extract_shared_state_dict, load_shared_state_dict
from Airformer.preprocess.build_local_partition import build_paper_dartboard_partition


def _artifact(path, offset):
    coords = np.array([[116.0 + offset, 39.0], [116.1 + offset, 39.0], [116.0 + offset, 39.1]], dtype=np.float32)
    partition = build_paper_dartboard_partition(coords, dartboard="50_200")
    np.save(path / "assignment.npy", partition["assignment"])
    np.save(path / "mask.npy", partition["mask"])
    np.save(path / "region_index.npy", partition["region_index"])


def test_target_transfer_keeps_beijing_artifacts_unchanged():
    with tempfile.TemporaryDirectory() as s, tempfile.TemporaryDirectory() as t:
        ps = Path(s)
        pt = Path(t)
        _artifact(ps, 0.0)
        _artifact(pt, 1.0)
        source = AirFormerAdapter(ps, device="cpu", model_kwargs={"hidden_channels": 4, "end_channels": 8, "blocks": 1, "num_heads": 1})
        target = AirFormerAdapter(pt, device="cpu", model_kwargs={"hidden_channels": 4, "end_channels": 8, "blocks": 1, "num_heads": 1})
        names = [name for name, _ in source.named_parameters()]
        state = extract_shared_state_dict(source, names)
        before = {
            "assignment": artifact_hash(target.assignment),
            "mask": artifact_hash(target.mask.astype(np.uint8)),
            "region_index": artifact_hash(target.region_index),
        }
        report = load_shared_state_dict(target, state)
        after = {
            "assignment": artifact_hash(target.assignment),
            "mask": artifact_hash(target.mask.astype(np.uint8)),
            "region_index": artifact_hash(target.region_index),
        }
        assert before == after
        assert report["shape_mismatch"] == []

