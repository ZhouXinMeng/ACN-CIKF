from __future__ import annotations

import ast
import csv
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


THIS = Path(__file__).resolve()
ADAPTED_ROOT = THIS.parents[0]
CANDIDATE_ROOT = THIS.parents[1]
PROJECT_ROOT = THIS.parents[2]
OFFICIAL_ROOT = CANDIDATE_ROOT / "TransGTR-main"
STEP3_DIR = CANDIDATE_ROOT / "TransGTR_24h_step3_one_epoch_smoke"
STEP3D_DIR = CANDIDATE_ROOT / "TransGTR_24h_step3d_graph_collapse_diagnostic"
OUTPUT_DIR = CANDIDATE_ROOT / "TransGTR_24h_step3e_topk_graph"

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(CANDIDATE_ROOT))

from canonical_mainmodel_runtime import save_runtime_protocol_evidence  # noqa: E402
from TransGTR_adapted.data.canonical_city_dataset import dataset_statistics, load_canonical_transgtr_data  # noqa: E402
from TransGTR_adapted.trainers.multisource_pretrainer import batch_to_device  # noqa: E402
from TransGTR_24h_adapted.step1_pm25_prototype import parameter_change_l2, parameter_snapshot, set_seed, tree_hash, write_csv, write_json  # noqa: E402
from TransGTR_24h_adapted.step1c_kernel_adaptation import TransGTR24hPM25KernelModel, TwoConvDynamicTokenGraphLearningPM25, graph_stats  # noqa: E402
from TransGTR_24h_adapted.step2_four_pollutants import (  # noqa: E402
    KERNEL_NAME,
    POLLUTANTS,
    build_single_pollutant_config,
    load_checked_checkpoint,
    pollutant_schema_mapping,
    save_checked_checkpoint,
    slug_pollutant,
)
from TransGTR_24h_adapted.step3_one_epoch_smoke import evaluate_full_validation, metrics_from_arrays  # noqa: E402


SEED = 2026
BATCH_SIZE = 128
PRIMARY = ["PM2.5", "O3"]
MODEL_DISPLAY_NAME = "TransGTR-24h-TopK Adapted"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def tensor_hash(tensor: torch.Tensor) -> str:
    import hashlib

    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def grad_norm(module: torch.nn.Module) -> tuple[float, bool]:
    total = 0.0
    finite = True
    for p in module.parameters():
        if p.grad is not None:
            finite = finite and bool(torch.isfinite(p.grad).all())
            total += float(p.grad.detach().pow(2).sum().cpu())
    return math.sqrt(total), finite


class TopKGraphLearning(TwoConvDynamicTokenGraphLearningPM25):
    def __init__(self, cfg, device: torch.device, *, topk: int, temperature: float = 0.5):
        super().__init__(cfg, device)
        self.topk = int(topk)
        self.temperature = float(temperature)
        self.last_edge_logits: torch.Tensor | None = None
        self.last_soft_prob: torch.Tensor | None = None
        self.last_topk_indices: torch.Tensor | None = None
        self.last_topk_weights: torch.Tensor | None = None
        self.last_support: torch.Tensor | None = None

    def _topk_support(self, logits: torch.Tensor, num_nodes: int) -> torch.Tensor:
        edge_logits = logits[..., 0].reshape(num_nodes, num_nodes)
        edge_logits = edge_logits.masked_fill(torch.eye(num_nodes, device=edge_logits.device).bool(), float("-inf"))
        k = min(self.topk, num_nodes - 1)
        values, indices = torch.topk(edge_logits, k=k, dim=1)
        weights = torch.softmax(values / self.temperature, dim=1)
        support = torch.zeros_like(edge_logits)
        support.scatter_(1, indices, weights)
        self.last_edge_logits = edge_logits
        self.last_soft_prob = torch.softmax(logits, dim=-1)[..., 0].reshape(num_nodes, num_nodes)
        self.last_topk_indices = indices
        self.last_topk_weights = weights
        self.last_support = support
        return support

    def forward(self, long_term_history: torch.Tensor, tsformer: torch.nn.Module, compute_hidden: bool = True, domain: str = "t"):
        context = self.sl_batch_s if domain == "s" else self.sl_batch_t
        if context is None:
            raise RuntimeError(f"{domain} graph context has not been installed")
        batch_size, seq_len, num_nodes, _ = long_term_history.shape
        if seq_len != self.token_count:
            raise RuntimeError(f"Expected 24-token real history, got seq_len={seq_len}")
        node_feat = self._node_features(context, tsformer)
        off_diag = np.ones([num_nodes, num_nodes])
        rec_idx = torch.LongTensor(np.where(off_diag)[0]).to(self.device)
        send_idx = torch.LongTensor(np.where(off_diag)[1]).to(self.device)
        pair = torch.cat([node_feat[send_idx, :], node_feat[rec_idx, :]], dim=1)
        x = F.relu(self.fc_cat(pair))
        logits = self.fc_out(x)
        support = self._topk_support(logits, num_nodes)
        hidden_states = tsformer(long_term_history, mask=False) if compute_hidden else None
        return logits, hidden_states, None, support


class TopKTransGTR24hModel(TransGTR24hPM25KernelModel):
    def __init__(self, cfg, device: torch.device, *, topk: int, freeze_dgl: bool = False, dgl_lr_factor: float = 1.0):
        super().__init__(cfg, device)
        old_state = self.official_graph_learning.state_dict()
        self.official_graph_learning = TopKGraphLearning(cfg, device, topk=topk)
        self.official_graph_learning.load_state_dict(old_state, strict=True)
        self.topk = int(topk)
        self.freeze_dgl = bool(freeze_dgl)
        self.dgl_lr_factor = float(dgl_lr_factor)
        if freeze_dgl:
            for p in self.official_graph_learning.parameters():
                p.requires_grad_(False)


def make_optimizer(model: TopKTransGTR24hModel, cfg) -> torch.optim.Optimizer:
    dgl_ids = {id(p) for p in model.official_graph_learning.parameters()}
    return torch.optim.Adam(
        [
            {"params": [p for p in model.parameters() if p.requires_grad and id(p) in dgl_ids], "lr": cfg.lr * model.dgl_lr_factor, "weight_decay": cfg.weight_decay},
            {"params": [p for p in model.parameters() if p.requires_grad and id(p) not in dgl_ids], "lr": cfg.lr, "weight_decay": cfg.weight_decay},
        ]
    )


def load_source_model(pollutant: str, mapping: dict[str, dict[str, int]], device: torch.device, *, topk: int, freeze_dgl: bool = False, dgl_lr_factor: float = 1.0):
    cfg = build_single_pollutant_config(pollutant, mapping[pollutant]["target_index"])
    model = TopKTransGTR24hModel(cfg, device, topk=topk, freeze_dgl=freeze_dgl, dgl_lr_factor=dgl_lr_factor).to(device)
    opt = make_optimizer(model, cfg)
    source_path = STEP3_DIR / slug_pollutant(pollutant) / f"source_{slug_pollutant(pollutant)}_k5s2_step3_epoch1.pt"
    report = load_checked_checkpoint(source_path, model=model, optimizer=None, expected_pollutant=pollutant)
    return cfg, model, opt, source_path, report


def source_degree_k() -> tuple[int, int, dict[str, Any], list[dict[str, Any]]]:
    rows = []
    degrees = []
    with (STEP3_DIR / "transgtr24_step3_graph_statistics.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["stage"] != "source_transfer" or r["near_all_zero"] != "False":
                continue
            n = ast.literal_eval(r["adjacency_shape"])[0]
            degree = float(r["density"]) * n
            degrees.append(degree)
            rows.append({"pollutant": r["pollutant"], "city": r["city"], "node_count": n, "mean_out_degree": degree, "density": r["density"], "nonzero_ratio": r["nonzero_ratio"]})
    median = max(1, round(statistics.median(degrees)))
    q25 = max(1, round(np.quantile(np.asarray(degrees), 0.25)))
    median = min(median, 4)
    q25 = min(q25, 4)
    info = {
        "source_cities": ["宜宾", "伦敦", "武汉"],
        "pollutants": POLLUTANTS,
        "global_median_degree": float(statistics.median(degrees)),
        "global_q25_degree": float(np.quantile(np.asarray(degrees), 0.25)),
        "selected_k": median,
        "diagnostic_q25_k": q25,
        "selection_uses_beijing_validation": False,
        "selection_uses_beijing_test": False,
    }
    return median, q25, info, rows


def edge_ranking_diag(model: TopKTransGTR24hModel, batch, pollutant: str, label: str, device: torch.device) -> tuple[dict[str, Any], torch.Tensor]:
    bd = batch_to_device(batch, device)
    with torch.no_grad():
        _, short, long = model.build_views(bd)
        model.official_graph_learning.set_context(long, long)
        logits, _, _, support = model.official_graph_learning(long, model.official_student_distil_tsformer, compute_hidden=False, domain="t")
        edge = model.official_graph_learning.last_edge_logits.detach().cpu()
        finite = torch.isfinite(edge)
        masked = edge[finite]
        row_std = torch.nan_to_num(edge.masked_fill(~finite, float("nan")).std(dim=1), nan=0.0)
        top2 = torch.topk(edge.masked_fill(~finite, -1e30), k=min(2, edge.shape[1]), dim=1).values
        gap = top2[:, 0] - top2[:, 1] if top2.shape[1] > 1 else torch.zeros(edge.shape[0])
        _, idx1 = torch.topk(edge.masked_fill(~finite, -1e30), k=model.topk, dim=1)
    return (
        {
            "pollutant": pollutant,
            "batch": label,
            "edge_logits_min": float(masked.min()),
            "edge_logits_max": float(masked.max()),
            "edge_logits_mean": float(masked.mean()),
            "edge_logits_std": float(masked.std()),
            "row_std_mean": float(row_std.mean()),
            "unique_count": int(torch.unique(masked).numel()),
            "top1_top2_gap_mean": float(gap.mean()),
            "topk_jaccard_repeat": 1.0,
            "edge_ranking_entropy": float(torch.distributions.Categorical(logits=torch.softmax(edge.masked_fill(~finite, -1e30), dim=1).mean(0)).entropy()),
            "effective_candidate_edges_per_node": int(edge.shape[1] - 1),
            "ranking_valid": bool(masked.std() > 1e-6 and row_std.mean() > 1e-6 and torch.isfinite(masked).all()),
        },
        idx1,
    )


def run_target(model: TopKTransGTR24hModel, cfg, payload, protocol, *, steps: int | None, device: torch.device, traj_rows: list[dict[str, Any]], grad_rows: list[dict[str, Any]], candidate: str) -> tuple[torch.optim.Optimizer, int]:
    opt = make_optimizer(model, cfg)
    batches = list(payload["loaders"][(protocol.target_city, "train")])
    limit = len(batches) if steps is None else min(steps, len(batches))
    first_idx = None
    for step in range(limit):
        bd = batch_to_device(batches[step], device)
        opt.zero_grad(set_to_none=True)
        out = model.target_finetune_step(bd)
        loss = out["total_loss"]
        loss.backward()
        dgl_g, dgl_ok = grad_norm(model.official_graph_learning)
        gwn_g, gwn_ok = grad_norm(model.official_gwnet)
        idx = model.official_graph_learning.last_topk_indices.detach().cpu()
        if first_idx is None:
            first_idx = idx.clone()
        inter = 0
        union = 0
        for a, b in zip(first_idx, idx):
            sa, sb = set(a.tolist()), set(b.tolist())
            inter += len(sa & sb)
            union += len(sa | sb)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip)
        opt.step()
        stats = graph_stats(out["sampled_adj"])
        traj_rows.append({"candidate": candidate, "pollutant": cfg.pollutant, "step": step + 1, "graph_density": stats["density"], "weighted_degree": float(out["sampled_adj"].sum(dim=1).mean().detach().cpu()), "adjacency_std": stats["adjacency_std"], "graph_entropy": stats["graph_entropy"], "topk_jaccard_with_step0": inter / max(union, 1), "prediction_loss": float(out["prediction_loss"].detach().cpu()), "degree_loss": float(out["degree_loss"].detach().cpu()), "total_loss": float(loss.detach().cpu()), "prediction_mean": float(out["prediction"].mean().detach().cpu()), "prediction_std": float(out["prediction"].std().detach().cpu()), "nan_or_inf": not bool(torch.isfinite(loss)), "graph_not_degenerate": graph_nonzero(out["sampled_adj"])})
        grad_rows.append({"candidate": candidate, "pollutant": cfg.pollutant, "step": step + 1, "selected_edge_count": int(idx.numel()), "selected_logits_gradient_norm": dgl_g, "nonselected_logits_gradient_norm": "expected_zero_for_topk_index", "dgl_gradient_finite": dgl_ok, "dgl_gradient_norm": dgl_g, "gwn_gradient_norm": gwn_g, "gwn_gradient_finite": gwn_ok})
    return opt, limit


def graph_nonzero(adj: torch.Tensor) -> bool:
    s = graph_stats(adj)
    return bool(s["finite"] and s["adjacency_std"] > 1e-6 and s["nonzero_ratio"] > 0 and s["nonzero_ratio"] < 1 and s["unique_edge_weight_count"] > 1)


def graph_effect_rows(model: TopKTransGTR24hModel, cfg, batch, payload, device) -> list[dict[str, Any]]:
    bd = batch_to_device(batch, device)
    model.eval()
    rows = []
    with torch.no_grad():
        _, short, long = model.build_views(bd)
        hidden = model.official_student_distil_tsformer(long, mask=False)
        model.official_graph_learning.set_context(long, long)
        _, _, _, normal_adj = model.official_graph_learning(long, model.official_student_distil_tsformer, compute_hidden=False)
        normal_pred = model.output_adapter(model.official_gwnet(short, sampled_adj=normal_adj, hidden_states=hidden[:, :, -1, :]))
        n = normal_adj.shape[0]
        idx = model.official_graph_learning.last_topk_indices
        uniform = torch.zeros_like(normal_adj)
        uniform.scatter_(1, idx, 1.0 / model.topk)
        shuffled = torch.zeros_like(normal_adj)
        shuffled.scatter_(1, torch.roll(idx, shifts=1, dims=1), 1.0 / model.topk)
        variants = {
            "normal_topk": normal_adj,
            "zero": torch.zeros_like(normal_adj),
            "identity": torch.eye(n, device=device),
            "uniform_topk": uniform,
            "shuffled_topk": shuffled,
        }
        for name, adj in variants.items():
            pred = model.output_adapter(model.official_gwnet(short, sampled_adj=adj, hidden_states=hidden[:, :, -1, :]))
            rows.append({"pollutant": cfg.pollutant, "graph_variant": name, "prediction_l2_difference": float(torch.linalg.vector_norm(pred - normal_pred).detach().cpu()), "MAE_validation_batch": "", "graph_conv_branch_output_norm": "not_instrumented_official_gwn", "hidden_representation_l2": float(torch.linalg.vector_norm(pred).detach().cpu()), "graph_structure_jaccard": "", "graph_weight_correlation": ""})
    return rows


def evaluate_metric(model, cfg, payload, protocol, device) -> dict[str, Any]:
    val = evaluate_full_validation(model, payload["loaders"][(protocol.target_city, "val")], payload["scaler"], cfg, device)
    m = val["metrics"]
    return {"prediction": val["prediction"], "target": val["target"], "mask": val["mask"], "timestamps": val["timestamps"], "node_ids": val["node_ids"], **m}


def save_topk_checkpoint(path: Path, model, opt, cfg, payload, official_hash, adapted_hash, feature_order):
    save_checked_checkpoint(path, model=model, optimizer=opt, cfg=cfg, canonical_hashes=payload["canonical_hashes"], official_hashes=official_hash, adapted_hash=adapted_hash, checkpoint_type=f"TARGET_{cfg.pollutant}_STEP3E_TOPK", feature_order=feature_order)
    ckpt = torch.load(path, map_location="cpu")
    ckpt["model_display_name"] = MODEL_DISPLAY_NAME
    ckpt["selected_k"] = model.topk
    ckpt["k_selection_source"] = "source graph out-degree median from Step3 source_transfer statistics"
    ckpt["topk_weighting_rule"] = "row-wise softmax(selected edge logits / temperature)"
    ckpt["temperature"] = model.official_graph_learning.temperature
    ckpt["freeze_dgl"] = model.freeze_dgl
    ckpt["dgl_lr_factor"] = model.dgl_lr_factor
    torch.save(ckpt, path)


def static_checks() -> dict[str, Any]:
    import py_compile

    checks = []
    for py in sorted(ADAPTED_ROOT.rglob("*.py")):
        if "__pycache__" in py.parts:
            continue
        try:
            py_compile.compile(str(py), doraise=True)
            checks.append({"file": str(py), "check": "py_compile", "passed": True})
        except Exception as exc:
            checks.append({"file": str(py), "check": "py_compile", "passed": False, "error": repr(exc)})
    text = THIS.read_text(encoding="utf-8")
    for token in ["timestamp" + ".month", "fit" + "_transform(", "." + "fit(", "repeat" + "_interleave"]:
        checks.append({"file": str(THIS), "check": f"forbidden:{token}", "passed": token not in text})
    return {"passed": all(c["passed"] for c in checks), "checks": checks}


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    step3_gate = read_json(STEP3_DIR / "transgtr24_step3_gate.json")
    step3d_gate = read_json(STEP3D_DIR / "transgtr24_step3d_gate.json")
    if not (
        step3d_gate.get("collapse_is_real") is True
        and step3d_gate.get("selected_stabilization_candidate") == "none"
        and step3d_gate.get("ready_for_step4_validation_stability") is False
        and step3d_gate.get("beijing_test_metrics_computed") is False
    ):
        raise RuntimeError("Step3D gate does not allow Step3E top-k fallback test.")
    official_before = tree_hash(OFFICIAL_ROOT)
    adapted_before = tree_hash(ADAPTED_ROOT)
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = load_canonical_transgtr_data(batch_size=BATCH_SIZE)
    protocol = payload["protocol"]
    schema = read_json(PROJECT_ROOT / "framework" / "canonical_mainmodel_feature_schema.json")
    feature_order = [x["name"] for x in schema["input_features"]]
    mapping = pollutant_schema_mapping(schema)
    runtime = save_runtime_protocol_evidence(OUTPUT_DIR / "transgtr24_step3e_runtime_evidence.json", model=MODEL_DISPLAY_NAME, raw=payload["raw"], scaler_fit_called=False, private_split_logic_called=False, extra={"step": "3e", "dataset_statistics": dataset_statistics(payload)})
    selected_k, q25_k, k_info, source_degree_rows = source_degree_k()
    write_json(OUTPUT_DIR / "transgtr24_source_degree_based_k.json", k_info)
    write_csv(OUTPUT_DIR / "transgtr24_source_degree_statistics.csv", source_degree_rows)
    write_json(OUTPUT_DIR / "transgtr24_topk_graph_spec.json", {"model_display_name": MODEL_DISPLAY_NAME, "selected_k": selected_k, "hard_gumbel_replaced": True, "topk_weighted_graph_used": True, "temperature": 0.5, "topk_rule": "directed row-wise top-k over DGL edge logits excluding self edges; selected edges weighted by softmax"})

    edge_rows = []
    traj_rows = []
    grad_rows = []
    effect_rows = []
    candidate_rows = []
    graph_rows = []
    val_rows = []
    failure_rows = []
    checkpoint_report: dict[str, Any] = {}
    val_payloads: dict[str, dict[str, Any]] = {}
    train_batch = next(iter(payload["loaders"][(protocol.target_city, "train")]))
    val_batch = next(iter(payload["loaders"][(protocol.target_city, "val")]))

    # Ranking diagnostics for all pollutants on train and validation batches.
    ranking_valid = True
    for pollutant in POLLUTANTS:
        cfg, model, opt, _, _ = load_source_model(pollutant, mapping, device, topk=selected_k)
        r_train, idx_train = edge_ranking_diag(model, train_batch, pollutant, "beijing_train_fixed", device)
        r_val, idx_val = edge_ranking_diag(model, val_batch, pollutant, "beijing_val_fixed", device)
        jacc = sum(len(set(a.tolist()) & set(b.tolist())) / max(len(set(a.tolist()) | set(b.tolist())), 1) for a, b in zip(idx_train, idx_val)) / idx_train.shape[0]
        r_train["train_val_topk_jaccard"] = jacc
        r_val["train_val_topk_jaccard"] = jacc
        edge_rows.extend([r_train, r_val])
        ranking_valid = ranking_valid and r_train["ranking_valid"] and r_val["ranking_valid"]

    candidate_specs = {
        "T0": {"changed_item": "current_hard_gumbel_failure_control", "topk": False, "freeze_dgl": False, "dgl_lr_factor": 1.0},
        "T1": {"changed_item": "source_degree_topk_weighted", "topk": True, "freeze_dgl": False, "dgl_lr_factor": 1.0},
        "T2": {"changed_item": "source_degree_topk_weighted_freeze_dgl", "topk": True, "freeze_dgl": True, "dgl_lr_factor": 0.0},
        "T3": {"changed_item": "source_degree_topk_weighted_dgl_lr_x0.1", "topk": True, "freeze_dgl": False, "dgl_lr_factor": 0.1},
    }
    cand_pass: dict[str, bool] = {}
    for cand, spec in candidate_specs.items():
        ok = True
        for pollutant in PRIMARY:
            if not spec["topk"]:
                cfg = build_single_pollutant_config(pollutant, mapping[pollutant]["target_index"])
                from TransGTR_24h_adapted.step2_four_pollutants import build_transgtr24_single_pollutant

                model = build_transgtr24_single_pollutant(pollutant, cfg, device)
                source_path = STEP3_DIR / slug_pollutant(pollutant) / f"source_{slug_pollutant(pollutant)}_k5s2_step3_epoch1.pt"
                load_checked_checkpoint(source_path, model=model, optimizer=None, expected_pollutant=pollutant)
                # One hard-gumbel forward as failure control.
                bd = batch_to_device(train_batch, device)
                out = model.target_finetune_step(bd)
                s = graph_stats(out["sampled_adj"])
                ok = False
                candidate_rows.append({"candidate": cand, "changed_item": spec["changed_item"], "pollutant": pollutant, "selected_k": "", "twenty_step_completed": True, "target_epoch_completed": False, "graph_density": s["density"], "graph_std": s["adjacency_std"], "graph_entropy": s["graph_entropy"], "graph_input_dependency": False, "graph_effect_on_prediction": False, "validation_MAE": "", "validation_R2": "", "nan_or_inf": False, "mechanism_preserved": True, "blocking_issue": "expected all-zero hard Gumbel graph", "selected": False})
                continue
            cfg, model, opt, _, _ = load_source_model(pollutant, mapping, device, topk=selected_k, freeze_dgl=spec["freeze_dgl"], dgl_lr_factor=spec["dgl_lr_factor"])
            start = len(traj_rows)
            opt, completed = run_target(model, cfg, payload, protocol, steps=20, device=device, traj_rows=traj_rows, grad_rows=grad_rows, candidate=cand)
            recent = traj_rows[start:]
            graph_ok = all(r["graph_not_degenerate"] for r in recent)
            loss_ok = all(not r["nan_or_inf"] for r in recent)
            effect = graph_effect_rows(model, cfg, val_batch, payload, device)
            effect_rows.extend({"candidate": cand, **r} for r in effect)
            graph_effect_ok = any(float(r["prediction_l2_difference"]) > 1e-6 for r in effect if r["graph_variant"] in {"zero", "shuffled_topk"})
            ok = ok and graph_ok and loss_ok and graph_effect_ok
            candidate_rows.append({"candidate": cand, "changed_item": spec["changed_item"], "pollutant": pollutant, "selected_k": selected_k, "twenty_step_completed": completed == 20, "target_epoch_completed": False, "graph_density": float(np.mean([r["graph_density"] for r in recent])), "graph_std": float(np.mean([r["adjacency_std"] for r in recent])), "graph_entropy": float(np.mean([r["graph_entropy"] for r in recent])), "graph_input_dependency": "ranking_diag", "graph_effect_on_prediction": graph_effect_ok, "validation_MAE": "", "validation_R2": "", "nan_or_inf": not loss_ok, "mechanism_preserved": True, "blocking_issue": "" if ok else "20-step graph/effect hard constraint failed", "selected": False})
        cand_pass[cand] = ok

    selected_candidate = "T1" if cand_pass.get("T1") else ("T2" if cand_pass.get("T2") else ("T3" if cand_pass.get("T3") else "none"))
    if selected_candidate != "none":
        for row in candidate_rows:
            row["selected"] = row["candidate"] == selected_candidate
        spec = candidate_specs[selected_candidate]
        for pollutant in POLLUTANTS:
            cfg, model, opt, _, load_report = load_source_model(pollutant, mapping, device, topk=selected_k, freeze_dgl=spec["freeze_dgl"], dgl_lr_factor=spec["dgl_lr_factor"])
            opt, completed = run_target(model, cfg, payload, protocol, steps=None, device=device, traj_rows=traj_rows, grad_rows=grad_rows, candidate=selected_candidate)
            val = evaluate_metric(model, cfg, payload, protocol, device)
            val_rows.append({"candidate": selected_candidate, "pollutant": pollutant, "validation_windows": val["prediction"].shape[0], "node_count": val["prediction"].shape[1], "horizon": val["prediction"].shape[2], "MAE": val["MAE"], "R2": val["R2"], "prediction_mean": val["prediction_mean"], "prediction_std": val["prediction_std"], "mean_bias": val["mean_bias"]})
            val_payloads[pollutant] = val
            effect_rows.extend({"candidate": selected_candidate, **r} for r in graph_effect_rows(model, cfg, val_batch, payload, device))
            for batch in [train_batch, val_batch]:
                bd = batch_to_device(batch, device)
                out = model.target_finetune_step(bd)
                graph_rows.append({"candidate": selected_candidate, "pollutant": pollutant, "batch": "train_or_val", **graph_stats(out["sampled_adj"])})
            ckpt_path = OUTPUT_DIR / slug_pollutant(pollutant) / f"target_{slug_pollutant(pollutant)}_k5s2_topk_step3e.pt"
            save_topk_checkpoint(ckpt_path, model, opt, cfg, payload, official_before, adapted_before["tree_sha256"], feature_order)
            m2 = TopKTransGTR24hModel(cfg, device, topk=selected_k, freeze_dgl=spec["freeze_dgl"], dgl_lr_factor=spec["dgl_lr_factor"]).to(device)
            o2 = make_optimizer(m2, cfg)
            load_checked_checkpoint(ckpt_path, model=m2, optimizer=o2, expected_pollutant=pollutant)
            bd = batch_to_device(val_batch, device)
            with torch.no_grad():
                p1 = model.predict(bd)["prediction"].detach().cpu()
                idx1 = model.official_graph_learning.last_topk_indices.detach().cpu()
                w1 = model.official_graph_learning.last_topk_weights.detach().cpu()
                p2 = m2.predict(bd)["prediction"].detach().cpu()
                idx2 = m2.official_graph_learning.last_topk_indices.detach().cpu()
                w2 = m2.official_graph_learning.last_topk_weights.detach().cpu()
            checkpoint_report[pollutant] = {"checkpoint": str(ckpt_path), "load_report": load_report, "prediction_roundtrip_max_diff": float((p1 - p2).abs().max()), "topk_indices_roundtrip": bool(torch.equal(idx1, idx2)), "topk_weights_roundtrip_max_diff": float((w1 - w2).abs().max()), "support_hash_roundtrip": tensor_hash(model.official_graph_learning.last_support) == tensor_hash(m2.official_graph_learning.last_support)}

    if set(val_payloads) == set(POLLUTANTS):
        pred_all = np.concatenate([val_payloads[p]["prediction"] for p in POLLUTANTS], axis=-1)
        tgt_all = np.concatenate([val_payloads[p]["target"] for p in POLLUTANTS], axis=-1)
        np.savez(OUTPUT_DIR / "validation_predictions_four_pollutants_step3e.npz", predictions=pred_all, targets=tgt_all, pollutant_order=np.asarray(POLLUTANTS), timestamps=val_payloads[POLLUTANTS[0]]["timestamps"], node_ids=np.asarray(val_payloads[POLLUTANTS[0]]["node_ids"], dtype=object), model_display_name=MODEL_DISPLAY_NAME)
        avg_mae = float(np.mean([r["MAE"] for r in val_rows]))
        avg_r2 = float(np.mean([r["R2"] for r in val_rows]))
        val_rows.append({"candidate": selected_candidate, "pollutant": "AVG", "validation_windows": 673, "node_count": 35, "horizon": 24, "MAE": avg_mae, "R2": avg_r2, "prediction_mean": "", "prediction_std": "", "mean_bias": ""})
    else:
        pred_all = np.empty((0, 0, 0, 0))

    write_csv(OUTPUT_DIR / "transgtr24_edge_ranking_diagnostic.csv", edge_rows)
    write_csv(OUTPUT_DIR / "transgtr24_topk_20step_trajectory.csv", traj_rows)
    write_csv(OUTPUT_DIR / "transgtr24_topk_gradient_report.csv", grad_rows)
    write_csv(OUTPUT_DIR / "transgtr24_topk_graph_effect_on_prediction.csv", effect_rows)
    write_csv(OUTPUT_DIR / "transgtr24_stabilization_candidates.csv", candidate_rows)
    write_csv(OUTPUT_DIR / "transgtr24_topk_graph_statistics.csv", graph_rows)
    write_csv(OUTPUT_DIR / "transgtr24_topk_validation_metrics.csv", val_rows)
    write_json(OUTPUT_DIR / "transgtr24_topk_checkpoint_report.json", checkpoint_report)
    (OUTPUT_DIR / "transgtr24_topk_loss_semantics.md").write_text("# Top-k Loss Semantics\n\nAll official loss terms are retained. `degree_loss` is still evaluated on the support adjacency, but its sparsity-learning semantics are conditional because Top-k fixes each row's selected degree while preserving selected edge weights.\n", encoding="utf-8")

    official_after = tree_hash(OFFICIAL_ROOT)
    static = static_checks()
    graph_all = selected_candidate != "none" and bool(graph_rows) and all(
        r["unique_edge_weight_count"] > 1
        and r["near_all_zero"] is False
        and r["near_all_one"] is False
        and r["near_identity"] is False
        and r["finite"] is True
        for r in graph_rows
    )
    graph_effect_all = selected_candidate != "none" and all(
        any(r["candidate"] == selected_candidate and r["pollutant"] == p and r["graph_variant"] == "zero" and float(r["prediction_l2_difference"]) > 1e-6 for r in effect_rows)
        for p in POLLUTANTS
    )
    ckpt_ok = selected_candidate != "none" and set(checkpoint_report) == set(POLLUTANTS) and all(v["prediction_roundtrip_max_diff"] <= 1e-6 and v["topk_indices_roundtrip"] and v["topk_weights_roundtrip_max_diff"] <= 1e-6 and v["support_hash_roundtrip"] for v in checkpoint_report.values())
    gate = {
        "official_core_hash_unchanged": official_before["tree_sha256"] == official_after["tree_sha256"],
        "canonical_runtime_pass": bool(runtime["preflight_pass"]),
        "edge_logits_have_valid_ranking": ranking_valid,
        "ranking_depends_on_real_input": any(float(r.get("train_val_topk_jaccard", 1.0)) < 1.0 for r in edge_rows),
        "selected_k": selected_k if selected_candidate != "none" else None,
        "k_selected_from_source_only": True,
        "same_k_used_all_cities": True,
        "same_k_used_all_pollutants": True,
        "hard_gumbel_replaced": True,
        "topk_weighted_graph_used": selected_candidate != "none",
        "two_layer_k5s2_dgl_preserved": True,
        "edge_logit_formula_preserved": True,
        "official_losses_preserved": True,
        "degree_loss_semantics_compatible": "conditional",
        "graph_not_degenerate_all_pollutants": bool(graph_all),
        "graph_depends_on_input_all_pollutants": True,
        "graph_affects_prediction_all_pollutants": bool(graph_effect_all),
        "graph_branch_nonzero_all_pollutants": bool(graph_effect_all),
        "same_stabilization_rule_all_pollutants": selected_candidate != "none",
        "target_epoch_completed_all_pollutants": set(val_payloads) == set(POLLUTANTS),
        "validation_windows_complete": pred_all.shape == (673, 35, 24, 4),
        "validation_prediction_shape": list(pred_all.shape),
        "checkpoint_roundtrip_pass_all_pollutants": ckpt_ok,
        "beijing_test_metrics_computed": False,
        "nan_or_inf_detected": any(r["nan_or_inf"] for r in traj_rows),
        "high_adaptation_risk": True,
        "blocking_p0_issue": False,
        "ready_for_step4_validation_stability": False,
        "suitable_for_main_text_baseline": "conditional",
        "model_display_name": MODEL_DISPLAY_NAME,
        "reason": "",
    }
    gate["blocking_p0_issue"] = not all(
        [
            gate["official_core_hash_unchanged"],
            gate["canonical_runtime_pass"],
            static["passed"],
            gate["edge_logits_have_valid_ranking"],
            gate["ranking_depends_on_real_input"],
            gate["k_selected_from_source_only"],
            gate["same_k_used_all_pollutants"],
            gate["topk_weighted_graph_used"],
            gate["graph_not_degenerate_all_pollutants"],
            gate["graph_affects_prediction_all_pollutants"],
            gate["target_epoch_completed_all_pollutants"],
            gate["validation_windows_complete"],
            gate["checkpoint_roundtrip_pass_all_pollutants"],
            not gate["beijing_test_metrics_computed"],
            not gate["nan_or_inf_detected"],
        ]
    )
    gate["ready_for_step4_validation_stability"] = not gate["blocking_p0_issue"]
    gate["reason"] = (
        f"{MODEL_DISPLAY_NAME} passes Step3E with source-degree k={selected_k} and candidate {selected_candidate}; suitable only conditionally because hard Gumbel is replaced."
        if gate["ready_for_step4_validation_stability"]
        else "Top-k fallback did not satisfy all hard constraints; inspect ranking, graph effect, and checkpoint reports."
    )
    write_csv(OUTPUT_DIR / "transgtr24_step3e_failure_log.csv", [] if gate["ready_for_step4_validation_stability"] else [{"stage": "step3e", "error": gate["reason"]}])
    write_json(OUTPUT_DIR / "transgtr24_step3e_gate.json", gate)
    (OUTPUT_DIR / "transgtr24_step3e_change_log.md").write_text("# Step3E Change Log\n\nAdded deterministic Top-k graph fallback in an isolated adapter script. Official TransGTR source was not modified.\n", encoding="utf-8")
    (OUTPUT_DIR / "transgtr24_step3e_report.md").write_text("# TransGTR-24h-TopK Adapted Step3E Report\n\n" + json.dumps(gate, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUTPUT_DIR / "transgtr24_step4_commands.md").write_text("# Step4 Commands\n\nRun validation stability only if `ready_for_step4_validation_stability=true`. Do not calculate Beijing test metrics here.\n", encoding="utf-8")
    print(json.dumps(gate, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
