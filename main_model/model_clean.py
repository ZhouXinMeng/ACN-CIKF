"""Shared Forecasting Backbone (SFB) with Source-city Individualized Residual Experts (SIRE).

The module also carries the bookkeeping required by the routing module and by the
auxiliary residual loss of the training script.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from CrossAttention import CrossAttention
from Layers import Decouple_Layer


class SourcePersonalExpert(nn.Module):
    """City-specific residual expert with pollutant-specific scalar heads."""

    def __init__(self, d_model, var_dim, dropout, hidden_dim=64):
        super().__init__()
        self.personal_bottleneck = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.pollutant_heads = nn.ModuleList(
            [nn.Linear(hidden_dim, 1) for _ in range(int(var_dim))]
        )

    def forward(self, hidden):
        z = self.personal_bottleneck(hidden)
        return torch.cat([head(z) for head in self.pollutant_heads], dim=-1)


class CleanSTVFModel(nn.Module):
    """Single model for every city; city identity only selects one residual expert."""

    _RETIRED_STATE_KEYS = (
        "decouple.data_embedding.time_embedding.hour_embed.weight",
        "decouple.data_embedding.time_embedding.weekday_embed.weight",
        "wind_mean",
        "wind_std",
    )

    def __init__(
        self,
        var_dim,
        input_dim,
        hid_dim,
        lag,
        pre_len,
        d_k,
        d_model,
        n_heads,
        dropout,
        num_cities=1,
        source_city_ids=None,
        use_source_expert_residual=True,
        source_expert_hidden_dim=64,
        detach_source_expert_input=True,
        decoder_met_indices=None,
    ):
        super().__init__()
        self.var_dim = int(var_dim)
        self.input_dim = int(input_dim)
        self.pre_len = int(pre_len)
        # The decoder may be conditioned on a subset of the meteorological channels
        # (e.g. ERA5 only), while the history keeps every auxiliary variable.
        self.decoder_met_indices = (
            None if decoder_met_indices is None else [int(i) for i in decoder_met_indices]
        )
        self.decoder_meteo_dim = (
            self.input_dim - self.var_dim
            if self.decoder_met_indices is None
            else len(self.decoder_met_indices)
        )
        self.decoder_input_dim = self.var_dim + self.decoder_meteo_dim
        self.num_cities = int(num_cities)
        self.source_city_ids = [int(x) for x in (source_city_ids or [])]
        self.use_source_expert_residual = bool(use_source_expert_residual)
        self.detach_source_expert_input = bool(detach_source_expert_input)

        self.last_source_expert_deltas = None
        self.last_source_expert_weights = None
        self.last_source_personal_delta = None
        self.last_source_base_pred = None
        self.current_source_route_weights = None

        self.decouple = Decouple_Layer(
            var_dim=var_dim,
            input_dim=input_dim,
            hid_dim=hid_dim,
            lag=lag,
            d_k=d_k,
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
        )

        self.spatial_proj = (
            nn.Identity() if hid_dim == d_model else nn.Linear(hid_dim, d_model)
        )
        self.branch_logits = nn.Parameter(torch.zeros(3))

        self.decoder_input_fc = nn.Linear(self.decoder_input_dim, d_model)
        self.gru_cell = nn.GRUCell(d_model, d_model)
        self.condition_mlp = nn.Sequential(
            nn.Linear(self.decoder_meteo_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 2 * d_model),
        )
        self.ln_hidden = nn.LayerNorm(d_model, elementwise_affine=False)
        self.cross_attn = CrossAttention(n_heads, d_model, d_k, dropout)
        self.pred_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, self.var_dim),
        )

        if self.use_source_expert_residual:
            self.source_expert_heads = nn.ModuleList(
                [
                    SourcePersonalExpert(
                        d_model,
                        self.var_dim,
                        dropout,
                        hidden_dim=source_expert_hidden_dim,
                    )
                    for _ in range(self.num_cities)
                ]
            )

    def load_state_dict(self, state_dict, strict=True, assign=False):
        """Load old checkpoints while discarding parameters of removed dead modules."""
        cleaned = dict(state_dict)
        for key in self._RETIRED_STATE_KEYS:
            cleaned.pop(key, None)
        for key in list(cleaned):
            if key.startswith("source_residual_safety_gate."):
                cleaned.pop(key)
        return super().load_state_dict(cleaned, strict=strict, assign=assign)

    def _build_context(self, x, adj_mx, mask):
        x_for_decouple = x.permute(0, 1, 3, 2).contiguous()
        temporal, spatial, variable = self.decouple(x_for_decouple, adj_mx, mask)
        spatial = self.spatial_proj(spatial)
        weights = F.softmax(self.branch_logits, dim=0)
        return weights[0] * temporal + weights[1] * spatial + weights[2] * variable

    def _future_meteorology(self, x, future_x):
        if future_x is not None:
            if future_x.shape[-1] != self.pre_len:
                raise ValueError(
                    f"future_x horizon {future_x.shape[-1]} does not match pre_len={self.pre_len}"
                )
            meteo = future_x[:, :, self.var_dim :, :]
            if self.decoder_met_indices is not None:
                meteo = meteo[:, :, self.decoder_met_indices, :]
            return meteo.permute(0, 1, 3, 2).contiguous()

        last_meteo = x[:, :, self.var_dim :, -1]
        if self.decoder_met_indices is not None:
            last_meteo = last_meteo[:, :, self.decoder_met_indices]
        return last_meteo.unsqueeze(2).expand(-1, -1, self.pre_len, -1).contiguous()

    def _uniform_source_weights(self, batch_size, device):
        weights = torch.zeros(
            batch_size, self.num_cities, self.var_dim, device=device
        )
        valid_ids = [
            city_id
            for city_id in self.source_city_ids
            if 0 <= city_id < self.num_cities
        ]
        if valid_ids:
            source_tensor = torch.tensor(valid_ids, dtype=torch.long, device=device)
            weights[:, source_tensor, :] = 1.0 / float(len(valid_ids))
        return weights

    def set_source_route_weights(self, weights, source_city_ids=None):
        if weights is None:
            self.current_source_route_weights = None
            return
        if not torch.is_tensor(weights):
            weights = torch.as_tensor(weights, dtype=torch.float32)
        weights = weights.detach().float()
        if weights.dim() == 2:
            weights = weights.unsqueeze(-1)
        if weights.dim() != 3:
            raise ValueError(
                "source route weights must have shape [num_cities, var_dim] "
                "or [num_cities, var_dim, route_channels]."
            )

        full = torch.zeros(
            self.num_cities,
            self.var_dim,
            weights.shape[-1],
            dtype=weights.dtype,
            device=weights.device,
        )
        if source_city_ids is None or weights.shape[0] == self.num_cities:
            rows = min(self.num_cities, weights.shape[0])
            full[:rows] = weights[:rows, : self.var_dim]
        else:
            for local_i, city_id in enumerate(map(int, source_city_ids)):
                if local_i < weights.shape[0] and 0 <= city_id < self.num_cities:
                    full[city_id] = weights[local_i, : self.var_dim]
        self.current_source_route_weights = full.clone()

    def get_source_route_weights(self):
        if self.current_source_route_weights is None:
            return None
        weights = self.current_source_route_weights.detach().clone()
        return weights.squeeze(-1) if weights.shape[-1] == 1 else weights

    def _routed_source_weights(self, batch_size, device):
        if self.current_source_route_weights is None:
            return self._uniform_source_weights(batch_size, device)
        route = self.current_source_route_weights.to(device=device, dtype=torch.float32)
        if route.dim() == 3:
            route = route.mean(dim=-1)
        return route.unsqueeze(0).expand(batch_size, -1, -1).contiguous()

    def _source_weights_for_batch(self, batch_size, device, city_ids=None):
        weights = self._routed_source_weights(batch_size, device)
        if city_ids is None or not self.source_city_ids:
            return weights

        city_flat = city_ids.to(device).long().view(batch_size, -1)[:, 0]
        valid_ids = [
            city_id
            for city_id in self.source_city_ids
            if 0 <= city_id < self.num_cities
        ]
        for source_id in valid_ids:
            sample_mask = city_flat == source_id
            if sample_mask.any():
                weights[sample_mask] = 0.0
                weights[sample_mask, source_id, :] = 1.0
        return weights

    def _apply_uniform_source_residual(
        self, hidden, base_pred, batch_size, num_nodes, city_ids=None
    ):
        if not self.use_source_expert_residual or not hasattr(
            self, "source_expert_heads"
        ):
            return base_pred

        expert_input = hidden.detach() if self.detach_source_expert_input else hidden
        expert_deltas = torch.stack(
            [
                head(expert_input).view(batch_size, num_nodes, self.var_dim)
                for head in self.source_expert_heads
            ],
            dim=2,
        )
        weights = self._source_weights_for_batch(
            batch_size, hidden.device, city_ids=city_ids
        )
        personal_delta = (expert_deltas * weights.unsqueeze(1)).sum(dim=2)

        self._source_expert_delta_steps.append(expert_deltas)
        self._source_expert_weight_steps.append(weights)
        self._source_personal_delta_steps.append(personal_delta)
        self._source_base_pred_steps.append(base_pred)
        return base_pred + personal_delta

    def forward(
        self,
        x,
        future_x,
        adj_mx,
        edge_index,
        edge_attr,
        mask,
        edge_mask,
        city_ids=None,
    ):
        context = self._build_context(x, adj_mx, mask)
        batch_size, num_nodes, _, hidden_dim = context.shape

        self._source_expert_delta_steps = []
        self._source_expert_weight_steps = []
        self._source_personal_delta_steps = []
        self._source_base_pred_steps = []
        self.last_source_expert_deltas = None
        self.last_source_expert_weights = None
        self.last_source_personal_delta = None
        self.last_source_base_pred = None

        future_meteo = self._future_meteorology(x, future_x)
        curr_pollutants = x[:, :, : self.var_dim, -1]
        hidden = context.mean(dim=2).reshape(batch_size * num_nodes, hidden_dim)

        predictions = []
        for step in range(self.pre_len):
            step_meteo = future_meteo[:, :, step, :]
            decoder_input = torch.cat([curr_pollutants, step_meteo], dim=-1)
            decoder_input = self.decoder_input_fc(decoder_input).reshape(
                batch_size * num_nodes, hidden_dim
            )
            hidden = self.gru_cell(decoder_input, hidden)

            gamma, beta = self.condition_mlp(step_meteo).reshape(
                batch_size * num_nodes, 2 * hidden_dim
            ).chunk(2, dim=-1)
            modulated = self.ln_hidden(hidden) * (1.0 + gamma) + beta

            query = modulated.view(batch_size, num_nodes, 1, hidden_dim)
            attended = self.cross_attn(query, context, context)
            output = modulated + attended.reshape(
                batch_size * num_nodes, hidden_dim
            )
            base_pred = self.pred_head(output).view(
                batch_size, num_nodes, self.var_dim
            )
            curr_pollutants = self._apply_uniform_source_residual(
                output,
                base_pred,
                batch_size,
                num_nodes,
                city_ids=city_ids,
            )
            predictions.append(curr_pollutants)

        pred = torch.stack(predictions, dim=-1)
        if self._source_expert_delta_steps:
            self.last_source_expert_deltas = torch.stack(
                self._source_expert_delta_steps, dim=-1
            )
            self.last_source_expert_weights = torch.stack(
                self._source_expert_weight_steps, dim=-1
            )
            self.last_source_personal_delta = torch.stack(
                self._source_personal_delta_steps, dim=-1
            )
            self.last_source_base_pred = torch.stack(
                self._source_base_pred_steps, dim=-1
            )

        if mask is not None:
            pred = pred * mask.view(mask.shape[0], mask.shape[1], 1, 1)
        return pred

    def source_personal_residual_aux_loss(self, target, mask=None, detach_base=True):
        if self.last_source_personal_delta is None or self.last_source_base_pred is None:
            return torch.tensor(0.0, device=next(self.parameters()).device)

        device = self.last_source_personal_delta.device
        target = target.to(device)
        base_pred = (
            self.last_source_base_pred.detach()
            if detach_base
            else self.last_source_base_pred
        )
        residual_target = target - base_pred
        raw = F.huber_loss(
            self.last_source_personal_delta,
            residual_target,
            delta=1.0,
            reduction="none",
        )
        if mask is None:
            return raw.mean()

        node_mask = mask.to(device).float().view(mask.shape[0], mask.shape[1], 1, 1)
        denom = node_mask.sum().clamp_min(1.0) * float(
            self.var_dim * self.pre_len
        )
        return (raw * node_mask).sum() / (denom + 1e-8)

    def source_expert_personalization_losses(self, mask=None):
        deltas = self.last_source_expert_deltas
        if deltas is None or deltas.numel() == 0:
            zero = torch.tensor(0.0, device=next(self.parameters()).device)
            return {"center": zero, "l2": zero}

        device = deltas.device
        source_ids = [
            city_id
            for city_id in self.source_city_ids
            if 0 <= city_id < self.num_cities
        ]
        if not source_ids:
            zero = torch.tensor(0.0, device=device)
            return {"center": zero, "l2": zero}

        source_tensor = torch.tensor(source_ids, dtype=torch.long, device=device)
        common_delta = deltas.index_select(2, source_tensor).mean(dim=2)
        personal_delta = self.last_source_personal_delta

        if mask is None:
            center_loss = common_delta.pow(2).mean()
            l2_loss = (
                personal_delta.pow(2).mean()
                if personal_delta is not None
                else torch.tensor(0.0, device=device)
            )
            return {"center": center_loss, "l2": l2_loss}

        node_mask = mask.to(device).float().view(mask.shape[0], mask.shape[1], 1, 1)
        denom = node_mask.sum().clamp_min(1.0) * float(
            self.var_dim * self.pre_len
        )
        center_loss = (common_delta.pow(2) * node_mask).sum() / (denom + 1e-8)
        l2_loss = (
            (personal_delta.pow(2) * node_mask).sum() / (denom + 1e-8)
            if personal_delta is not None
            else torch.tensor(0.0, device=device)
        )
        return {"center": center_loss, "l2": l2_loss}

    def get_branch_weights(self):
        return F.softmax(self.branch_logits.detach(), dim=0).cpu().numpy()
