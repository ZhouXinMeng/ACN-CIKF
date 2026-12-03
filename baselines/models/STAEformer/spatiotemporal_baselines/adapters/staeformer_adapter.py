import torch

from .utils import OfficialAdapterBase, adapter_output, import_official_class


class STAEformerAdapter(OfficialAdapterBase):
    official_module = 'model.STAEformer'
    official_class_name = 'STAEformer'

    def __init__(self, num_nodes, raw_input_dim, output_dim, lag=24, pre_len=24, steps_per_day=24, d_model=96, dropout=0.1):
        super().__init__()
        cls, source = import_official_class('STAEformer', 'model.STAEformer', 'STAEformer')
        self.official_source_file = source
        self.raw_input_dim = int(raw_input_dim)
        self.model_input_dim = int(raw_input_dim) + 2
        self.output_dim = int(output_dim)
        self.pre_len = int(pre_len)
        self.official_model = cls(
            num_nodes=num_nodes,
            in_steps=lag,
            out_steps=pre_len,
            steps_per_day=steps_per_day,
            input_dim=self.model_input_dim,
            output_dim=output_dim,
            input_embedding_dim=d_model // 4,
            tod_embedding_dim=d_model // 4,
            dow_embedding_dim=d_model // 4,
            spatial_embedding_dim=d_model // 4,
            adaptive_embedding_dim=d_model,
            feed_forward_dim=d_model * 4,
            num_heads=4,
            num_layers=2,
            dropout=dropout,
            use_mixed_proj=True,
        )

    def build_official_input(self, batch):
        raw_x = batch['x'].permute(0, 3, 1, 2).contiguous()  # [B,L,N,C]
        batch_size, lag, num_nodes, raw_input_dim = raw_x.shape
        if raw_input_dim != self.raw_input_dim:
            raise RuntimeError(f'raw input dim {raw_input_dim} != configured {self.raw_input_dim}')
        tod = batch['time_features'][..., 0]
        dow = batch['time_features'][..., 1]
        tod = tod[:, :, None, None].expand(batch_size, lag, num_nodes, 1)
        dow = dow[:, :, None, None].expand(batch_size, lag, num_nodes, 1)
        model_x = torch.cat([raw_x[..., :1], tod, dow, raw_x[..., 1:]], dim=-1)
        if model_x.shape[-1] != self.model_input_dim:
            raise RuntimeError(f'STAEformer official input dim {model_x.shape[-1]} != {self.model_input_dim}')
        return model_x

    def forward(self, batch):
        model_x = self.build_official_input(batch)
        out = self.official_model(model_x)  # [B,H,N,V]
        if out.shape[1] != self.pre_len:
            raise RuntimeError(f'STAEformer output horizon {out.shape[1]} != {self.pre_len}')
        prediction = out.permute(0, 2, 3, 1).contiguous()
        return adapter_output(prediction, aux_losses={}, extra_outputs={'official_input_dim': self.model_input_dim})
