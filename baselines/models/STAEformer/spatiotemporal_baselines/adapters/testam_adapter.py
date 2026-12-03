import torch

from .utils import OfficialAdapterBase, import_official_class


class TESTAMAdapter(OfficialAdapterBase):
    official_module = 'model'
    official_class_name = 'TESTAM'

    def __init__(self, num_nodes, raw_input_dim, output_dim, lag=24, pre_len=24, hidden_size=32, dropout=0.3):
        super().__init__()
        cls, source = import_official_class('TESTAM', 'model', 'TESTAM')
        self.official_source_file = source
        self.raw_input_dim = int(raw_input_dim)
        self.model_input_dim = int(raw_input_dim) + 1
        self.output_dim = int(output_dim)
        self.pre_len = int(pre_len)
        self.official_model = cls(num_nodes=num_nodes, dropout=dropout, in_dim=self.model_input_dim, out_dim=output_dim, hidden_size=hidden_size, layers=2, max_time_index=24)

    def build_official_input(self, batch):
        x = batch['x']  # [B,N,C,L]
        time_index = batch['time_features'][:, :, 2]  # local_hour / 24, [B,L]
        if not torch.logical_and(time_index >= 0, time_index < 1).all():
            raise RuntimeError('TESTAM time_index must satisfy 0 <= time_index < 1')
        b, n, c, lag = x.shape
        scaled_hour = time_index * 24.0
        rounded_hour = torch.round(scaled_hour)
        if not torch.allclose(scaled_hour, rounded_hour, atol=1e-5, rtol=0.0):
            max_error = torch.max(torch.abs(scaled_hour - rounded_hour)).item()
            raise RuntimeError(
                'TESTAM time_index must equal local_hour / 24.0. '
                f'Maximum reconstruction error: {max_error}'
            )
        local_hour = rounded_hour.long()
        if torch.any(local_hour < 0) or torch.any(local_hour > 23):
            raise RuntimeError('TESTAM local hour must be within [0, 23].')
        return torch.cat([x.permute(0, 2, 1, 3).contiguous(), time_index[:, None, None, :].expand(b, 1, n, lag)], dim=1)

    def forward(self, batch, gate_out=True):
        model_x = self.build_official_input(batch)
        result = self.official_model(model_x, gate_out=gate_out)
        if isinstance(result, tuple):
            output, gate, individual_outputs = result
        else:
            output, gate, individual_outputs = result, None, None
        if output.shape[-1] != self.pre_len:
            raise RuntimeError(f'TESTAM output length {output.shape[-1]} != pre_len {self.pre_len}')
        prediction = output.permute(0, 2, 1, 3).contiguous()  # [B,N,V,H]
        return {
            'prediction': prediction,
            'gate': gate,
            'individual_outputs': individual_outputs,
        }
