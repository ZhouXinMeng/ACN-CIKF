"""Shared encoder: temporal, spatial and variable branches."""

import torch.nn as nn

from Embedding import DataEmbedding
from SpaFEM_Optimized import Spatial_Feature_Extraction_Module
from TemFEM import Temporal_Feature_Extraction_Module
from VarFEM import Variable_Feature_Extraction_Module


class Decouple_Layer(nn.Module):
    """Three parallel branches; each sees the same history window."""

    def __init__(self, var_dim, input_dim, hid_dim, lag, d_k, d_model, n_heads, dropout):
        super().__init__()
        self.var_dim = int(var_dim)

        self.data_embedding = DataEmbedding(input_dim, d_model)
        self.temporal_layer = Temporal_Feature_Extraction_Module(
            embed_size=d_model,
            heads=n_heads,
            time_num=lag,
            dropout=dropout,
            forward_expansion=4,
        )
        self.spatial_layer = Spatial_Feature_Extraction_Module(
            in_channels=input_dim,
            out_channels=hid_dim,
        )
        self.variant_layer = Variable_Feature_Extraction_Module(n_heads, lag, d_k)
        self.variant_conv = nn.Linear(self.var_dim, d_model)

    def forward(self, x, adj_mx, mask=None):
        temporal = self.temporal_layer(self.data_embedding(x))
        spatial = self.spatial_layer(x, adj_mx, mask)
        variable = self.variant_conv(self.variant_layer(x[:, :, :, : self.var_dim]))
        return temporal, spatial, variable
