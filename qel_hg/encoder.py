"""Offline attributes -> independent projections -> concatenation MLP fusion."""
import torch
from torch import nn
from .nn_utils import mlp

BRANCHES = {'drug': ('morgan', 'molformer'), 'microbe': ('taxonomy', 'sapbert'),
            'disease': ('mesh', 'doid', 'sapbert')}


class EntityEncoder(nn.Module):
    """No entity-ID parameters. Modes: raw, projected, fused.

    raw: nested features[kind][branch] [N,input_dim]; projected: [N,P];
    fused: features[kind] [N,H]. masks[kind] is bool [N,num_branches].
    Invalid rows are zeroed both before AND after biased projection; fusion is
    zeroed for entities with no available modality. Sparse COO input is supported.
    """
    def __init__(self, input_dims, config, input_mode='raw'):
        super().__init__()
        if input_mode not in ('raw', 'projected', 'fused'):
            raise ValueError('input_mode must be raw/projected/fused')
        self.input_mode, self.config = input_mode, config
        self.input_dims = dict(input_dims)
        self.projectors = nn.ModuleDict()
        self.fusions = nn.ModuleDict()
        p, h = config.feature_projection_dim, config.entity_hidden_dim
        for kind, branches in BRANCHES.items():
            if input_mode == 'raw':
                for branch in branches:
                    key = f'{kind}_{branch}'
                    self.projectors[key] = nn.Sequential(nn.Linear(input_dims[key], p), nn.GELU(),
                                                        nn.Dropout(config.dropout), nn.LayerNorm(p))
            if input_mode != 'fused':
                self.fusions[kind] = mlp(len(branches) * p, h, h, config.dropout, norm=True)

    def forward(self, features, masks=None):
        encoded = {}
        parameter = next(self.parameters(), None)
        dtype = parameter.dtype if parameter is not None else torch.float32
        for kind, branches in BRANCHES.items():
            if self.input_mode == 'fused':
                x = features[kind]
                if x.ndim != 2 or x.shape[-1] != self.config.entity_hidden_dim or not torch.isfinite(x).all():
                    raise ValueError('Fused entity input must be finite [N,H]')
                encoded[kind] = x
                continue
            first = features[kind][branches[0]]
            n = first.shape[0]
            mask = torch.ones(n, len(branches), device=first.device, dtype=torch.bool) if masks is None else masks[kind]
            if mask.shape != (n, len(branches)) or mask.dtype != torch.bool or mask.device != first.device:
                raise ValueError(f'Invalid {kind} modality mask')
            parts = []
            for column, branch in enumerate(branches):
                x = features[kind][branch]
                if x.layout != torch.strided:
                    x = x.to_dense()
                expected = self.input_dims[f'{kind}_{branch}'] if self.input_mode == 'raw' else self.config.feature_projection_dim
                if x.shape != (n, expected):
                    raise ValueError(f'{kind}/{branch} input width or row count mismatch')
                valid = mask[:, column, None]
                x = torch.where(valid, x.to(dtype), 0)
                if not torch.isfinite(x).all():
                    raise ValueError(f'Nonfinite available features: {kind}/{branch}')
                if self.input_mode == 'raw':
                    x = self.projectors[f'{kind}_{branch}'](x)
                parts.append(torch.where(valid, x, 0))
            z = self.fusions[kind](torch.cat(parts, dim=-1))
            encoded[kind] = torch.where(mask.any(-1, keepdim=True), z, 0)
        return encoded['drug'], encoded['microbe'], encoded['disease']
