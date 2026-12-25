from torch import nn

def mlp(in_dim, hidden, out_dim, dropout=0., norm=False):
    layers = [nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, out_dim)]
    if norm:
        layers.append(nn.LayerNorm(out_dim))
    return nn.Sequential(*layers)

