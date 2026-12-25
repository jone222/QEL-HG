"""Frozen datasets. Attribute row order is the entity index order."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import numpy as np
import torch

BRANCHES = {'drug': ('morgan', 'molformer'), 'microbe': ('taxonomy', 'sapbert'),
            'disease': ('mesh', 'doid', 'sapbert')}

@dataclass
class EntityData:
    features: dict
    masks: dict
    quality: dict
    dimensions: dict

    def to(self, device):
        return EntityData({k: {b: t.to(device) for b, t in v.items()} for k, v in self.features.items()},
                          {k: v.to(device) for k, v in self.masks.items()},
                          {k: v.to(device) for k, v in self.quality.items()}, self.dimensions)


def load_features(folder, sizes):
    features, masks, quality, dimensions = {}, {}, {}, {}
    for (kind, branches), count in zip(BRANCHES.items(), sizes):
        with np.load(Path(folder) / (kind + '.npz'), allow_pickle=False) as z:
            features[kind] = {}
            mask = z['modality_mask'].astype(bool)
            if mask.shape != (count, len(branches)):
                raise ValueError('Feature mask shape mismatch: ' + kind)
            masks[kind] = torch.from_numpy(mask.copy())
            quality[kind] = torch.from_numpy(z['quality_flags'].astype(np.float32))
            dimensions['quality_' + kind] = quality[kind].shape[1]
            for branch in branches:
                x = z[branch].astype(np.float32)
                if x.ndim != 2 or len(x) != count or not np.isfinite(x).all():
                    raise ValueError('Invalid features: ' + kind + '/' + branch)
                features[kind][branch] = torch.from_numpy(x)
                dimensions[kind + '_' + branch] = x.shape[1]
    return EntityData(features, masks, quality, dimensions)


def load_split(folder, split):
    with np.load(Path(folder) / (split + '.npz'), allow_pickle=False) as z:
        positive, negative = z['positive'], z['negative']
    return (np.concatenate((positive, negative)),
            np.concatenate((np.ones(len(positive)), np.zeros(len(negative)))).astype(np.float32))


def read_manifest(folder, verify=True):
    folder = Path(folder)
    manifest = json.loads((folder / 'manifest.json').read_text())
    if verify:
        for name, expected in manifest['sha256'].items():
            if hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected:
                raise ValueError('Data checksum mismatch: ' + name)
    return manifest
