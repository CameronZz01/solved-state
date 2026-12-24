"""Strict TRM-MLP checkpoint conversion for the ICS implementation."""

import hashlib
import json
from pathlib import Path
import sys

from safetensors.torch import load_file
import torch
import yaml

ICS_HASHES = {
    'trm/model.py': '92b93e103bef7d69c56eebd0ea1744c9f28458130d6e5fbc25f925efc0ba6b72',
    'trm/layers.py': '3d05aacb24ae3d8583c3d7b1552fe9bd1a0917751e2161412cf7812e359c7940',
    'trm/roll.py': '55334e3251b59fe98745bcdb3bc0931775e9a081fd31077dacfd46474e256fe9',
    'checkpoint.py': '2f0cfb4d653571c266139394ae8465dc804f15f6d7a3d968245b87dfbe07e2e3',
    '__init__.py': 'ddd739e25b1f22f665243bcea9ef5c2bd7445ac7652db05ea71109fad49750dd',
    'trm/__init__.py': '8fd237f1be4aeba1d2acf477a13bffefdba1f0f245ba03a758566ec6c930178a',
}
FILES = {
    'GAR': (
        'TRM-MLP-Sudoku-Extreme.pt',
        'b456fbfbeb443bb84d0eec47b7b271d771fef6d189a0d6efd820a7c1b64702b8',
        'TRM-MLP-Sudoku-Extreme.yaml',
        '612187933e05db2c27a6ebd1ec204d936a61519b50564ec11339f729efc8cd0f',
    ),
    'gaoxin': (
        'step_16275',
        '20e9dc7ebf83b9b41a8b3f58f5fd94ee3a7eb0b0d245bdeeb14e2f1488d1daaf',
        'all_config.yaml',
        '811e64a1fa2e923e601791339b736bb3bab8bd350778ba116908d7965c021777',
    ),
    'jgalego': (
        'model.safetensors',
        '78194e8e076bc6b59b0c78a4e35ec119cbff30a715c41193ca6796b2004720c4',
        'config.json',
        '0c9ce36f24a378c360a73cf96cfc8874ad86da600bad57a54b872f2bf5179c41',
    ),
}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify(path, expected):
    require(digest(path) == expected, f'Digest mismatch for {path}')


def mapped_name(name, key):
    if name != 'jgalego':
        require(key.startswith('_orig_mod.model.inner.'), 'Unexpected wrapper')
        return key.removeprefix('_orig_mod.model.')
    special = {
        'y_init': 'H_init',
        'z_init': 'L_init',
        'embed_tokens': 'embed_tokens.embedding_weight',
        'puzzle_emb': 'puzzle_emb.weights',
    }
    return 'inner.' + ('L_level.' if key.startswith('layers.') else '') + special.get(key, key)


def load_weights(name, model, base):
    fn, sha, cfg, cfg_sha = FILES[name]
    verify(base / fn, sha)
    verify(base / cfg, cfg_sha)
    if name == 'jgalego':
        spec = json.loads((base / cfg).read_text())
        require(
            spec
            == dict(
                hidden_size=512,
                num_heads=8,
                layers=2,
                h_cycles=3,
                l_cycles=6,
                halt_max_steps=16,
                mlp_t=True,
            ),
            'Wrong config',
        )
        raw = load_file(str(base / fn), device='cpu')
    else:
        spec = yaml.safe_load((base / cfg).read_text())
        require(spec['ema'] is True and spec['ema_rate'] == 0.999, 'EMA config')
        for k, v in {
            'H_cycles': 3,
            'L_cycles': 6,
            'H_layers': 0,
            'L_layers': 2,
            'expansion': 4,
            'hidden_size': 512,
            'pos_encodings': 'none',
            'puzzle_emb_len': 16,
            'puzzle_emb_ndim': 512,
            'mlp_t': True,
            'no_ACT_continue': True,
            'halt_max_steps': 16,
        }.items():
            require(spec['arch'][k] == v, f'Wrong config {k}')
        raw = torch.load(base / fn, map_location='cpu', weights_only=True)
    schema = model.state_dict()
    converted = {}
    for k, value in raw.items():
        key = mapped_name(name, k)
        require(key in schema and key not in converted, f'Unexpected or duplicate key {key}')
        require(type(value) is torch.Tensor and value.shape == schema[key].shape, f'Wrong tensor {key}')
        expected = (
            torch.bfloat16
            if name != 'jgalego' and key in ('inner.H_init', 'inner.L_init')
            else torch.float32
        )
        require(value.dtype == expected and torch.isfinite(value).all().item(), f'Dtype or nonfinite {key}')
        converted[key] = value.float()
    require(len(converted) == len(schema) == 15, 'Tensor count')
    model.load_state_dict(converted, strict=True)
    require(all(torch.equal(x, converted[k]) for k, x in model.state_dict().items()), 'After-load mismatch')


class LocalTRM:
    def __init__(self, model):
        self.model = model

    def initial(self, x):
        return self.model.initial_state(x.shape[0])

    def step(self, x, state):
        ids = torch.zeros(x.shape[0], dtype=torch.int32, device=x.device)
        h, l, logits, q = self.model.segment(state[0], state[1], x, ids)
        return (h, l), logits.argmax(-1), q


def load(name, code, weights, device):
    for rel, sha in ICS_HASHES.items():
        verify(code / 'ics' / rel, sha)
    sys.path.insert(0, str(code.resolve()))
    from ics.trm.model import TRM, TRMConfig

    require(
        Path(sys.modules[TRM.__module__].__file__).resolve() == code.resolve() / 'ics/trm/model.py',
        'Unexpected ICS import',
    )
    model = TRM(
        TRMConfig(
            seq_len=81,
            vocab_size=11,
            pos_encodings='none',
            mlp_t=True,
            forward_dtype='float32',
            batch_size=64,
        )
    )
    load_weights(name, model, weights)
    return LocalTRM(model.to(device).eval())
