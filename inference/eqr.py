"""Read only float32 tensors from pinned EqR archives without executing pickle objects."""

import sys
from dataclasses import dataclass
import hashlib
from pathlib import Path
import pickletools
import zipfile

import numpy as np
import torch
import yaml


CHECKPOINTS = {
    2077: '11f1f8bb4565b1646a0dba2272a2426046ac1e50fdde0da4141e4f5ca01a9f42',
    2177: 'bfd3fe9bc12295ed895c6899d6d36e68a872db7ebf15e6408e5c21f809327407',
    2277: 'b7d2c353fd262259ce87724ed17adba3e46960f34a0abe14a897a3cc915caedf',
}
CONFIGS = {
    2077: '0cadc73c7238efff10a292243d3e06a33e3bac1a65ceb04398986723d6896418',
    2177: 'c17260a604688fe259185d5eaaea8fbf86b156a81b8523c66dafd1ea73850c50',
    2277: 'e852a4d602731ae141c2d7884e3386c595e672e2d84682205770ffe8c3769c8c',
}
PREFIX = '_orig_mod.model.inner.'


def need(ok, message):
    if not ok:
        raise ValueError(message)


def checked(path, expected):
    with path.open('rb') as fp:
        need(
            hashlib.file_digest(fp, 'sha256').hexdigest() == expected, f'file digest mismatch: {path.name}'
        )
    return path


@dataclass(frozen=True)
class Symbol:
    name: str


@dataclass(frozen=True)
class Record:
    tag: object
    fields: tuple


def metadata(payload):
    """Strict, data-only subset of the archive layout. No pickle execution."""
    stack, memo, mark, globals_seen = [], {}, object(), set()

    def span():
        items = []
        while stack[-1] is not mark:
            items.append(stack.pop())
        stack.pop()
        return items[::-1]

    for op, arg, pos in pickletools.genops(payload):
        code = op.name
        if code == 'PROTO':
            need(pos == 0 and arg == 2, 'protocol')
        elif code == 'MARK':
            stack.append(mark)
        elif code in ('BINUNICODE', 'BININT', 'BININT1', 'BININT2', 'LONG1', 'BINFLOAT', 'NONE'):
            stack.append(arg)
        elif code in ('NEWTRUE', 'NEWFALSE'):
            stack.append(code == 'NEWTRUE')
        elif code == 'GLOBAL':
            globals_seen.add(arg)
            stack.append(Symbol(arg))
        elif code in ('BINPUT', 'LONG_BINPUT'):
            need(arg not in memo, 'duplicate memo')
            memo[arg] = stack[-1]
        elif code in ('BINGET', 'LONG_BINGET'):
            stack.append(memo[arg])
        elif code == 'EMPTY_TUPLE':
            stack.append(())
        elif code == 'EMPTY_DICT':
            stack.append({})
        elif code == 'EMPTY_LIST':
            stack.append([])
        elif code == 'TUPLE':
            stack.append(tuple(span()))
        elif code in ('TUPLE1', 'TUPLE2', 'TUPLE3'):
            n = int(code[-1])
            stack[-n:] = [tuple(stack[-n:])]
        elif code in ('SETITEM', 'SETITEMS'):
            items = span() if code == 'SETITEMS' else [stack.pop(), stack.pop()][::-1]
            need(type(stack[-1]) is dict and len(items) % 2 == 0, 'dictionary')
            for k, v in zip(items[::2], items[1::2]):
                need(k not in stack[-1], 'duplicate map key')
                stack[-1][k] = v
        elif code in ('APPEND', 'APPENDS'):
            items = span() if code == 'APPENDS' else [stack.pop()]
            need(type(stack[-1]) is list, 'list')
            stack[-1].extend(items)
        elif code == 'BINPERSID':
            stack.append(Record('storage_ref', stack.pop()))
        elif code in ('REDUCE', 'NEWOBJ'):
            args, sign = stack.pop(), stack.pop()
            need(type(args) is tuple and isinstance(sign, Symbol), 'metadata expression')
            stack.append(
                {} if sign.name == 'collections OrderedDict' and args == () else Record(sign, args)
            )
        elif code == 'BUILD':
            stack.pop()  # discard training object attributes or OrderedDict._metadata
        elif code == 'STOP':
            need(len(stack) == 1 and pos + 1 == len(payload) and type(stack[0]) is dict, 'metadata end')
            return stack[0], sorted(globals_seen)
        else:
            raise ValueError(f'unknown metadata token {code} at {pos}')
    raise ValueError('missing metadata terminator')


def read(seed, model, assets):
    folder = assets / f'seed{seed}'
    path = checked(folder / 'train_state_step50000.pth', CHECKPOINTS[seed])
    need(
        f'{CHECKPOINTS[seed]}  seed{seed}/{path.name}' in (assets / 'SHA256SUMS').read_text().splitlines(),
        'publisher SHA256SUMS',
    )
    cfg = yaml.safe_load(checked(folder / 'all_config.yaml', CONFIGS[seed]).read_text())
    need(cfg['seed'] == seed and cfg['ema'] and cfg['ema_rate'] == 0.999, 'config')
    report = dict(
        seed=seed,
        ckpt_sha256=CHECKPOINTS[seed],
        config_sha256=CONFIGS[seed],
        loader='static pickletools metadata and ZIP float32 arrays, no pickle object construction',
    )
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        (meta,) = [k for k in names if k.endswith('/data.pkl')]
        base = meta.removesuffix('data.pkl')
        need(len(set(names)) == len(names) and z.getinfo(meta).file_size < 65536, 'members')
        need(z.read(base + 'byteorder') == b'little', 'byte order')
        data, report['inert_symbols'] = metadata(z.read(meta))
        need(data['step'] == data['total_steps'] == 50000, 'training step')
        train = data['config']
        need(train['seed'] == seed and train['ema'] and train['load_checkpoint'] is None, 'train metadata')
        need(train['arch'] == cfg['arch'], 'checkpoint arch differs from YAML')
        need(train['ema_rate'] == data['ema']['mu'] == cfg['ema_rate'], 'EMA metadata')
        report.update(
            step=data['step'],
            ema_mu=data['ema']['mu'],
            load_checkpoint=train['load_checkpoint'],
            saved_arch=train['arch'],
        )
        consumed = set()

        def read_group(which, fields, expected):
            need(set(fields) == {PREFIX + k for k in expected}, f'{which} keys')
            weights, details = {}, {}
            for key, target in expected.items():
                r = fields[PREFIX + key]
                need(r.tag == Symbol('torch._utils _rebuild_tensor_v2'), 'weight record')
                storage, offset, shape, stride, requires_grad, hooks = r.fields
                typ, dtype, storage_id, location, total = storage.fields
                need(
                    storage.tag == 'storage_ref'
                    and typ == 'storage'
                    and dtype == Symbol('torch FloatStorage'),
                    f'{which}/{key} storage type',
                )
                need(
                    shape == tuple(target.shape)
                    and stride == target.stride()
                    and target.dtype == torch.float32
                    and offset == 0
                    and total == target.numel()
                    and requires_grad is False
                    and hooks == {},
                    f'{which}/{key} shape, stride or dtype',
                )
                need(storage_id.isdecimal() and storage_id not in consumed, 'storage id')
                consumed.add(storage_id)
                member = base + 'data/' + storage_id
                need(z.getinfo(member).file_size == total * 4, 'storage length')
                raw = z.read(member)
                tensor = torch.from_numpy(np.frombuffer(raw, dtype='<f4').reshape(shape).copy())
                need(torch.isfinite(tensor).all().item(), f'{which}/{key} nonfinite')
                weights[key] = tensor
                details[key] = dict(
                    shape=list(shape),
                    dtype=str(tensor.dtype),
                    storage=storage_id,
                    location=location,
                    sha256=hashlib.sha256(raw).hexdigest(),
                )
            report[which] = details
            return weights

        raw = read_group('model', data['model'], model.state_dict())
        ema = read_group('ema_shadow', data['ema']['shadow'], dict(model.named_parameters()))
        need(set(raw) - set(ema) == {'puzzle_emb.weights'}, 'expected persistent buffer only')
        report.update(
            ema_nonparameter_exclusion=sorted(set(raw) - set(ema)),
            raw_ema_changed_tensors=sum(not torch.equal(raw[k], v) for k, v in ema.items()),
            effective_numel=sum(t.numel() for t in raw.values()),
        )
        return raw, ema, report


OFFICIAL = {
    'models/eqr.py': 'd6e08e3842f986719dd36ca3822b01457dd73b7a11c82c9b0da9053c8d437c28',
    'models/layers.py': '2e240dd815c79a8c93f0a8705cb3da1df14d8037b15accf02fc170e3497c3377',
    'models/sparse_embedding.py': '39fee8956e161237aa912fad17dd0fec6d49e8773dd7288986c6fe494514c8df',
    'models/common/__init__.py': '1b4775d7339087c114b9e5bb5df444acc648c89449d88e341e56b79b5455dd4e',
    'utils/printing.py': 'ec66876c45638801f745bbbc9dca2defa85bd97fd83d76b3bceb56b648c49943',
    'models/__init__.py': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
    'utils/__init__.py': '3f61c91c5d587287bc6da27dbc8b14a37c5cd01a6144aa5b3d52b1359bd8426b',
    'models/ema.py': 'bcd0a4222037c3ca10f349812b4e2cfd32920f1f991fd34ae54d6e1dcda412f5',
    'config/arch/eqr.yaml': '7d6a8bb122c9cb94ab5673bd6c101d4f680d12be786ea22b4568ce64b319647d',
    'config/train/eqr_sudoku.yaml': '6c75848b05431c8ab19e6dc1a0d0b0df5015358a13093097bcaa1123bcc427ce',
}


class EqR:
    def __init__(self, inner, carry):
        self.inner = inner
        self.carry = carry

    def initial(self, x):
        n = x.shape[0]
        s = self.inner.reset_carry(
            torch.ones(n, dtype=torch.bool, device=x.device), self.inner.empty_carry(n, device=x.device)
        )
        return s.z_H, s.z_L

    def step(self, x, state):
        b = {'inputs': x, 'puzzle_identifiers': torch.zeros(len(x), device=x.device, dtype=torch.int32)}
        s, logits, q = self.inner(self.carry(*state), b)
        return (s.z_H, s.z_L), logits.argmax(-1).to(torch.uint8), q


def load(name, code, weights, device):
    for rel, sha in OFFICIAL.items():
        checked(code / rel, sha)
    sys.path.insert(0, str(code.resolve()))
    from models import eqr

    need(Path(eqr.__file__).resolve() == code.resolve() / 'models/eqr.py', 'Unexpected EqR import')
    arch = yaml.safe_load((code / 'config/arch/eqr.yaml').read_text())
    arch.update(yaml.safe_load((code / 'config/train/eqr_sudoku.yaml').read_text())['arch'])
    cfg = dict(arch, batch_size=64, seq_len=81, vocab_size=11, forward_dtype='float32')
    inner = eqr.EqRModel(cfg).inner.eval()
    raw, shadow, report = read(int(name[3:]), inner, weights)
    need(arch == report['saved_arch'], 'Architecture mismatch')
    inner.load_state_dict(raw | shadow, strict=True)
    c = inner.config
    need(
        (c.H_cycles, c.L_cycles, c.seq_len, c.hidden_size, c.halt_max_steps) == (3, 6, 97, 512, 16),
        'Model dimensions',
    )
    need(c.H_init_std == c.L_init_std == 1.0 and inner.L_level.noise_scale == 0.01, 'Noise settings')
    return EqR(inner.to(device), eqr.LatentCarry)
