"""Train a small causal byte model on disjoint local documents. See guides/text_lm.md."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.mix = nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width),
                                 nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x):
        b, t, d = x.shape
        qkv = self.qkv(self.norm(x)).reshape(b, t, 3, self.heads, d // self.heads)
        q, k, v = (part.transpose(1, 2) for part in qkv.unbind(2))
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.)
        x = x + self.mix(attn.transpose(1, 2).reshape(b, t, d))
        return x + self.mlp(x)


class ByteLM(nn.Module):
    def __init__(self, context, width, layers, heads=4):
        super().__init__()
        self.embed = nn.Embedding(256, width)
        self.pos = nn.Embedding(context, width)
        self.layers = nn.Sequential(*(Block(width, heads) for _ in range(layers)))
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 256))

    def forward(self, ids):
        x = self.embed(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))
        return self.output(self.layers(x))


def corpus(root, context):
    # A fixed list keeps the experiment independent of student files in this folder.
    groups = {'train': ['foundations', 'regression', 'mlp', 'axpy', 'gpu_bench', 'parallel'],
              'validation': ['cache', 'mini_lm']}
    records, seen, documents = [], set(), {}
    for split, names in groups.items():
        documents[split] = []
        for name in names:
            data = (root / (name + '.md')).read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if digest in seen or len(data) <= context:
                raise ValueError(f'Duplicate or too short: {name}')
            seen.add(digest)
            records.append(dict(document=name, split=split, bytes=len(data), sha256=digest))
            documents[split].append(torch.tensor(list(data), dtype=torch.long))
    return documents['train'], documents['validation'], records


def sample_windows(docs, batch, context, generator):
    # Uniform over documents, then over valid start positions. No cross-document labels.
    rows = []
    for _ in range(batch):
        doc = docs[torch.randint(len(docs), (1,), generator=generator).item()]
        start = torch.randint(len(doc) - context, (1,), generator=generator).item()
        rows.append(doc[start:start + context + 1])
    both = torch.stack(rows)
    return both[:, :-1], both[:, 1:]


@torch.no_grad()
def validate(model, fixed):
    model.eval()
    x, y = fixed
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    model.train()
    return loss.item() / math.log(2)


@torch.no_grad()
def causal_check(model, batch):
    x = batch[:2].clone()
    t = x.shape[1] // 2
    first = model(x)[:, :t]
    x[:, t:] = (x[:, t:] + 1) % 256
    torch.testing.assert_close(first, model(x)[:, :t], atol=1e-5, rtol=1e-5)


def sync(device):
    if device == 'cuda':
        torch.cuda.synchronize()


def run(args):
    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable. Check the GPU runtime or choose --device cpu.')
    if device == 'cpu':
        torch.set_num_threads(2)
    cfg = {'smoke': (32, 32, 1, 4, 4), 'small': (128, 128, 3, 8, 150),
           'medium': (256, 256, 4, 16, 300)}
    context, width, layers, batch, steps = cfg[args.size]
    if args.steps is not None:
        steps = args.steps
    train, val, records = corpus(Path(__file__).resolve().parents[1] / 'guides', context)
    # All seeds evaluate the same 32 windows within a preset and data revision.
    fixed = tuple(z.to(device) for z in sample_windows(
        val, 32, context, torch.Generator().manual_seed(181)))
    draws = torch.Generator().manual_seed(args.seed)
    torch.manual_seed(args.seed)
    model = ByteLM(context, width, layers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0005)
    causal_check(model, fixed[0])
    params = sum(p.numel() for p in model.parameters())
    counts = torch.bincount(torch.cat(train), minlength=256).double() + 1
    unigram = -(counts / counts.sum()).log2()[fixed[1].cpu()].mean().item()
    initial = validate(model, fixed)
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    sync(device)
    start = time.perf_counter()
    for _ in range(steps):
        x, y = sample_windows(train, batch, context, draws)
        logits = model(x.to(device))
        loss = F.cross_entropy(logits.flatten(0, 1), y.to(device).flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    sync(device)
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() if device == 'cuda' else None
    final = validate(model, fixed)
    causal_check(model, fixed[0])
    report = dict(size=args.size, seed=args.seed, device=device, torch=str(torch.__version__),
                  gpu=torch.cuda.get_device_name() if device == 'cuda' else None,
                  steps=steps, parameters=params, context=context, width=width, layers=layers,
                  batch=batch, bytes_scored_in_training=steps*batch*context,
                  training_seconds=elapsed, peak_allocated_tensor_bytes=peak,
                  validation_bits_per_byte=dict(uniform=8., train_unigram=unigram,
                                                initial=initial, final=final),
                  validation_windows=32, validation_seed=181, files=records)
    out = args.out or Path('runs') / f'text_{args.size}_seed{args.seed}.json'
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(f'{device}   {params:,} parameters   {steps} steps   {elapsed:.3f} training seconds')
    print(f'Validation bits per byte: uniform 8, unigram {unigram:.3f}, initial {initial:.3f}, final {final:.3f}')
    print('PASS. Causality and document checks passed. Metrics saved in', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'cuda', 'auto'], default='auto')
    parser.add_argument('--size', choices=['smoke', 'small', 'medium'], default='smoke')
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--steps', type=int)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.steps is not None and args.steps < 1:
        parser.error('Steps must be positive.')
    run(args)
