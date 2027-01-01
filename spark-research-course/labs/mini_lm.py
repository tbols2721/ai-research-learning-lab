"""Train a tiny causal language model on a copy task. See guides/mini_lm.md."""
import argparse
import copy
import itertools
import json
import math
import platform
import statistics
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

# Each message has four symbols drawn from {0,...,7}. Token 8 separates the copies.
K, LENGTH, WIDTH = 8, 4, 32
SEP = K
SPLIT_SEED = 1729
LR = 0.003


def make_splits():
    """Shuffle the entire finite population once, independently of the model seed."""
    rows = torch.tensor(list(itertools.product(range(K), repeat=LENGTH)))
    order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(SPLIT_SEED))
    train, valid, test = rows[order].split([3072, 512, 512])
    assert len(torch.unique(torch.cat([train, valid, test]), dim=0)) == len(rows)
    return train, valid, test


def prompt(rows, hide):
    # The two conditions have the same positions, number of tokens and targets.
    prefix = torch.full_like(rows, SEP) if hide else rows
    separator = torch.full_like(rows[:, :1], SEP)
    return torch.cat([prefix, separator], dim=1)


def inputs(rows, hide):
    # [a,b,c,d,SEP,a,b,c] -> use the last four logits to predict [a,b,c,d].
    # The suffix contains only earlier answers for each causal prediction.
    return torch.cat([prompt(rows, hide), rows[:, :-1]], dim=1)


class MiniLM(nn.Module):
    """One attention head, one causal block and a classifier over the eight symbols."""

    def __init__(self):
        super().__init__()
        # These two switches are varied one at a time in paired.py.
        self.use_position = True
        self.use_scale = True
        self.token = nn.Embedding(K + 1, WIDTH)
        self.position = nn.Embedding(2 * LENGTH, WIDTH)
        self.norm = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.proj = nn.Linear(WIDTH, WIDTH)
        self.ff = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 2 * WIDTH),
                                nn.GELU(), nn.Linear(2 * WIDTH, WIDTH))
        self.readout = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, K))
        # A True entry is a future key. It must be masked before softmax.
        size = 2 * LENGTH
        self.register_buffer("future", torch.ones(size, size, dtype=torch.bool).triu(1))

    def forward(self, ids):
        t = ids.shape[1]
        x = self.token(ids)
        if self.use_position:
            x = x + self.position(torch.arange(t, device=ids.device))
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=-1)    # [batch, time, width]
        scores = q @ k.transpose(-1, -2)
        if self.use_scale:
            scores = scores / math.sqrt(WIDTH)
        scores = scores.masked_fill(self.future[:t, :t], -torch.inf)
        x = x + self.proj(scores.softmax(dim=-1) @ v)
        x = x + self.ff(x)
        return self.readout(x)                               # [batch, time, K]


@torch.no_grad()
def check_causality(model, rows):
    """Changing tokens strictly after a cut must preserve every earlier logit."""
    model.eval()
    ids = inputs(rows[:8], hide=False)
    reference = model(ids)
    for cut in range(1, ids.shape[1]):
        changed = ids.clone()
        changed[:, cut:] = (changed[:, cut:] + 1) % (K + 1)
        torch.testing.assert_close(model(changed)[:, :cut], reference[:, :cut],
                                   rtol=1e-5, atol=1e-5)
    # Hiding the prefix must leave an identical initial prompt for every message.
    assert torch.all(prompt(rows[:8], hide=True) == SEP).item()


@torch.no_grad()
def evaluate(model, rows, hide):
    model.eval()
    # Teacher forcing supplies the TRUE earlier symbols to the model.
    logits = model(inputs(rows, hide))[:, LENGTH:]
    loss = F.cross_entropy(logits.reshape(-1, K), rows.reshape(-1))
    accuracy = (logits.argmax(-1) == rows).float().mean()

    # Greedy generation starts from the prompt and uses its OWN earlier outputs.
    ids = prompt(rows, hide)
    for _ in range(LENGTH):
        next_id = model(ids)[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat([ids, next_id], dim=1)
    generated = ids[:, -LENGTH:]
    exact = (generated == rows).all(dim=1).float().mean()
    return dict(loss_nats=loss.item(), token_accuracy=accuracy.item(),
                greedy_exact=exact.item(), sample_target=rows[0].tolist(),
                sample_generated=generated[0].tolist())


def train_one(model, train, batches, hide):
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    loss_log = []
    model.train()
    for step, batch_ids in enumerate(batches, 1):
        rows = train[batch_ids]
        logits = model(inputs(rows, hide))[:, LENGTH:]
        loss = F.cross_entropy(logits.reshape(-1, K), rows.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step in (1, len(batches) // 2, len(batches)):
            if not math.isfinite(loss.item()):
                raise FloatingPointError("Nonfinite training loss")
            loss_log.append(dict(step=step, train_batch_loss_nats=loss.item()))
    return loss_log


def run(args):
    requested = args.device
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Check GPU access or choose --device cpu.")
    device = torch.device(requested)
    if requested == "cpu":
        torch.set_num_threads(1)  # Avoid large thread-pool overhead on tiny matrices.
    train, valid, test = make_splits()
    split = "test" if args.final else "validation"
    held = test if args.final else valid
    common = int(torch.bincount(train.flatten()).argmax())
    baselines = dict(uniform_loss_nats=math.log(K), uniform_token_accuracy=1 / K,
                     uniform_exact=K ** -LENGTH, most_frequent_symbol=common,
                     constant_token_accuracy=(held == common).float().mean().item())
    train, held = train.to(device), held.to(device)
    report = dict(split=split, split_seed=SPLIT_SEED, steps=args.steps, seeds=args.seeds,
                  batch_size=args.batch_size, learning_rate=LR, smoke=args.smoke,
                  symbols=K, length=LENGTH, width=WIDTH, train_examples=len(train),
                  eval_examples=len(held), python=platform.python_version(),
                  torch=str(torch.__version__), device=str(device),
                  gpu=torch.cuda.get_device_name() if requested == "cuda" else None,
                  baselines=baselines, results=[])
    print(f"{device} | {split} | {len(train)} train | {len(held)} held out")
    print("Seed    Context       Loss     Token accuracy    Exact sequences")
    deltas = []
    for seed in args.seeds:
        torch.manual_seed(seed)
        initial = MiniLM().to(device)
        check_causality(initial, train)
        report["parameters"] = sum(p.numel() for p in initial.parameters())
        generator = torch.Generator().manual_seed(seed)
        batches = torch.randint(len(train), (args.steps, args.batch_size),
                                generator=generator).to(device)
        pair = []
        for hide in (False, True):
            name = "hidden" if hide else "visible"
            model = copy.deepcopy(initial)
            history = train_one(model, train, batches, hide)
            check_causality(model, train)
            metrics = evaluate(model, held, hide)
            report["results"].append(dict(seed=seed, context=name, history=history, **metrics))
            pair.append(metrics["token_accuracy"])
            print(f"{seed:4}    {name:9} {metrics['loss_nats']:8.4f}"
                  f" {metrics['token_accuracy']:14.2%} {metrics['greedy_exact']:17.2%}")
        deltas.append(pair[0] - pair[1])

    report["paired_token_accuracy_differences"] = deltas
    report["mean_difference"] = statistics.mean(deltas)
    report["sample_sd_difference"] = statistics.stdev(deltas) if len(deltas) > 1 else None
    print(f"Mean visible minus hidden accuracy = {statistics.mean(deltas) * 100:.2f} points")
    output = args.out or Path("runs") / ("mini_lm_smoke.json" if args.smoke
                                        else f"mini_lm_{split}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37])
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--out", type=Path, help="JSON report. Reusing a path replaces it.")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--smoke", action="store_true", help="One seed, 8 steps, validation only")
    choice.add_argument("--final", action="store_true", help="Score the held-back test set")
    config = parser.parse_args()
    if config.smoke:
        config.seeds, config.steps = config.seeds[:1], 8
    if min(config.steps, config.batch_size) < 1 or len(set(config.seeds)) < len(config.seeds):
        parser.error("Use positive steps and batch size, with unique seeds.")
    run(config)
