"""Compare two local mean gradients with a full-batch reference on CPU.

Run: python labs/parallel.py
Optional: torchrun --standalone --nproc-per-node=2 labs/parallel.py --gloo
"""
import argparse
from datetime import timedelta
import math
import os

import torch
import torch.distributed as dist


X = torch.tensor([-1., 1., 1., 2.], dtype=torch.float64)
Y = torch.tensor([0., 0., 0., 3.], dtype=torch.float64)
START = 1.0
RATE = 0.1


def loss(w, x, y):
    return ((w * x - y) ** 2).mean()


def gradient(x, y):
    # Every worker starts from the same parameter, with no old gradient.
    w = torch.tensor(START, dtype=torch.float64, requires_grad=True)
    loss(w, x, y).backward()
    return w.grad.item()


def local_stats(shard):
    x, y = X[shard], Y[shard]
    count = len(x)
    g = gradient(x, y)
    # Pack both candidate numerators and the sample count for one SUM.
    return torch.tensor([g, count * g, count], dtype=torch.float64)


def compare(total, split, print_results):
    mean_of_means = total[0].item() / 2
    weighted = (total[1] / total[2]).item()
    reference = gradient(X, Y)  # Only for verification on this tiny dataset.
    if total[2].item() != len(X):
        raise AssertionError("Wrong number of examples.")
    if not math.isclose(reference, weighted, rel_tol=0, abs_tol=1e-12):
        raise AssertionError("Weighted gradient differs from full-batch gradient.")
    # For these four examples the two local gradients differ at every split.
    if math.isclose(reference, mean_of_means, abs_tol=1e-12) != (split == 2):
        raise AssertionError("Unexpected result for these fixed examples.")

    if print_results:
        print(f"Shard sizes {split} + {len(X) - split}    Initial full loss {loss(START, X, Y):.6f}")
        print("Method              Gradient     Next w   Full loss after step")
        methods = [("Full batch", reference), ("Equal ranks", mean_of_means),
                   ("Equal examples", weighted)]
        for name, grad in methods:
            w = START - RATE * grad
            print(f"{name:16} {grad:+11.6f} {w:10.6f} {loss(w, X, Y):22.6f}")
        print("PASS    Weighted gradient matches the full batch.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=int, choices=[1, 2, 3], default=3,
                        help="Number of examples on rank 0. Rank 1 gets the rest.")
    parser.add_argument("--gloo", action="store_true", help="Use two torchrun CPU workers.")
    args = parser.parse_args()
    shards = [slice(0, args.split), slice(args.split, len(X))]

    if not args.gloo:
        print("One CPU process simulating two ranks")
        total = local_stats(shards[0]) + local_stats(shards[1])
        compare(total, args.split, print_results=True)
        return

    if not dist.is_available() or not dist.is_gloo_available():
        parser.error("This PyTorch build lacks Gloo. Omit --gloo for simulation.")
    if os.environ.get("WORLD_SIZE") != "2" or os.environ.get("LOCAL_WORLD_SIZE") != "2":
        parser.error("Use torchrun --standalone --nproc-per-node=2 labs/parallel.py --gloo")
    dist.init_process_group(backend="gloo", timeout=timedelta(seconds=30))
    try:
        rank = dist.get_rank()
        total = local_stats(shards[rank])
        # Every worker enters the same collective and receives the same totals.
        dist.all_reduce(total, op=dist.ReduceOp.SUM)
        if rank == 0:
            print("Two CPU processes using Gloo")
        compare(total, args.split, print_results=(rank == 0))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
