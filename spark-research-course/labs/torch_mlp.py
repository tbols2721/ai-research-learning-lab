"""Audit PyTorch against NumPy, then train the same two-layer classifier.

Run from the kit directory with python labs/torch_mlp.py --device auto --smoke.
"""
import numpy as np
import torch
from torch.nn import functional as F
import manual_mlp as manual


def tensors(split, device):
    x, y = split
    return torch.tensor(x, device=device), torch.tensor(y, device=device)


def parameters(p, device):
    # torch.tensor copies the values. The NumPy reference stays independent.
    return {k: torch.tensor(v, device=device, requires_grad=True) for k, v in p.items()}


def forward(x, p):
    h = torch.tanh(x @ p["W1"] + p["b1"])
    return h @ p["W2"] + p["b2"]


def compare(name, actual, expected):
    values = actual.detach().cpu().numpy()
    error = np.max(np.abs(values - expected))
    print(f"{name:12}   max absolute difference = {error:.3e}")
    np.testing.assert_allclose(values, expected, rtol=1e-8, atol=1e-10, equal_nan=False)


def audit(split, p, device, lr):
    """The audit uses a throwaway copy, so both full runs start at step zero."""
    x, y = split
    h, scores = manual.forward(x, p)
    loss, ds = manual.cross_entropy(scores, y)
    gradients = manual.backward(x, h, ds, p)

    xt, yt = tensors(split, device)
    pt = parameters(p, device)
    optimizer = torch.optim.SGD(pt.values(), lr=lr)
    output = forward(xt, pt)
    value = F.cross_entropy(output, yt)  # Takes raw scores and averages over examples.
    compare("scores", output, scores)
    compare("loss", value, loss)
    value.backward()
    for name in pt:
        compare("gradient " + name, pt[name].grad, gradients[name])
    optimizer.step()
    for name in pt:
        compare("update " + name, pt[name], p[name] - lr * gradients[name])


@torch.no_grad()
def metrics(split, p):
    x, y = split
    scores = forward(x, p)
    loss = F.cross_entropy(scores, y).item()
    if not np.isfinite(loss):
        raise FloatingPointError("Non-finite loss")
    acc = (scores.argmax(dim=1) == y).double().mean().item()
    return loss, acc


def fit(splits, p, device, args):
    train, valid, test = splits
    train = tensors(train, device)
    valid = tensors(valid, device)
    pt = parameters(p, device)
    optimizer = torch.optim.SGD(pt.values(), lr=args.lr)
    for step in range(args.steps + 1):
        if step in {0, 1, args.steps} or step % 50 == 0:
            loss, acc = metrics(train, pt)
            val_loss, val_acc = metrics(valid, pt)
            print(f"step {step:4d}   train {loss:.5f} / {acc:.1%}   "
                  f"validation {val_loss:.5f} / {val_acc:.1%}")
        if step == args.steps:
            break
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(forward(train[0], pt), train[1])
        loss.backward()
        optimizer.step()
    if args.test:
        loss, acc = metrics(tensors(test, device), pt)
        print(f"Test loss = {loss:.5f}   accuracy = {acc:.1%}")


if __name__ == "__main__":
    args = manual.options(__doc__, torch_mode=True)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check the container GPU setting or use --device cpu.")
    torch.set_num_threads(1)  # The toy matrices are too small to benefit from many CPU threads.
    print(f"PyTorch {torch.__version__}   device={device}   {vars(args)}")
    splits, p = manual.setup(args.seed, args.hidden)
    audit(splits[0], p, device, args.lr)
    fit(splits, p, device, args)
