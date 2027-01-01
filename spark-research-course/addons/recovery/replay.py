"""Weeks 29–32. Compare a manual update, then interrupt and resume training."""

import argparse
import io

import numpy as np


RATE = 0.05
MOMENTUM = 0.8
BATCH = 5
CUT = 10
END = 20


def example():
    """A regression problem with two inputs, three hidden units and one output."""
    rng = np.random.default_rng(73)
    x = rng.normal(size=(27, 2))
    y = (x[:, :1] * x[:, 1:] + 0.2 * x[:, :1])
    shapes = [(2, 3), (3,), (3, 1), (1,)]
    params = [rng.normal(scale=0.3, size=s) for s in shapes]
    return x, y, params


def manual(x, y, params):
    w, b, v, c = params
    h = np.tanh(x @ w + b)
    error = h @ v + c - y
    loss = np.mean(error**2)
    dy = 2 * error / error.size
    dz = (dy @ v.T) * (1 - h**2)
    return loss, [x.T @ dz, dz.sum(axis=0), h.T @ dy, dy.sum(axis=0)]


def finite_differences():
    x, y, params = example()
    x, y = x[:BATCH], y[:BATCH]
    loss, grads = manual(x, y, params)
    step = 1e-5
    errors = []
    for p, gradient in zip(params, grads, strict=True):
        for index in np.ndindex(p.shape):
            old = p[index]
            p[index] = old + step
            high = manual(x, y, params)[0]
            p[index] = old - step
            low = manual(x, y, params)[0]
            p[index] = old
            numeric = (high - low) / (2 * step)
            errors.append(abs(numeric - gradient[index]))
    if not np.all(np.isfinite(errors)) or max(errors) >= 1e-7:
        raise AssertionError(f"Check the manual gradients. Errors = {errors}")
    print(f"PASS  NumPy loss {loss:.8f} | {len(errors)} derivatives | "
          f"largest absolute error {max(errors):.2e}")


def tensors(torch, device):
    x, y, initial = example()
    params = [torch.tensor(a, device=device, requires_grad=True) for a in initial]
    return torch.tensor(x, device=device), torch.tensor(y, device=device), params


def objective(torch, x, y, params):
    w, b, v, c = params
    hidden = torch.tanh(x @ w + b)
    return ((hidden @ v + c - y) ** 2).mean()


def compare_update(torch, device):
    x, y, initial = example()
    expected, grads = manual(x[:BATCH], y[:BATCH], initial)
    x, y, params = tensors(torch, device)
    opt = torch.optim.SGD(params, lr=RATE, momentum=MOMENTUM, foreach=False)
    loss = objective(torch, x[:BATCH], y[:BATCH], params)
    loss.backward()
    np.testing.assert_allclose(loss.item(), expected, rtol=1e-8, atol=1e-10)
    for p, g in zip(params, grads, strict=True):
        np.testing.assert_allclose(p.grad.cpu().numpy(), g, rtol=1e-8, atol=1e-10)
    opt.step()
    for p, start, g in zip(params, initial, grads, strict=True):
        np.testing.assert_allclose(p.detach().cpu().numpy(), start - RATE * g,
                                   rtol=1e-8, atol=1e-10)
    print(f"PASS  {device} float64 | loss, all gradients and first SGD update")


def train_to(torch, stop, saved=None, omit_momentum=False):
    """CPU only. Each call makes fresh objects. Keep all random draws on one stream."""
    x, y, params = tensors(torch, "cpu")
    opt = torch.optim.SGD(params, lr=RATE, momentum=MOMENTUM, foreach=False)
    rng = torch.Generator().manual_seed(321)
    order = torch.randperm(len(x), generator=rng)
    cursor, step = 0, 0
    if saved is not None:
        state = torch.load(io.BytesIO(saved), map_location="cpu", weights_only=True)
        with torch.no_grad():
            for p, restored in zip(params, state["params"], strict=True):
                p.copy_(restored)
        if not omit_momentum:
            opt.load_state_dict(state["optimizer"])
        rng.set_state(state["rng"])
        order, cursor, step = state["order"], state["cursor"], state["step"]

    history = []
    while step < stop:
        if cursor == len(order):
            order = torch.randperm(len(x), generator=rng)
            cursor = 0
        ids = order[cursor:cursor + BATCH]
        cursor += len(ids)
        # Noise makes restoration of the random stream testable on the next step.
        noise = 0.01 * torch.randn(x[ids].shape, generator=rng, dtype=x.dtype)
        opt.zero_grad(set_to_none=True)
        loss = objective(torch, x[ids] + noise, y[ids], params)
        loss.backward()
        opt.step()
        step += 1
        weights = torch.cat([p.detach().flatten() for p in params])
        history.append((ids, noise, loss.item(), weights))

    # The buffer holds the same bytes you could save to a local checkpoint file.
    buffer = io.BytesIO()
    torch.save({"params": [p.detach() for p in params], "optimizer": opt.state_dict(),
                "rng": rng.get_state(), "order": order, "cursor": cursor, "step": step},
               buffer)
    return history, buffer.getvalue()


def replay(torch):
    full, _ = train_to(torch, END)
    first, saved = train_to(torch, CUT)
    rest, _ = train_to(torch, END, saved)
    for i, (original, resumed) in enumerate(zip(full, first + rest, strict=True), 1):
        for field, a, b in zip(("ids", "noise", "loss", "weights"), original, resumed,
                               strict=True):
            identical = (a == b) if field == "loss" else torch.equal(a, b)
            if not identical:
                raise AssertionError(f"First mismatch at update {i}, field {field}")
    print(f"PASS  CPU replay | matched all {END} updates | "
          f"next example IDs {rest[0][0].tolist()}")

    broken, _ = train_to(torch, END, saved, omit_momentum=True)
    if broken[0][2] != rest[0][2]:
        raise AssertionError("The first loss changed before the optimizer ran.")
    gap = (broken[0][3] - rest[0][3]).abs().max().item()
    if not np.isfinite(gap) or gap <= 0:
        raise AssertionError("The negative control failed to expose missing momentum.")
    print(f"PASS  Detected missing momentum | identical loss before update {CUT + 1}"
          f" | largest weight difference after it {gap:.3e}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--numpy-only", action="store_true", help="run only finite differences")
    group.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                       help="cuda adds a GPU update check. Replay always runs on CPU.")
    args = parser.parse_args()
    finite_differences()
    if args.numpy_only:
        return
    try:
        import torch
    except ImportError as exc:
        raise SystemExit("PyTorch is required for the remaining checks. "
                         "Use the course container or choose --numpy-only.") from exc
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable. Check the Spark container.")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    compare_update(torch, "cpu")
    replay(torch)
    if args.device == "cuda":
        # GPU checks allow rounding differences. Only CPU replay requires exact equality.
        torch.use_deterministic_algorithms(False)
        print(f"GPU   {torch.cuda.get_device_name(0)}")
        compare_update(torch, "cuda")


if __name__ == "__main__":
    main()
