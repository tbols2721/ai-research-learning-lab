"""A small two-layer classifier, a manual derivative and a numerical check.

Try the exercises in guides/mlp.md before reading the functions below.
Run from the kit directory with python labs/manual_mlp.py --smoke.
"""
import argparse
import numpy as np


def make_split(rng, count):
    """One quarter of the samples lie in each quadrant. No point lies on an axis."""
    if count <= 0 or count % 4:
        raise ValueError("Use a positive sample count divisible by four")
    signs = np.array([[1., 1.], [1., -1.], [-1., 1.], [-1., -1.]])
    x = np.repeat(signs, count // 4, axis=0) * rng.uniform(0.5, 1.5, (count, 2))
    y = (x[:, 0] * x[:, 1] < 0).astype(np.int64)
    order = rng.permutation(count)
    return x[order], y[order]


def setup(seed, hidden):
    """Changing the layer width does not change the data."""
    streams = np.random.SeedSequence(seed).spawn(4)
    a, b, c, init = [np.random.default_rng(s) for s in streams]
    splits = (make_split(a, 256), make_split(b, 128), make_split(c, 256))
    scale = np.sqrt(2.0 / (hidden + 2))
    params = {
        "W1": init.normal(0, scale, (2, hidden)),
        "b1": np.zeros(hidden),
        "W2": init.normal(0, scale, (hidden, 2)),
        "b2": np.zeros(2),
    }
    return splits, params


def forward(x, p):
    h = np.tanh(x @ p["W1"] + p["b1"])         # [batch, hidden]
    scores = h @ p["W2"] + p["b2"]             # [batch, classes]
    return h, scores


def cross_entropy(scores, y):
    """Return mean loss and its derivative with respect to the raw scores."""
    n = len(y)
    if n == 0 or y.shape != (n,) or scores.shape != (n, 2):
        raise ValueError("Expected integer labels [batch] and scores [batch, 2]")
    if not np.issubdtype(y.dtype, np.integer) or np.any((y < 0) | (y > 1)):
        raise ValueError("Use class indices 0 and 1")
    if not np.isfinite(scores).all():
        raise FloatingPointError("Non-finite scores")
    shifted = scores - scores.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    loss = -log_probs[np.arange(n), y].mean()
    ds = np.exp(log_probs)
    ds[np.arange(n), y] -= 1.0
    return loss, ds / n


def backward(x, h, ds, p):
    """Backpropagate through a linear layer, tanh and the input layer."""
    dh = ds @ p["W2"].T
    dz = dh * (1.0 - h**2)
    return {"W1": x.T @ dz, "b1": dz.sum(axis=0),
            "W2": h.T @ ds, "b2": ds.sum(axis=0)}


def reference_loss(x, y, p):
    """Independent formula for the scalar loss, with no derivative code."""
    _, scores = forward(x, p)
    log_normalizer = np.logaddexp(scores[:, 0], scores[:, 1])
    return np.mean(log_normalizer - scores[np.arange(len(y)), y])


def check_gradients(x, y, p, eps=1e-5):
    """Perturb every scalar parameter on a small batch in float64."""
    h, scores = forward(x, p)
    loss, ds = cross_entropy(scores, y)
    np.testing.assert_allclose(loss, reference_loss(x, y, p), atol=1e-12)
    analytic = backward(x, h, ds, p)
    for name, values in p.items():
        numeric = np.empty_like(values)
        for index in np.ndindex(values.shape):
            saved = values[index]
            try:
                values[index] = saved + eps
                plus = reference_loss(x, y, p)
                values[index] = saved - eps
                minus = reference_loss(x, y, p)
            finally:
                values[index] = saved
            numeric[index] = (plus - minus) / (2.0 * eps)
        error = np.max(np.abs(analytic[name] - numeric))
        print(f"{name}  max absolute derivative error = {error:.3e}")
        np.testing.assert_allclose(analytic[name], numeric, atol=1e-7, rtol=1e-5, equal_nan=False)


def metrics(split, p):
    x, y = split
    _, scores = forward(x, p)
    loss, _ = cross_entropy(scores, y)
    return loss, np.mean(scores.argmax(axis=1) == y)


def fit(splits, p, args):
    train, valid, test = splits
    x, y = train
    for step in range(args.steps + 1):
        if step in {0, 1, args.steps} or step % 50 == 0:
            loss, acc = metrics(train, p)
            val_loss, val_acc = metrics(valid, p)
            print(f"step {step:4d}   train {loss:.5f} / {acc:.1%}   "
                  f"validation {val_loss:.5f} / {val_acc:.1%}")
        if step == args.steps:
            break
        h, scores = forward(x, p)
        _, ds = cross_entropy(scores, y)
        gradients = backward(x, h, ds, p)
        for name in p:
            p[name] -= args.lr * gradients[name]
    if args.test:
        loss, acc = metrics(test, p)
        print(f"Test loss = {loss:.5f}   accuracy = {acc:.1%}")


def options(description, *, torch_mode=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--hidden", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.3)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--smoke", action="store_true", help="Default to 4 updates")
    parser.add_argument("--test", action="store_true", help="Score the frozen model on test data")
    if torch_mode:
        parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if args.steps is None:
        args.steps = 4 if args.smoke else 300
    if args.seed < 0 or args.hidden < 1 or args.steps < 0:
        parser.error("Use seed >= 0, hidden >= 1 and steps >= 0")
    if not np.isfinite(args.lr) or args.lr < 0:
        parser.error("Use a finite nonnegative learning rate")
    return args


if __name__ == "__main__":
    args = options(__doc__)
    splits, p = setup(args.seed, args.hidden)
    extreme_loss, _ = cross_entropy(np.array([[1000., -1000.]]), np.array([1]))
    np.testing.assert_allclose(extreme_loss, 2000.)
    x, y = splits[0]
    check_gradients(x[:12], y[:12], p)
    print(f"NumPy {np.__version__}   {vars(args)}")
    fit(splits, p, args)
