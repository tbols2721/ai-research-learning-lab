"""Fit and independently check a straight line. Read guides/regression.md first."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Write the figure without a desktop or notebook.
import matplotlib.pyplot as plt
import numpy as np


def mse(pred, y):
    if pred.shape != y.shape or y.ndim != 1 or y.size == 0:
        raise ValueError("Expected two equally sized nonempty vectors")
    return np.mean((pred - y) ** 2)


def gradient(X, y, theta):
    # X has one row per example. The final column holds ones for the intercept.
    residual = X @ theta - y
    return 2 * X.T @ residual / len(y)


def check(X, y):
    """Change one parameter at a time, away from the minimum."""
    theta = np.array([0.4, -0.3])
    h = 1e-5
    numeric = []
    for direction in np.eye(2):
        plus = mse(X @ (theta + h * direction), y)
        minus = mse(X @ (theta - h * direction), y)
        numeric.append((plus - minus) / (2 * h))
    exact = gradient(X, y, theta)
    np.testing.assert_allclose(numeric, exact, atol=1e-7, rtol=0)
    return float(np.max(np.abs(numeric - exact)))


def bootstrap(gaps, repeats):
    """Each gap compares the two models on the very same observation."""
    rng = np.random.default_rng(43)
    means = []
    for _ in range(repeats):
        draw = rng.choice(gaps, size=len(gaps), replace=True)
        means.append(draw.mean())
    return np.array(means)


def plot(path, history, pred, actual, draws, split):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    axes[0].plot(history, color="#125980", lw=2.4)
    axes[0].set(title="Training loss", xlabel="Updates", ylabel="Mean squared error")
    axes[1].scatter(pred, actual - pred, s=12, alpha=0.6, color="#125980")
    axes[1].axhline(0, color="#ae461b", lw=1.5)
    axes[1].set(title=f"{split.title()} residuals", xlabel="Prediction",
                ylabel="Target minus prediction")
    axes[2].hist(draws, bins=18, color="#125980", edgecolor="white")
    axes[2].set(title="Paired bootstrap", xlabel="Mean error reduction (squared units)",
                ylabel="Resamples")
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/regression"))
    parser.add_argument("--smoke", action="store_true", help="Short check with 100 resamples")
    parser.add_argument("--test", action="store_true", help="Use the final test split")
    args = parser.parse_args()
    if args.test and args.smoke:
        parser.error("Run a complete experiment for final evaluation")

    rng = np.random.default_rng(17)
    x = rng.uniform(-2, 2, 2000)
    y = 2 * x + 1 + rng.normal(0, 0.6, len(x))
    X = np.column_stack((x, np.ones_like(x)))
    ids = rng.permutation(len(x))
    train, valid, test = np.split(ids, [1400, 1700])
    assert len(np.unique(np.concatenate((train, valid, test)))) == len(x)
    Xtr, ytr = X[train], y[train]

    error = check(Xtr, ytr)
    theta = np.zeros(2)
    steps = 25 if args.smoke else 60
    history = [mse(Xtr @ theta, ytr)]
    for _ in range(steps):
        theta -= 0.3 * gradient(Xtr, ytr, theta)
        history.append(mse(Xtr @ theta, ytr))

    # Solve for the slope and intercept directly, using training rows only.
    centered = x[train] - x[train].mean()
    slope = centered @ (ytr - ytr.mean()) / (centered @ centered)
    closed = np.array([slope, ytr.mean() - slope * x[train].mean()])
    np.testing.assert_allclose(theta, closed, atol=1e-7, rtol=0)
    np.testing.assert_allclose(theta, np.linalg.lstsq(Xtr, ytr, rcond=None)[0],
                               atol=1e-7, rtol=0)

    split, selected = ("test", test) if args.test else ("validation", valid)
    pred, actual = X[selected] @ theta, y[selected]
    constant = np.full_like(actual, ytr.mean())
    gaps = (constant - actual) ** 2 - (pred - actual) ** 2
    draws = bootstrap(gaps, 100 if args.smoke else 2000)
    summary = {
        "data_seed": 17, "split": split, "examples": len(actual),
        "max_gradient_error": error, "updates": steps, "learning_rate": 0.3,
        "slope_and_intercept": theta.tolist(), "closed_form": closed.tolist(),
        "constant_mse": float(mse(constant, actual)), "line_mse": float(mse(pred, actual)),
        "mean_mse_reduction": float(gaps.mean()), "resamples": len(draws),
        "bootstrap_seed": 43, "percentile_95": np.percentile(draws, [2.5, 97.5]).tolist(),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    report = json.dumps(summary, indent=2, allow_nan=False)
    (args.out / "summary.json").write_text(report + "\n", encoding="utf-8")
    rows = np.column_stack((selected, x[selected], actual, constant, pred, gaps))
    np.savetxt(args.out / "examples.csv", rows, delimiter=",", comments="",
               header="id,x,target,constant,line,squared_error_reduction",
               fmt=["%d"] + ["%.17g"] * 5)
    plot(args.out / "regression.png", history, pred, actual, draws, split)
    print(report)


if __name__ == "__main__":
    main()
