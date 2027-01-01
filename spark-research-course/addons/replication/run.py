"""Weeks 65–68. Test attention scaling on a CPU. Each CSV row is a seed summary."""
import argparse
import csv
import json
import math
import platform
from pathlib import Path

import numpy as np

WIDTHS = (8, 32, 128, 512)
SEEDS = (11, 23, 37, 53, 71)
QUERIES, KEYS, CHUNK = 256, 64, 16


def collect_dots(seed, width):
    """Each row gets its own query and its own set of 64 keys."""
    rng = np.random.default_rng([seed, width])
    rows = {"independent": [], "repeated": []}
    errors = {}
    for start in range(0, QUERIES, CHUNK):
        count = min(CHUNK, QUERIES - start)
        q = rng.standard_normal((count, width))
        k = rng.standard_normal((count, KEYS, width))
        for condition in rows:
            if condition == "independent":
                x, y = q, k
            else:
                # Keep marginal variances at 1. Break independence across features.
                x = np.tile(q[:, :8], (1, width // 8))
                y = np.tile(k[:, :, :8], (1, 1, width // 8))
            dots = np.einsum("bd,bkd->bk", x, y)
            if start == 0:
                # A scalar float64 reference uses a different summation algorithm.
                check = [math.fsum(a * b for a, b in zip(x[0], key)) for key in y[0]]
                errors[condition] = float(np.max(np.abs(dots[0] - check)))
                np.testing.assert_allclose(dots[0], check, rtol=1e-12, atol=1e-11)
            rows[condition].append(dots)
    return {key: np.concatenate(parts) for key, parts in rows.items()}, errors


def measure(scores):
    """Population SD of flattened scores and two means over query rows."""
    shifted = scores - scores.max(axis=1, keepdims=True)
    log_p = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    p = np.exp(log_p)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, rtol=0, atol=1e-12)
    entropy = -(p * log_p).sum(axis=1)
    if not (np.isfinite(entropy).all() and entropy.min() >= -1e-12
            and entropy.max() <= math.log(KEYS) + 1e-12):
        raise ValueError("Invalid entropy. Check the softmax axis and normalization.")
    return dict(score_sd=float(scores.std(ddof=0)), entropy_nats=float(entropy.mean()),
                mean_peak_probability=float(p.max(axis=1).mean()))


def run():
    rows = []
    for width in WIDTHS:
        for seed in SEEDS:
            draws, errors = collect_dots(seed, width)
            for condition, raw in draws.items():
                scaled = raw / math.sqrt(width)
                np.testing.assert_allclose(scaled * math.sqrt(width), raw,
                                           rtol=1e-14, atol=1e-14)
                for transform, scores in (("raw", raw), ("scaled", scaled)):
                    rows.append(dict(width=width, seed=seed, features=condition,
                                     transform=transform, queries=QUERIES, keys=KEYS,
                                     **measure(scores), raw_dot_max_abs_error=errors[condition]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/scaling"),
                        help="New output directory. Existing files are preserved.")
    out = parser.parse_args().out
    if out.exists():
        parser.error(f"{out} already exists. Choose a new --out directory.")
    rows = run()
    metadata = dict(python=platform.python_version(), numpy=np.__version__,
                    system=platform.system(), machine=platform.machine(), device="cpu",
                    dtype="float64", rng="np.random.default_rng([seed, width])",
                    widths=WIDTHS, seeds=SEEDS, queries=QUERIES, keys=KEYS, chunk=CHUNK)
    out.mkdir(parents=True)
    with (out / "records.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n",
                                          encoding="utf-8")
    print(f"Saved {len(rows)} rows to {out}/records.csv")
    print("Means across five seeds. Entropy is in nats.")
    print("Width   SD raw   SD scaled   H raw   H scaled   Peak raw   Peak scaled   SD scaled repeat")
    for width in WIDTHS:
        def mean(metric, transform, features="independent"):
            return np.mean([r[metric] for r in rows if r["width"] == width
                            and r["features"] == features and r["transform"] == transform])
        values = [mean(metric, transform)
                  for metric in ("score_sd", "entropy_nats", "mean_peak_probability")
                  for transform in ("raw", "scaled")]
        values.append(mean("score_sd", "scaled", "repeated"))
        print(f"{width:5d} " + " ".join(f"{v:8.4f}" for v in values))
    print("Largest absolute dot error on the first row of each draw:",
          f"{max(r['raw_dot_max_abs_error'] for r in rows):.3g}")


if __name__ == "__main__":
    main()
