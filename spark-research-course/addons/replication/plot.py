"""Plot recorded seed summaries. This script never samples new inputs."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("records", type=Path)
    p.add_argument("--out", type=Path, help="Default is scaling.png next to the CSV")
    args = p.parse_args()
    with args.records.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    widths = [8, 32, 128, 512]
    seeds = [11, 23, 37, 53, 71]
    groups = [(w, s, kind, t) for w in widths for s in seeds
              for kind in ("independent", "repeated") for t in ("raw", "scaled")]
    cells = {(int(r["width"]), int(r["seed"]), r["features"], r["transform"]): r
             for r in rows}
    if set(cells) != set(groups) or len(rows) != len(groups):
        p.error("Expected one result per width, seed, feature condition and scaling method.")
    if any((int(r["queries"]), int(r["keys"])) != (256, 64) for r in rows):
        p.error("The study expects 256 queries and 64 keys per seed.")
    x = np.arange(len(widths))
    raw, scaled, repeated, ink = "#175996", "#007967", "#B94816", "#152437"
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.6))
    fig.subplots_adjust(left=.08, right=.968, bottom=.115, top=.78, hspace=.68, wspace=.2)
    fig.text(.058, .93, "How width changes attention scores", color=ink,
             fontsize=20, weight="bold")
    fig.text(.06, .884, "Each dot is one seed. Solid lines connect five-seed means. "
             "Each seed uses 256 queries and 64 keys per query.", color=ink, fontsize=10)
    legend = [Line2D([], [], color=color, lw=2.5, label=label)
              for color, label in ((raw, "Unscaled"), (scaled, "Scaled"),
                                   (repeated, "Scaled with repeated features"))]
    legend.append(Line2D([], [], color=ink, ls="--", lw=1.3, label="Theory"))
    fig.legend(handles=legend, loc="center left", bbox_to_anchor=(.05, .837),
               frameon=False, ncol=4, fontsize=10, labelcolor=ink)
    for ax, title, ylim in zip(axes.flat, ["Unscaled score SD", "Scaled score SD",
                                          "Mean entropy (nats)", "Mean peak probability"],
                               [(0, 25), (0, 9), (0, 4.3), (0, 1)]):
        ax.set_title(title, loc="left", fontweight="bold", color=ink, fontsize=12, pad=9)
        ax.set_xticks(x, widths)
        ax.set_xlabel("Head width (features)", fontsize=9, color=ink)
        ax.set_xlim(-.22, 3.22)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", color="#DBE2E8", linewidth=.7)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=ink, length=0, labelsize=9, pad=5)

    def series(ax, metric, transform, color, features="independent"):
        values = np.array([[float(cells[w, s, features, transform][metric])
                            for s in seeds] for w in widths])
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite result. Investigate the raw records.")
        ax.plot(x, values.mean(axis=1), color=color, lw=2.4)
        jitter = np.linspace(-.08, .08, len(seeds))
        if features == "repeated":
            jitter += .032
        ax.scatter((x[:, None] + jitter).ravel(), values.ravel(), color=color, s=17,
                   linewidths=.4, edgecolors="white", zorder=4)

    a, b, c, d = axes.flat
    series(a, "score_sd", "raw", raw)
    series(b, "score_sd", "scaled", scaled)
    series(b, "score_sd", "scaled", repeated, "repeated")
    for ax, target in ((a, np.sqrt(widths)), (b, np.ones(4)),
                       (b, np.sqrt(np.array(widths) / 8))):
        ax.plot(x, target, ls="--", lw=1.0, color=ink, zorder=3)
    for ax, metric in ((c, "entropy_nats"), (d, "mean_peak_probability")):
        series(ax, metric, "raw", raw)
        series(ax, metric, "scaled", scaled)
    fig.text(.063, .024, "The control copies eight features across the full width. "
             "The lower panels use only independent features.", fontsize=9, color=ink)
    out = args.out or args.records.with_name("scaling.png")
    out.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(out, dpi=145)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
