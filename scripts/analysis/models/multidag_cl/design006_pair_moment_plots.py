"""Redraw the six PM trajectory figures from an unpacked analysis bundle."""

import argparse
import csv
from pathlib import Path


FIGURES = {**dict.fromkeys(("accuracy", "weighted_f1", "macro_f1", "uar", "loss"), "trajectory"),
           "objective": "training_objective"}


def render(directory, *, destination=None):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    output = destination or directory / "figures"
    output.mkdir(parents=True, exist_ok=True)
    for metric, table in FIGURES.items():
        with (directory / "tables" / f"{table}.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for pop in ("Fit", "Dev") if table == "trajectory" else ("Update",):
            subset = [r for r in rows if r.get("population", "Update") == pop]
            ax.plot([int(r["epoch"]) for r in subset], [float(r[metric]) for r in subset],
                    marker=".", label=pop)
        ax.set(xlabel="Epoch", ylabel=metric.replace("_", " "))
        ax.legend()
        fig.tight_layout()
        for suffix in ("png", "svg"):
            fig.savefig(output / f"{metric}.{suffix}", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle_dir", type=Path)
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args()
    render(args.bundle_dir, destination=args.destination)
