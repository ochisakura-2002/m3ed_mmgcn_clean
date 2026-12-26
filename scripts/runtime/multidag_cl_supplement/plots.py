"""Paired P1 summaries and dependency-free SVGs. Input rates are fractions."""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from .probes import CHANNELS, DATASETS, LEVELS, MODES, REPEATS
from scripts.runtime.multidag_cl_seed_study.spec import SEEDS

LABELS = ("SPAR-ERC", "TrackCore", "MultiDAG", "DialogueGCN", "Uni-GRU", "Utterance MLP")
COLORS = ("#124899", "#be4812", "#007566", "#8f479b", "#915e09", "#526275")
CORPORA = ("IEMOCAP", "MELD")
METRICS = ("weighted_f1", "accuracy", "macro_f1", "uar")
RATES = (0, *LEVELS, 100)


def _csv(path, rows, headers):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(row[k], separators=(",", ":"))
                             if isinstance(row[k], (dict, list)) else row[k] for k in headers})


def _conditions():
    yield "full", "", 0, (0,)
    for policy in ("off", "zero"):
        for channel in CHANNELS:
            yield policy, channel, 100, (0,)
    for channel in "AVT":
        for pct in LEVELS:
            yield "off", channel, pct, REPEATS


def aggregate(rows):
    """Paired drop before rounding. Do not treat repeated masks as seeds."""
    grouped, masks, originals = defaultdict(dict), {}, {}
    expected = {(policy, c, p, i) for policy, c, p, repeats in _conditions() for i in repeats}
    for r in rows:
        ds, mode, seed = r["dataset"], r["mode"], r["seed"]
        cond = (r["policy"], r["channels"], r["pct"], r["repeat"])
        group = grouped[ds, mode, seed]
        if (r["split"] != "dev" or ds not in DATASETS or mode not in MODES or seed not in SEEDS
                or cond not in expected or cond in group):
            raise ValueError("unknown or duplicate Dev probe")
        if any(not 0 <= r[k] <= 1 for k in METRICS):
            raise ValueError("probe rates must be finite fractions")
        if (originals.setdefault(ds, r["native"]) != r["native"]
                or masks.setdefault((ds, cond), r["mask"]) != r["mask"]):
            raise ValueError("unpaired native visibility or intervention")
        group[cond] = r

    seed_means, summaries, missing = [], [], []
    for ds in DATASETS:
        for mode in MODES:
            block = {s: grouped[ds, mode, s] for s in SEEDS}
            absent = {s: len(expected - set(cases)) for s, cases in block.items() if set(cases) != expected}
            if absent:
                missing.append(dict(dataset=ds, mode=mode, reason="missing Dev probes by seed", counts=absent))
                continue
            for policy, channel, pct, repeats in _conditions():
                common = dict(dataset=ds, split="dev", mode=mode,
                              policy=policy, channels=channel, pct=pct)
                values = []
                for seed, cases in block.items():
                    full = cases["full", "", 0, 0]
                    cells = [cases[policy, channel, pct, rep] for rep in repeats]
                    if any(any(r[k] != full[k] for k in ("version", "epoch", "weight_sha256")) for r in cells):
                        raise ValueError("checkpoint changed under intervention")
                    means = {k: mean(r[k] for r in cells) for k in (*METRICS, "effective_fraction", "all_missing")}
                    drop = mean(100 * (full["weighted_f1"] - r["weighted_f1"]) for r in cells)
                    values.append(dict(**common, seed=seed, version=full["version"], epoch=full["epoch"],
                                       weight_sha256=full["weight_sha256"], masks=len(cells),
                                       **means, drop_pp=drop))
                seed_means.extend(values)
                out = dict(**common, seeds=len(values), masks_per_seed=len(repeats))
                for key in (*METRICS, "effective_fraction", "all_missing", "drop_pp"):
                    v = [r[key] for r in values]
                    out[key + "_mean"], out[key + "_sd"] = mean(v), stdev(v)
                summaries.append(out)
    return seed_means, summaries, missing


def _label(x, y, msg, size=14, anchor="middle", weight=400, color="#1d3140"):
    return (f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" font-size="{size}" '
            f'font-weight="{weight}" fill="{color}">{msg}</text>')


def _line(x1, y1, x2, y2, color, width=1):
    return (f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="{color}" stroke-width="{width}"/>')


def _svg(path, height, title, items):
    content = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1320" height="{height}" viewBox="0 0 1320 {height}">',
        f'<title>{title}</title>', '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="DejaVu Sans, sans-serif">',
        _label(40, 40, title, 24, "start", 700),
        *items, "</g></svg>",
    ]
    path.write_text("\n".join(content) + "\n", encoding="utf-8")


def _curves(path, lookup):
    items = [_label(40, 70, "Dev   /   Full minus masked W-F1 (percentage points)   /   "
                    "Mean ± sample SD across five training seeds", 16, "start")]
    for i, (name, color) in enumerate(zip(LABELS, COLORS)):
        x = 42 + 209 * i
        items.extend((_line(x, 102, x + 26, 102, color, 3), _label(x + 34, 107, name, 15, "start")))
    for r, ds in enumerate(DATASETS):
        top = 190 + r * 325
        # One scale per corpus, including negative drops and both ends of each error bar.
        extent = [0.]
        for (dataset, _, c, _), (mu, sd) in lookup.items():
            if ds == dataset and len(c) == 1:
                extent.extend((mu - sd, mu + sd))
        step = max(1, math.ceil((max(extent) - min(extent)) / 5))
        lo = min(0, math.floor(min(extent) / step) * step)
        hi = max(step, math.ceil(max(extent) / step) * step)
        for col, (c, title) in enumerate(zip("AVT", ("Audio", "Visual", "Text"))):
            left = 80 + 422 * col
            items.append(_label(left, top - 26, f"{CORPORA[r]}   /   {title}", 18, "start", 700))

            def y(value):
                return top + 218 * (hi - value) / (hi - lo)

            for tick in range(lo, hi + 1, step):
                items.append(_line(left, y(tick), left + 354, y(tick), "#72879b" if tick == 0 else "#e2e8ed"))
                items.append(_label(left - 11, y(tick) + 4, tick, 12, "end"))
            for pct in RATES:
                items.append(_label(left + pct * 3.54, top + 242, f"{pct}%", 12))
            if not any((ds, mode, c, 100) in lookup for mode in MODES):
                items.append(_label(left + 177, top + 104, "No complete seed set", 16))
            for i in reversed(range(len(MODES))):
                mode, color = MODES[i], COLORS[i]
                if (ds, mode, c, 100) not in lookup:
                    continue
                points = []
                for pct in RATES:
                    x = left + pct * 3.54
                    mu, sd = lookup[ds, mode, c, pct] if pct else (0., 0.)
                    points.append(f"{x:.2f},{y(mu):.2f}")
                    items.extend((_line(x, y(mu - sd), x, y(mu + sd), color, 1.3),
                                  _line(x - 3, y(mu - sd), x + 3, y(mu - sd), color),
                                  _line(x - 3, y(mu + sd), x + 3, y(mu + sd), color),
                                  f'<circle cx="{x:.2f}" cy="{y(mu):.2f}" r="2.9" fill="{color}"/>'))
                items.append(f'<polyline points="{" ".join(points)}" fill="none" '
                             f'stroke="{color}" stroke-width="{2.8 if i == 0 else 1.6}"/>')
    items.append(_label(660, 813, "Added missing rate among originally visible turns", 16, weight=600))
    items.append(_label(660, 844, "Five mask orders averaged within seed at intermediate rates. "
                        "Zero and 100% reuse full and whole-channel replay. Incomplete methods omitted."))
    _svg(path, 870, "Missing one modality at inference", items)


def _heatmap(path, lookup):
    items = [_label(40, 70, "Dev   /   Full minus masked W-F1 (percentage points)   /   Mean ± sample SD "
                    "across five training seeds", 16, "start")]
    bound = max([1.] + [abs(mu) for (*_, pct), (mu, _) in lookup.items() if pct == 100])
    for i, ds in enumerate(DATASETS):
        top = 160 + i * 358
        items.append(_label(40, top - 20, CORPORA[i], 19, "start", 700))
        for j, c in enumerate(CHANNELS):
            items.append(_label(322 + j * 174, top - 20, c, 17, weight=600))
        for j, mode in enumerate(MODES):
            y = top + 46 * j
            items.append(_label(40, y + 28, LABELS[j], 16, "start", 600))
            for k, c in enumerate(CHANNELS):
                x = 237 + k * 174
                value = lookup.get((ds, mode, c, 100))
                if value is None:
                    items.append(_label(x + 85, y + 27, "unavailable"))
                    continue
                mu, sd = value
                hue = "#ca4d15" if mu >= 0 else "#1d72bb"
                alpha = .06 + .48 * abs(mu) / bound
                items.append(f'<rect x="{x}" y="{y}" width="170" height="43" '
                             f'fill="{hue}" fill-opacity="{alpha:.4f}"/>')
                items.append(_label(x + 85, y + 27, f"{mu:+.2f} ± {sd:.2f}", 15, weight=600))
    items.append(_label(40, 839, "Orange indicates a drop and blue a gain. Color intensity scales with "
                        f"absolute mean change up to {bound:.2f} pp.", 15, "start"))
    items.append(_label(40, 866, "A = audio     V = visual     T = text     Visibility disabled at inference"
                        "     No checkpoint reselection", 15, "start"))
    _svg(path, 895, "Whole-channel masking at inference", items)


def redraw(summaries, directory):
    lookup = {(r["dataset"], r["mode"], r["channels"], int(r["pct"])):
              (float(r["drop_pp_mean"]), float(r["drop_pp_sd"])) for r in summaries if r["policy"] == "off"}
    _curves(directory / "p1_curves.svg", lookup)
    _heatmap(directory / "p1_heatmap.svg", lookup)


def write_reports(rows, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    seeds, summaries, missing = aggregate(rows)
    raw_fields = [k for k in rows[0] if k != "pred"] if rows else ["dataset", "split", "mode", "seed"]
    _csv(directory / "p1_runs.csv", rows, raw_fields)
    _csv(directory / "p1_seed_means.csv", seeds, list(seeds[0]) if seeds else ["dataset", "mode", "seed"])
    _csv(directory / "p1_summary.csv", summaries, list(summaries[0]) if summaries else ["dataset", "mode"])
    _csv(directory / "p1_missing.csv", missing, ["dataset", "mode", "reason", "counts"])
    redraw(summaries, directory)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Redraw P1 SVGs in the folder containing p1_summary.csv")
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    with (folder / "p1_summary.csv").open(encoding="utf-8", newline="") as source:
        redraw(csv.DictReader(source), folder)
