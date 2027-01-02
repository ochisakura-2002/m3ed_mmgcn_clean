"""Recompute R49 Dev statistics from anonymous per-dialogue counts only.

CLI: python reproduce.py PATH_TO_COUNTS_DIRECTORY [--out NEW_DIRECTORY]
Requires Python 3.9+ and NumPy. Never loads checkpoints or original data.
"""
import argparse
import csv
import io
import json
import re
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import mean, stdev

import numpy as np

LABELS = {"IEMOCAP": ("hap", "sad", "neu", "ang", "exc", "fru"),
          "MELD": ("neutral", "surprise", "fear", "sadness", "joy", "disgust", "anger")}
DEV = {"IEMOCAP": (20, 980), "MELD": (114, 1109)}
SEEDS = (42, 100, 2024, 2026, 3407)
BOOT_SEED, REPS = 37001, 20000
INPUT = "dataset dialogue seed train_rule infer_rule experiment true_class pred_class count".split()
# Each two-letter endpoint gives the training rule followed by the inference rule.
PAIRS = {"historical": (("native", "SS", "MM"),),
         "global": (("D_S", "SS", "SM"), ("D_M", "MS", "MM"), ("native", "SS", "MM")),
         "local": (("D_S", "SS", "SM"), ("D_M", "MS", "MM"))}
METRICS = ["weighted_f1", "accuracy", "macro_f1", "uar"]


def load_counts(path):
    """Index counts by (dataset, experiment, endpoint, seed), in shared dialogue order."""
    rows = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        source = csv.DictReader(stream)
        if source.fieldnames is None or sorted(source.fieldnames) != sorted(INPUT):
            raise ValueError("Unexpected dialogue_counts.csv schema")
        for number, row in enumerate(source, 2):
            ds, exp, key = row["dataset"], row["experiment"], row["dialogue"]
            tr, inf = row["train_rule"], row["infer_rule"]
            seed, true, pred, count = (int(row[c]) for c in ("seed", "true_class", "pred_class", "count"))
            if (None in row or ds not in LABELS or exp not in PAIRS or seed not in SEEDS
                    or tr not in ("S", "M") or inf not in ("S", "M")
                    or (exp == "historical" and tr != inf) or not re.fullmatch(r"d[0-9]+", key)):
                raise ValueError(f"Invalid endpoint or anonymous dialogue at line {number}")
            k = len(LABELS[ds])
            if not (0 <= true < k and 0 <= pred < k and 1 <= count <= DEV[ds][1]):
                raise ValueError(f"Invalid class or count at line {number}")
            dialogs = rows[ds, exp, tr + inf, seed]
            if key not in dialogs:
                dialogs[key] = np.zeros((k, k), dtype=np.int64)
            if dialogs[key][true, pred]:
                raise ValueError(f"Duplicate cell at line {number}")
            dialogs[key][true, pred] = count

    runs, order, support = {}, {}, {}
    for run, dialogs in rows.items():
        ds = run[0]
        keys = sorted(dialogs, key=lambda key: int(key[1:]))
        matrix = np.stack([dialogs[d] for d in keys])
        if (len(keys), int(matrix.sum())) != DEV[ds] or len({int(d[1:]) for d in keys}) != len(keys):
            raise ValueError(f"Incomplete or ambiguous Dev population for {run}")
        truth = matrix.sum(axis=2)
        if order.setdefault(ds, keys) != keys or not np.array_equal(support.setdefault(ds, truth), truth):
            raise ValueError(f"Different dialogue keys or truth counts for {run}")
        runs[run] = matrix
    return runs


def scores(matrix):
    """Pool all turns, preserve exact fractions through paired subtraction."""
    true = matrix.sum(1).tolist()
    pred = matrix.sum(0).tolist()
    hit = matrix.diagonal().tolist()
    n = sum(true)
    f1 = [Fraction(200 * h, max(1, t + p)) for h, t, p in zip(hit, true, pred)]
    recall = [Fraction(100 * h, max(1, t)) for h, t in zip(hit, true)]
    metrics = (sum(f * t for f, t in zip(f1, true)) / n, Fraction(100 * sum(hit), n),
               mean(f1), mean(recall))
    return metrics, list(zip(true, pred, hit, recall, f1))


def bootstrap(left, right):
    """Use identical dialogue and seed draws on both sides, aligned by seed index.

    Each input has axes seed, dialogue, true class, predicted class. Class
    supports, predicted counts and true positives suffice for exact pooling.
    """
    ns, nd, k, _ = left.shape
    counts = [left[0].sum(axis=2)]
    for arm in (left, right):
        for run in arm:
            counts.extend([run.sum(axis=1), run.diagonal(axis1=1, axis2=2)])
    table = np.concatenate(counts, axis=1).astype(float)
    rng = np.random.default_rng(BOOT_SEED)
    dialogs = rng.integers(nd, size=(REPS, nd))
    seeds = rng.integers(ns, size=(REPS, ns))
    means = np.empty(REPS)
    for start in range(0, REPS, 512):
        block = slice(start, start + 512)
        n = len(dialogs[block])
        ids = dialogs[block] + nd * np.arange(n)[:, None]
        multiplicity = np.bincount(ids.ravel(), minlength=n * nd).reshape(n, nd)
        pooled = np.einsum("bd,dk->bk", multiplicity.astype(float), table)
        support = pooled[:, None, None, :k]
        values = pooled[:, k:].reshape(n, 2, ns, 2, k)
        f1 = 2 * values[..., 1, :] / np.maximum(1, support + values[..., 0, :])
        wf1 = 100 * (f1 * support).sum(axis=-1) / support.sum(axis=-1)
        delta = wf1[:, 0] - wf1[:, 1]
        means[block] = np.take_along_axis(delta, seeds[block], axis=1).mean(axis=1)
    return np.percentile(means, [2.5, 97.5]).tolist()  # linear default


def endpoint_tables(ds, exp, runs, tables):
    metrics = {}
    for endpoint in ("SS", "SM", "MS", "MM"):
        if exp == "historical" and endpoint[0] != endpoint[1]:
            continue
        base = [ds, exp, *endpoint]
        done = []
        for seed in SEEDS:
            key = ds, exp, endpoint, seed
            if key not in runs:
                continue
            matrix = runs[key].sum(axis=0)
            result, classes = scores(matrix)
            metrics[endpoint, seed] = result
            done.append(seed)
            tables["scores"].append(base + [seed, int(matrix.sum()), int(matrix.trace()), *map(float, result)])
            for index, (support, pred, hits, recall, f1) in enumerate(classes):
                tables["classes"].append(base + [seed, index, LABELS[ds][index], support, pred, hits,
                                                 float(recall), float(f1)])
        missing = [s for s in SEEDS if s not in done]
        stats = []
        for i in range(len(METRICS)):
            values = [metrics[endpoint, s][i] for s in done]
            stats.extend(["", ""] if missing else [float(mean(values)), stdev(values)])
        tables["score_summary"].append(base + [len(done), "|".join(map(str, missing)), *stats])
    return metrics


def compare(ds, exp, contrast, left, right, runs, metrics, tables):
    base = [ds, exp, contrast, left, right]
    differences, missing = [], []
    for seed in SEEDS:
        absent = [arm for arm in (left, right) if (arm, seed) not in metrics]
        if absent:
            missing.extend(f"{arm}/{seed}" for arm in absent)
            continue
        l, r = metrics[left, seed], metrics[right, seed]
        diff = [a - b for a, b in zip(l, r)]
        differences.append(diff[0])
        tables["paired"].append(base + [seed, float(l[0]), float(r[0]), *map(float, diff)])
    line = base + [len(differences), "|".join(missing)]
    if missing:
        tables["intervals"].append(line + [""] * 7)
        return {"n": len(differences), "missing": missing, "status": "缺完整配对，不汇总，不计算区间"}
    arms = [np.stack([runs[ds, exp, arm, seed] for seed in SEEDS]) for arm in (left, right)]
    lo, hi = bootstrap(*arms)
    avg, sd = float(mean(differences)), stdev(differences)
    positive = sum(d > 0 for d in differences)
    tables["intervals"].append(line + [avg, sd, positive, lo, hi, BOOT_SEED, REPS])
    return {"n": len(SEEDS), "mean_pp": avg, "sd_pp": sd, "positive": positive, "ci95_pp": [lo, hi]}


def interpretation(result):
    text = []
    for exp, label in (("global", "全局切换"), ("local", "单话轮独立替换后拼接")):
        directions = [result[exp][name] for name in ("D_S", "D_M")]
        if any("missing" in d for d in directions):
            text.append(label + "缺少完整双向配对，无法判断两种权重是否都偏好 S。")
            continue
        a, b = (d["mean_pp"] for d in directions)
        phrase = "两种权重的五种子均值都偏好 S" if min(a, b) > 0 else "未观察到两种权重的五种子均值都偏好 S"
        text.append(f"{label}下，{phrase}（D_S {a:+.6f}，D_M {b:+.6f} 个百分点）。")
        uncertain = [name for name, d in zip(("D_S", "D_M"), directions)
                     if d["ci95_pp"][0] <= 0 <= d["ci95_pp"][1]]
        if uncertain:
            text.append("、".join(uncertain) + " 的条件区间包含零。")
    for name in ("D_S", "D_M"):
        a, b = [result[e][name].get("mean_pp") for e in ("global", "local")]
        if a is None or b is None:
            text.append(name + " 缺少全局或局部完整结果，无法核对方向。")
        else:
            status = "均为零" if a == b == 0 else ("同向" if a * b > 0 else ("反向" if a * b < 0 else "有一项为零"))
            text.append(name + " 的全局和局部均值" + status + "。")
    return "".join(text)


def run(folder, destination=None):
    """Read dialogue_counts.csv and write only new or byte-identical reports."""
    folder = Path(folder)
    output = folder if destination is None else Path(destination)
    runs = load_counts(folder / "dialogue_counts.csv")
    endpoint = ["dataset", "experiment", "train_rule", "infer_rule"]
    pair = ["dataset", "experiment", "contrast", "left", "right"]
    tables = {
        "scores": [endpoint + ["seed", "support", "correct", *METRICS]],
        "classes": [endpoint + ["seed", "class_id", "label", "support", "predicted", "correct", "recall", "f1"]],
        "score_summary": [endpoint + ["n", "missing_seeds"] + [m + s for m in METRICS for s in ("_mean", "_sd")]],
        "paired": [pair + ["seed", "left_wf1", "right_wf1"] + ["delta_" + m + "_pp" for m in METRICS]],
        "intervals": [pair + ["n", "missing_endpoints", "mean_pp", "sd_pp", "positive", "ci_low_pp", "ci_high_pp",
                              "rng_seed", "replicates"]],
    }
    report = {
        "split": "Dev", "test_policy": "HOLD", "seeds": SEEDS, "labels": LABELS,
        "notes": [
            "以完整开发集混淆计数复算，各指标为百分数，差值为百分点，类别分母为零时记零。",
            "端点首字母为训练规则，次字母为推理规则。D_S = SS − SM，D_M = MS − MM。",
            "native = SS − MM，比较各自训练和选轮的模型。historical 来自历史预测，global 来自本次推理。",
            "local 是独立替换目标话轮后与原预测拼接的整库诊断，不能作为单次推理性能。",
            "缺项标识为端点和种子。缺配对时仅报告可用种子，不以历史结果填补。",
            "均值和样本标准差限完整五种子。正差数和条件区间针对整库 W-F1 差。",
            "NumPy default_rng(37001) 先有放回抽完整对话，再有放回抽种子对。双方共用抽样，"
            "每个种子重算整库分数后作差，再跨种子平均。20000 次抽样取 2.5% 和 97.5% 线性分位数。",
            "区间以现有权重和开发集为条件，不支持独立泛化结论。"
        ],
        "datasets": {},
    }
    for ds in LABELS:
        result = report["datasets"][ds] = {}
        for exp, pairs in PAIRS.items():
            metrics = endpoint_tables(ds, exp, runs, tables)
            result[exp] = {key: compare(ds, exp, key, a, b, runs, metrics, tables) for key, a, b in pairs}
        result["conclusion"] = interpretation(result)
    payload = {"conclusions.json": (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf-8")}
    for name, table in tables.items():
        buf = io.StringIO(newline="")
        csv.writer(buf, lineterminator="\n").writerows(table)
        payload[name + ".csv"] = buf.getvalue().encode("utf-8-sig")
    output.mkdir(exist_ok=True, parents=True)
    for name, content in payload.items():
        fp = output / name
        if fp.is_symlink() or (fp.exists() and fp.read_bytes() != content):
            raise FileExistsError(f"Use a new output directory. Existing report differs: {fp}")
    for name, content in payload.items():
        fp = output / name
        if not fp.exists():
            with fp.open("xb") as stream:
                stream.write(content)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    summary = run(args.folder, args.out or args.folder / "recomputed")
    for name, data in summary["datasets"].items():
        print(name, data["conclusion"])
