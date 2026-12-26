"""R29 exploratory CSL/MS contrasts from the original paired R19 Dev archive.

S = shared, M = adjacent_matched, A = adjacent. The first utterance of a
speaker has no matched source under S or M. Do not count it as 'neither'.
Group rows are *counts*, not additive contributions to corpus weighted F1.
"""

import csv
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, stdev
from zipfile import ZipFile


ARCHIVE_SHA256 = "8e06564ec1f78734eec36d23507966c4b395e9a20af63bcde7ffc027836cbed0"
SEEDS = (42, 100, 2024, 2026, 3407)
PAIRS = (
    ("CSL_source", "shared", "adjacent_matched"),
    ("CSL_coverage", "adjacent_matched", "adjacent"),
    ("MS_merge_and_scale", "shared", "no_tracks"),
    ("MS_scaling", "shared", "no_balance"),
)
METRICS = ("weighted_f1", "macro_f1", "accuracy", "uar")
VISIBILITY = ("both", "S_only", "M_only", "neither")


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def classify(keys):
    """Derive speakers' latest reference indices independently of emotion shift."""
    seen, rows = set(), []
    last, previous, did = {}, None, None
    for dialogue, position, speaker, truth, transition, visual in keys:
        if dialogue != did:
            _check(dialogue not in seen and position == 0, "non-contiguous Dev dialogue")
            did = dialogue
            seen.add(did)
            previous, last = None, {}
        expected = 0 if previous is None else previous["turn"] + 1
        _check(position == expected and type(visual) is bool, "invalid position or visual mask")
        src = last.get(speaker)
        _check((src is None) == (transition == "first"), "inconsistent speaker history")
        if src is None:
            group, joint = "first", "ineligible"
        else:
            group = "consecutive" if src is previous else "return_after_switch"
            s_ok, m_ok = visual and src["visual"], visual and previous["visual"]
            joint = VISIBILITY[2 * int(not s_ok) + int(not m_ok)]
        row = dict(dialogue=f"d{len(seen):03d}", turn=position, truth=truth, visual=visual,
                   speaker_group=group, joint_visibility=joint,
                   S_reference=None if src is None else src["turn"],
                   M_reference=None if src is None else position - 1,
                   A_reference=None if position == 0 else position - 1)
        rows.append(row)
        previous = last[speaker] = row
    return rows


def _strata(rows):
    # Include structurally empty cells, so a zero count is distinct from missing evidence.
    groups = {("all", "all"): [], ("first", "ineligible"): [], ("eligible", "all"): []}
    for kind in ("eligible", "consecutive", "return_after_switch"):
        groups[kind, "all"] = []
        for joint in VISIBILITY:
            groups[kind, joint] = []
    for i, row in enumerate(rows):
        groups["all", "all"].append(i)
        group, joint = row["speaker_group"], row["joint_visibility"]
        groups[group, joint].append(i)
        if group != "first":
            groups[group, "all"].append(i)
            groups["eligible", joint].append(i)
            groups["eligible", "all"].append(i)
    return groups


def _selected(run, rows, ds, mode, seed):
    ident = run["identity"]
    _check((ident["dataset"], ident["mode"], ident["seed"]) == (ds, mode, seed), "run mismatch")
    epoch = run["selected"]
    record = run["history"][epoch - 1]
    pred, dev = record["predicted"], record["dev"]
    _check(record["epoch"] == epoch and len(rows) == len(pred) == dev["n"], "incomplete selected Dev")
    _check([s.index(max(s)) for s in run["best"]] == pred, "selected logits mismatch")
    correct = [r["truth"] == p for r, p in zip(rows, pred)]
    _check(sum(correct) == dev["correct"], "invalid Dev count")
    scores = {k: dev[k] for k in METRICS if k != "uar"}
    scores["uar"] = mean(dev["recall"])
    return dict(epoch=epoch, sha256=run["best_sha256"], pred=pred, hits=correct, scores=scores)


def _source_commit(receipt, seed, mode):
    reuse = receipt["plan"]["reuse"]
    if seed == reuse["seed"] and mode in reuse["modes"]:
        return reuse["commit"]
    return receipt["head"]


def _paired_counts(left, right, indices):
    wins = losses = both = 0
    for i in indices:
        a, b = left[i], right[i]
        wins += a and not b
        losses += b and not a
        both += a and b
    return dict(n=len(indices), left_correct=both + wins, right_correct=both + losses,
                left_only_correct=wins, right_only_correct=losses, both_correct=both,
                both_wrong=len(indices) - both - wins - losses, net_correct=wins - losses)


def _summary(per_seed):
    by_pair = defaultdict(list)
    for r in per_seed:
        by_pair[r["dataset"], r["contrast"]].append(r)
    for rows in by_pair.values():
        _check(tuple(r["seed"] for r in rows) == SEEDS, "incomplete paired seeds")
        summary = {k: rows[0][k] for k in ("dataset", "split", "contrast", "left", "right", "n")}
        summary.update(seeds=len(rows), aggregation="paired_seed_mean_sample_sd", inference="exploratory")
        for key in ["net_correct"] + ["delta_" + k + "_pp" for k in METRICS]:
            values = [r[key] for r in rows]
            summary[key + "_mean"] = mean(values)
            summary[key + "_sd"] = stdev(values)
        yield summary


def _save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


def _population(rec, ds):
    rows = classify(rec[ds]["dev_keys"])
    expected = (20, 980) if ds == "iemocap" else (114, 1109)
    _check((len({r["dialogue"] for r in rows}), len(rows)) == expected, "wrong Dev population")
    groups = _strata(rows)
    if ds == "meld":
        # Derive intersections from aligned Dev masks first. Margins only audit coverage.
        n = {k: len(v) for k, v in groups.items()}
        both = n["eligible", "both"]
        _check(n["eligible", "all"] == 766 and both + n["eligible", "S_only"] == 660
               and both + n["eligible", "M_only"] == 670, "MELD visual coverage mismatch")
    return rows, groups


def analyze(archive, out, *, details=False):
    """Write pinned Dev results, without materializing raw inputs or dialogue IDs."""
    out = Path(out)
    archive = Path(archive)
    _check(sha256(archive.read_bytes()).hexdigest() == ARCHIVE_SHA256, "wrong R19 archive")
    grouped, per_seed, turns = [], [], []
    with ZipFile(archive) as z:
        receipt = json.loads(z.read("receipt.json"))
        _check(receipt["hold"]["test_policy"] == "HOLD" and not receipt["synthetic"], "invalid receipt")
        populations = {ds: _population(receipt, ds) for ds in ("iemocap", "meld")}
        for seed in SEEDS:
            runs = json.loads(z.read(f"runs/{seed}.json"))
            for ds, (rows, strata) in populations.items():
                selected = {m: _selected(runs[ds][m], rows, ds, m, seed)
                            for m in sorted({m for _, l, r in PAIRS for m in (l, r)})}
                for name, left, right in PAIRS:
                    a, b = selected[left], selected[right]
                    common = dict(dataset=ds, split="dev", contrast=name, seed=seed, left=left, right=right,
                                  left_epoch=a["epoch"], right_epoch=b["epoch"], left_sha256=a["sha256"],
                                  right_sha256=b["sha256"], archive_commit=receipt["head"],
                                  left_commit=_source_commit(receipt, seed, left),
                                  right_commit=_source_commit(receipt, seed, right),
                                  intervention="full", mask_id="native", added_missing=0,
                                  native_visual="nonzero" if ds == "meld" else "all_valid")
                    result = dict(common, **_paired_counts(a["hits"], b["hits"], range(len(rows))))
                    for metric in METRICS:
                        x, y = a["scores"][metric], b["scores"][metric]
                        result["left_" + metric + "_pct"] = 100 * x
                        result["right_" + metric + "_pct"] = 100 * y
                        result["delta_" + metric + "_pp"] = 100 * (x - y)
                    per_seed.append(result)
                    for (group, joint), ix in strata.items():
                        grouped.append(dict(common, speaker_group=group, joint_visibility=joint,
                                            **_paired_counts(a["hits"], b["hits"], ix)))
                    if details:
                        turns.extend(dict(common, **row, left_pred=a["pred"][i], right_pred=b["pred"][i])
                                     for i, row in enumerate(rows))
    out.mkdir(parents=True, exist_ok=True)
    tables = dict(per_seed=per_seed, summary=list(_summary(per_seed)), groups=grouped)
    if details:
        tables["details"] = turns
    return [_save(out / f"p2_{name}.csv", table) for name, table in tables.items()]
