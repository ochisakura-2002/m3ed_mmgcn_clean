"""Read committed AHR-family evidence and compute paired Dev analyses without model inference."""
import csv
from collections import defaultdict
import io
import zipfile

import numpy as np

from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import validate_hold
from scripts.analysis.models.multidag_cl.v2_ahr_analysis import encode, ledger, movement, paired_interval, table
from scripts.runtime.multidag_cl_ta_v0.training import classification_report
from scripts.runtime.multidag_cl_v2_ahr.reference import decode, digest, exact, members
from scripts.runtime.multidag_cl_v2_ahr.runtime import validate_tape

ENDPOINTS = ("Best", "E30")
METRICS = ("accuracy", "weighted_f1", "macro_f1", "uar", "loss")
PAIRS = ((3, 5), (2, 5), (0, 4))


def vector(rows):
    ids = [(r["dialogue_id"], r["utterance_id"], r["speaker"], r["position"], r["true_label"]) for r in rows]
    if not ids or len({r[1] for r in ids}) != len(ids):
        raise ValueError("empty or duplicate Dev identities")
    z = np.asarray([r["logits"] for r in rows], dtype=np.float64)
    y = np.asarray([r["true_label"] for r in rows])
    if z.shape != (len(y), 6) or not np.isfinite(z).all() or not np.issubdtype(y.dtype, np.integer) or np.any((y < 0) | (y >= 6)):
        raise ValueError("invalid Dev labels or logits")
    pred = z.argmax(1)
    shifted = z - z.max(1, keepdims=True)
    log_prob = shifted - np.log(np.exp(shifted).sum(1, keepdims=True))
    probs = np.exp(log_prob)
    if (not np.array_equal(pred, [r["predicted_label"] for r in rows])
            or not np.allclose(probs, [r["probabilities"] for r in rows], atol=1e-6, rtol=1e-5)):
        raise ValueError("committed Dev outputs differ from independently recomputed outputs")
    return ids, y, pred, z, probs, float(-log_prob[np.arange(len(y)), y].mean())


def compare_population(base, candidate, *, bootstrap=True):
    """Both endpoints must carry the same full ordered Dev IDs, speakers, positions and labels."""
    ids, y, a, _, _, _ = vector(base)
    other, _, b, _, _, _ = vector(candidate)
    if ids != other:
        raise ValueError("paired Dev population differs")
    groups = defaultdict(list)
    lengths = defaultdict(int)
    prev = {}
    for did, _, _, _, _ in ids:
        lengths[did] += 1
    for i, (did, _, speaker, position, truth) in enumerate(ids):
        if position != len(groups[("dialogue", did)]):
            raise ValueError("Dev positions must be ordered and contiguous within each dialogue")
        old = prev.get((did, speaker))
        prev[did, speaker] = truth
        history = "0" if position == 0 else "1-4" if position < 5 else "5-14" if position < 15 else "15-29" if position < 30 else "30-59" if position < 60 else "60+"
        length = "1-30" if lengths[did] <= 30 else "31-50" if lengths[did] <= 50 else "51-70" if lengths[did] <= 70 else "71+"
        tags = [("dialogue", did), ("all", "all"), ("history", history), ("length", length),
                ("shift", "NO_SAME_SPEAKER" if old is None else "STABLE" if old == truth else "SHIFT")]
        tags.extend(("class_pair", f"{p}/{q}") for p, q in PAIRS if truth in (p, q))
        for tag in tags:
            groups[tag].append(i)
    strata = []
    for (group, value), indices in groups.items():
        if group == "dialogue":
            continue
        s = np.asarray(indices)
        dialogues = len({ids[i][0] for i in indices})
        before = classification_report(y[s], a[s], loss=0)["metrics"]
        after = classification_report(y[s], b[s], loss=0)["metrics"]
        strata.append({"group": group, "value": value, "targets": len(s), "dialogues": dialogues,
                       "sparse": len(s) < 20 or dialogues < 5, **movement(y[s], a[s], b[s]),
                       "wrong_to_wrong": int(((y[s] != a[s]) & (y[s] != b[s]) & (a[s] != b[s])).sum()),
                       "before": {k: before[k] for k in METRICS[:-1]},
                       "after": {k: after[k] for k in METRICS[:-1]}})
    interval = paired_interval(y, a, b, [item[0] for item in ids]) if bootstrap else None
    return {"groups": strata, "interval": interval}


def analyze_views(labels, v1_views, ahr_views, ahr_without_i):
    """Consume approved view logits in the independently checked paired population order."""
    y = np.asarray(labels)
    def logits(z):
        x = np.asarray(z)
        if x.shape != (len(y), 6) or not np.isfinite(x).all():
            raise ValueError("invalid view or without-I logits")
        return x
    if set(v1_views) != {"00", "01", "10", "11"} or set(ahr_views) != set(v1_views):
        raise ValueError("four views are required per model")
    ahr, v1 = ({k: logits(v) for k, v in data.items()} for data in (ahr_views, v1_views))
    without_i = logits(ahr_without_i)
    interaction = ahr["11"] - without_i
    so = ahr["11"] - ahr["10"] - ahr["01"] + ahr["00"]
    so -= so.mean(-1, keepdims=True)
    report = ledger(y, {k: v.argmax(-1) for k, v in v1.items()}, {k: v.argmax(-1) for k, v in ahr.items()})
    report.update(interaction={"rms": float(np.sqrt(np.mean(interaction**2))),
                               "fraction_above_1e_5": float(np.mean(np.abs(interaction) > 1e-5)),
                               "movement_without_I": movement(y, ahr["11"].argmax(-1), without_i.argmax(-1)),
                               "same_other_rms": float(np.sqrt(np.mean(so**2)))})
    return report


def scientific_gate(arm, correct, total, weighted_f1):
    if total != 980 or not 0 <= correct <= total or not 0 <= weighted_f1 <= 1:
        raise ValueError("the frozen Protocol A scoring population is required")
    if arm != "AHR":
        return "SCIENTIFIC_CONTROL"
    threshold, v1 = .7109162689688828, .7059162689688828
    if correct >= 700 and weighted_f1 >= threshold:
        return "STRONG_GO" if correct >= 705 else "GO"
    if (correct > 695 and weighted_f1 > v1 or correct >= 700 and weighted_f1 == v1
            or correct == 695 and weighted_f1 >= threshold):
        return "REVIEW"
    return "STOP"


def result_tables(result, tape, descriptor, baseline=None):
    validate_hold(result)
    validate_tape(result, tape)
    hist = result["history"]
    expected = descriptor["recipe"]["expected_epochs"]
    best = max(hist, key=lambda r: (r["dev"]["weighted_f1"], -r["dev"]["loss"], -r["epoch"]))
    if ([row["epoch"] for row in hist] != list(range(1, expected+1)) or result["endpoint_epoch"] != expected
            or result["best_epoch"] != best["epoch"] or result["synthetic_only"] != descriptor["binding"]["synthetic_only"]):
        raise ValueError("trajectory or Best selection differs")
    binding = descriptor["binding"]
    arm = binding["config"]["arm"]
    context = {"arm": arm, "seed": 100, "run": binding["run"], "scope": binding["scope"]}
    if result["experiment"]["arm"] != arm:
        raise ValueError("wrong experiment in committed result")
    if not result["synthetic_only"]:
        cert = descriptor["certificate"]
        expected_dev = cert["structure"]["labeled_dev_sha256"]
        if len(hist) != 30 or result["optimizer_steps"] != 210:
            raise ValueError("formal epoch/update budget differs")
    epochs = [dict(context, epoch=row["epoch"], **{f"{s}_{k}": v for s in ("fit", "dev")
                   for k, v in row[s].items()}, update_objective=float(np.mean([r["objective"] for r in row["steps"]])))
              for row in hist]
    summaries, confusion, classes, predictions, calibration, contrasts = [], [], [], [], [], []
    previous = None
    for tag, point in (("Best", best), ("E30", hist[-1])):
        rows = result[tag]["predictions"]
        ids, y, pred, z, prob, nll = vector(rows)
        expected_n = point["dev"]["valid_target_count"]
        if len(ids) != expected_n or previous is not None and ids != previous:
            raise ValueError("endpoint Dev population differs")
        if result["synthetic_only"] and any(not row[1].startswith("synthetic_dev_") for row in ids):
            raise ValueError("non-synthetic row in synthetic analysis")
        if not result["synthetic_only"]:
            from scripts.runtime.multidag_cl_ta_v0.formal import json_identity
            exact(json_identity([[r[1], r[0], r[4]] for r in ids]), expected_dev)
        previous = ids
        metrics = classification_report(y, pred, loss=point["dev"]["loss"])
        if (any(result[tag][k] != v for k, v in metrics.items()) or metrics["metrics"] != point["dev"]
                or abs(nll - point["dev"]["loss"]) > 1e-6 + 1e-5 * nll):
            raise ValueError("independent endpoint score, confusion or CE differs")
        fields = dict(context, endpoint=tag, epoch=point["epoch"])
        summaries.append(dict(fields, **metrics["metrics"]))
        confusion.extend(dict(fields, true_label=i, counts=row,
                              normalized=[n / sum(row) if sum(row) else 0. for n in row])
                         for i, row in enumerate(metrics["confusion_matrix"]))
        classes.extend(dict(fields, **row) for row in metrics["per_class"])
        predictions.extend(dict(fields, **row) for row in rows)
        confidence = prob.max(1)
        bins = np.maximum(np.ceil(10*confidence), 1)
        ece = sum(abs(((pred == y) - confidence)[bins == i].sum()) for i in range(1, 11)) / len(y)
        calibration.append(dict(fields, nll=nll, ece10=float(ece), brier=float(((prob - np.eye(6)[y])**2).sum(1).mean())))
        for p, q in PAIRS:
            delta = z[:, p] - z[:, q]
            difference = delta[y == p, None] - delta[y == q]
            auc = float(((difference > 0) + .5 * (difference == 0)).mean()) if difference.size else None
            contrasts.append(dict(fields, positive=p, negative=q, auroc=auc,
                                  n_positive=int((y == p).sum()), n_negative=int((y == q).sum())))
    if expected == 30:
        summaries.append(dict(context, endpoint="E21-E30_mean", epoch=None,
                              **{k: float(np.mean([r["dev"][k] for r in hist[20:]])) for k in point["dev"]}))
    pairings = [dict(context, status="REQUIRES_PAIRED_INPUTS")]
    intervals = pairings
    scientific = {"status": "NO_SCIENTIFIC_RESULT"}
    baseline_tables = {}
    if baseline is not None:
        if set(baseline) != {*ENDPOINTS, "trajectory"}:
            raise ValueError("baseline requires Best, E30 and the fixed Fit/Dev trajectory")
        pairings, intervals = [], []
        for tag in ENDPOINTS:
            paired = compare_population(baseline[tag]["predictions"], result[tag]["predictions"])
            fields = dict(context, endpoint=tag, baseline="V1_seed100")
            pairings.extend(dict(fields, **row) for row in paired["groups"])
            intervals.append(dict(fields, **paired["interval"]))
        fit_dev = baseline["trajectory"]
        if any([r["epoch"] for r in fit_dev if r["population"] == split] != list(range(1, 31))
               for split in ("Dev", "Fit")):
            raise ValueError("baseline Fit/Dev trajectory differs")
        v1 = {"arm": "V1", "seed": 100, "scope": "CERTIFIED_PROTOCOL_A"}
        v1_metrics = [dict(v1, endpoint=tag, epoch=baseline[tag]["epoch"], **{
            key: baseline[tag]["metrics"][key] for key in METRICS}) for tag in ENDPOINTS]
        v1_metrics.append(dict(v1, endpoint="E21-E30_mean", epoch=None,
                               **{key: float(np.mean([r[key] for r in fit_dev if r["population"] == "Dev"
                                                     and r["epoch"] >= 21])) for key in METRICS}))
        baseline_tables = {"v1_trajectory": [dict(v1, **r) for r in fit_dev], "v1_endpoint": v1_metrics}
        best_confusion = result["Best"]["confusion_matrix"]
        correct = sum(row[i] for i, row in enumerate(best_confusion))
        wf = best["dev"]["weighted_f1"]
        scientific = {"status": scientific_gate(arm, correct, 980, wf), "correct": correct,
                      "n": 980, "weighted_f1": wf, "epoch": best["epoch"], "gpt_review": "PENDING"}
    views = "NO_HISTORY_INCREMENT" if arm == "LOCAL" else "SEPARATE_DIAGNOSTIC_AUTHORIZATION_REQUIRED"
    outputs = {"epochs": epochs, "endpoint": summaries, "steps": [dict(context, epoch=r["epoch"], **s) for r in hist for s in r["steps"]],
               "confusion": confusion, "per_class": classes, "predictions": predictions,
               "class_pairs": contrasts, "calibration": calibration,
               "paired": pairings, "intervals": intervals,
               "scientific_gate": [dict(context, **scientific)], **baseline_tables,
               "views": [dict(context, status=views)],
               "mechanism": [dict(context, status=views)]}
    return {name + ".csv": table(rows) for name, rows in outputs.items()}


def plots(data, scope):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    rows = list(csv.DictReader(io.StringIO(data.decode())))
    outputs, index = {}, []
    for key, label in (("accuracy", "Accuracy"), ("weighted_f1", "Weighted F1"), ("loss", "Hard CE"),
                       ("update_objective", "Training objective")):
        fig = Figure(figsize=(5.8, 3.6), layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        series = ((key, "Update"),) if key == "update_objective" else ((f"fit_{key}", "Fit"), (f"dev_{key}", "Dev"))
        for field, name in series:
            ax.plot([int(r["epoch"]) for r in rows], [float(r[field]) for r in rows], label=name)
        ax.set(title=f"{label} • {scope}", xlabel="Epoch")
        ax.legend(frameon=False)
        for ext in ("png", "svg"):
            out = io.BytesIO()
            fig.savefig(out, format=ext, dpi=140)
            name = f"{key}.{ext}"
            outputs[name] = out.getvalue()
            index.append({"figure": name, "source": "epochs.csv", "sha256": digest(data),
                          "script": "v2_ahr_protocol_a.py", "metric": key, "epochs": len(rows)})
    outputs["figure_index.csv"] = table(index)
    return outputs


def build(result_bytes, descriptor, tape, baseline=None):
    tables = result_tables(decode(result_bytes), tape, descriptor, baseline)
    data = {**tables, **plots(tables["epochs.csv"], descriptor["binding"]["scope"]), "result.json": result_bytes,
            "descriptor.json": encode(descriptor), "sampler_tape.json": encode(tape)}
    if baseline is not None:
        data["v1_reference.json"] = encode(baseline)
    data["manifest.json"] = encode({k: digest(v) for k, v in data.items()})
    data["SHA256SUMS"] = "".join(f"{digest(v)}  {k}\n" for k, v in sorted(data.items())).encode()
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, "w", zipfile.ZIP_DEFLATED) as z:
        for name, value in data.items():
            z.writestr(name, value)
    return raw.getvalue(), sorted(data)


def verify(raw, sha, names, result_sha, descriptor_sha):
    data = members(raw, sha, names)
    sums = data.pop("SHA256SUMS")
    if sums != "".join(f"{digest(v)}  {k}\n" for k, v in sorted(data.items())).encode():
        raise ValueError("archive internal SHA mismatch")
    if decode(data.pop("manifest.json")) != {k: digest(v) for k, v in data.items()}:
        raise ValueError("archive manifest identity differs")
    exact(digest(data["result.json"]), result_sha)
    exact(digest(data["descriptor.json"]), descriptor_sha)
    descriptor, tape = decode(data["descriptor.json"]), decode(data["sampler_tape.json"])
    exact(digest(data["sampler_tape.json"]), descriptor["tape_sha"])
    baseline = decode(data["v1_reference.json"]) if "v1_reference.json" in data else None
    if (baseline is None) != descriptor["binding"]["synthetic_only"]:
        raise ValueError("V1 analysis reference scope differs")
    if baseline is not None:
        from scripts.runtime.multidag_cl_ta_v0.formal import json_identity
        exact(json_identity(baseline), descriptor["certificate"]["v1_analysis_reference_sha256"])
    if any(data.get(k) != v for k, v in result_tables(decode(data["result.json"]), tape, descriptor, baseline).items()):
        raise ValueError("independently reconstructed analysis differs")
    index = list(csv.DictReader(io.StringIO(data["figure_index.csv"].decode())))
    if len(index) != 8 or len({r["figure"] for r in index}) != 8 or any(
            r["figure"] not in data or r["source"] != "epochs.csv" or r["sha256"] != digest(data["epochs.csv"]) for r in index):
        raise ValueError("figure index differs from the committed trajectory")
    return data
