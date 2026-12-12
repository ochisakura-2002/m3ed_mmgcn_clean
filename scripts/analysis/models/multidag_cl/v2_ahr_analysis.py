"""S00 synthetic analysis. Committed JSON is sufficient to publish, verify and replot."""
import csv
import io
import json
import zipfile

import numpy as np
import torch

from models.experimental.v2_ahr.model import AHRModel, current_view, paired_readout
from models.experimental.multidag_cl_design007_ecml import readout
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import validate_hold
from scripts.runtime.multidag_cl_ta_v0.training import classification_report
from scripts.runtime.multidag_cl_v2_ahr.reference import decode, digest, members, exact
from scripts.runtime.multidag_cl_v2_ahr.qualification import resources
from scripts.runtime.multidag_cl_v2_ahr.runtime import validate_tape


def encode(obj):
    return (json.dumps(obj, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()


def table(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v
                         for k, v in row.items()})
    return stream.getvalue().encode()


def scores(cm):
    support = cm.sum(-1)
    tp = cm.diagonal(axis1=-2, axis2=-1)
    f1 = 2 * tp / np.maximum(1, support + cm.sum(-2))
    n = support.sum(-1)
    return np.stack((tp.sum(-1) / n, (f1 * support).sum(-1) / n), -1)


def movement(labels, previous, current):
    before, after = previous == labels, current == labels
    r, d = int((~before & after).sum()), int((before & ~after).sum())
    if r - d != int(after.sum() - before.sum()):
        raise ValueError("repair balance failed")
    return {"repair": r, "damage": d, "changed": int((previous != current).sum())}


def ledger(labels, v1, ahr):
    """All vectors are paired in the same immutable target order. Units are pp."""
    y = np.asarray(labels)
    if not len(y) or y.ndim != 1 or np.any((y < 0) | (y >= 6)):
        raise ValueError("invalid labels")
    output = {}
    for arm, views in (("V1", v1), ("AHR", ahr)):
        if set(views) != {"00", "01", "10", "11"}:
            raise ValueError("missing intervention")
        metrics = {}
        for key, p in views.items():
            if np.shape(p) != y.shape or np.any((p < 0) | (p >= 6)):
                raise ValueError("invalid prediction")
            metrics[key] = 100 * scores(np.bincount(6*y + p, minlength=36).reshape(6, 6))
        pairs = ("00-11", "00-10", "00-01", "01-11", "10-11")
        output[arm] = {"metrics": {k: val.tolist() for k, val in metrics.items()},
                       "history": (metrics["11"] - metrics["00"]).tolist(),
                       "moves": {p: movement(y, views[p[:2]], views[p[3:]]) for p in pairs}}
    output["relative_moves"] = {k: movement(y, v1[k], ahr[k]) for k in v1}
    for i, name in enumerate(("ACC", "W-F1")):
        delta = lambda k: output["AHR"]["metrics"][k][i] - output["V1"]["metrics"][k][i]
        c, h, total = delta("00"), output["AHR"]["history"][i] - output["V1"]["history"][i], delta("11")
        if abs(total - c - h) > 1e-10:
            raise ValueError("relative history identity failed")
        output[name] = {"Delta_C": c, "Delta_H": h, "Delta_FULL": total, "identity_error": total - c - h}
    return output


def paired_interval(y, before, after, dialogues, *, strata=None, repeats=10000):
    """One fixed seed. Shared draw indices are independent of predictions."""
    ids = list(dict.fromkeys(dialogues))
    strata = strata or {d: "all" for d in ids}
    if set(ids) != set(strata) or len(dialogues) != len(y) or len(ids) < 2:
        raise ValueError("unidentified clusters")
    groups = [[i for i, d in enumerate(ids) if strata[d] == s] for s in dict.fromkeys(strata[d] for d in ids)]
    rng = np.random.Generator(np.random.PCG64(20261212))
    idx = np.concatenate([rng.choice(g, (repeats, len(g))) for g in groups], 1).astype("<i8")
    def metric(p):
        codes = 6 * np.asarray(y) + np.asarray(p)
        counts = np.array([np.bincount(codes[np.asarray(dialogues) == d], minlength=36) for d in ids])
        return scores(counts[idx].sum(1).reshape(-1, 6, 6))
    delta = (metric(after) - metric(before)) * 100
    return {"ci_pp": np.quantile(delta, [.025, .975], axis=0, method="linear").tolist(),
            "index_sha256": digest(idx.tobytes()), "order_sha256": digest(encode(ids))}


@torch.inference_mode()
def interventions(adapter, inputs):
    """Read-only target interventions, reusing the same history at all four corners."""
    out, e = adapter.dense(**inputs, observe=True)
    base, x = adapter.model, e.h0
    candidate = getattr(adapter, "candidate", None)
    if candidate is not None and (not isinstance(candidate, AHRModel) or candidate.mode != "AHR"):
        raise ValueError("requires OFF or AHR")
    c = current_view(x, base.graph_core.readouts, e.current_coeff)
    first = e.speaker_slot == 0
    own = torch.stack([first, ~first], -1)[..., None, None]
    def effect(mask):
        h = e.strict_history * mask
        return torch.cat([torch.zeros_like(x)] + [readout(layer, h[..., i, :], first)
                          for i, layer in enumerate(base.graph_core.readouts)], -1)
    s, o = effect(own), effect(~own)
    def classify(z):
        logits = (base.classifier(z) if candidate is None else
                  paired_readout(base.classifier, candidate.anchor, x, z, c, "AHR"))
        return logits[e.valid]
    z = {k: classify(u) for k, u in (("00", c), ("01", c + o), ("10", c + s), ("11", c + s + o))}
    native = out.logits_ta[e.valid]
    torch.testing.assert_close(z["11"], native, atol=1e-6, rtol=1e-5)
    if not torch.equal(z["11"].argmax(-1), native.argmax(-1)):
        raise ValueError("reconstruction changes predictions")
    center = lambda a: a - a.mean(-1, keepdim=True)
    interaction = center(z["11"] - z["00"] - classify(s + o) + classify(torch.zeros_like(c)))
    return z, {"I": interaction, "without_I": z["11"] - interaction,
               "SxO": center(z["11"] - z["01"] - z["10"] + z["00"]),
               "S": .5 * (z["10"] - z["00"] + z["11"] - z["01"]),
               "O": .5 * (z["01"] - z["00"] + z["11"] - z["10"])}


def validate_result(result, tape):
    validate_hold(result)
    validate_tape(result, tape)
    history = result["history"]
    best = max(history, key=lambda r: (r["dev"]["weighted_f1"], -r["dev"]["loss"], -r["epoch"]))
    if (result["synthetic_only"] is not True or result["best_epoch"] != best["epoch"]
            or result["endpoint_epoch"] != len(history)):
        raise ValueError("selector or synthetic scope differs")
    calibrated, identity = [], None
    for tag, item in (("Best", best), ("E30", history[-1])):
        endpoint = result[tag]
        pred = endpoint["predictions"]
        ids = [(r["utterance_id"], r["dialogue_id"], r["position"], r["speaker"], r["true_label"]) for r in pred]
        if (len({i[0] for i in ids}) != len(ids) or (identity and identity != ids)
                or not all(i[0].startswith("synthetic_dev_") for i in ids)):
            raise ValueError("population mismatch")
        identity = ids
        z = np.array([r["logits"] for r in pred], dtype=np.float64)
        y = np.array([r["true_label"] for r in pred])
        top = z.argmax(1)
        prob = np.exp(z - z.max(1, keepdims=True))
        prob /= prob.sum(1, keepdims=True)
        nll = float(-np.log(prob[np.arange(len(y)), y]).mean())
        recomputed = classification_report(y, top, loss=item["dev"]["loss"])
        if (z.shape != (len(y), 6) or not np.isfinite(z).all()
                or not np.array_equal(top, [r["predicted_label"] for r in pred])
                or not np.allclose(prob, [r["probabilities"] for r in pred], atol=1e-6, rtol=1e-5)
                or any(v != endpoint[k] for k, v in recomputed.items()) or item["dev"] != endpoint["metrics"]
                or abs(nll - item["dev"]["loss"]) > 1e-6 + 1e-5 * nll):
            raise ValueError("predictions or metrics disagree")
        conf = prob.max(1)
        ece = sum(abs(((top == y) - conf)[np.ceil(10*conf) == j].sum()) for j in range(1, 11)) / len(y)
        calibrated.append(dict(endpoint=tag, nll=nll, ece10=ece,
                               brier=float(((prob - np.eye(6)[y])**2).sum(1).mean())))
    return calibrated


def plots(epoch_bytes):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    rows = list(csv.DictReader(io.StringIO(epoch_bytes.decode())))
    fig = Figure(figsize=(8, 3.6), layout="constrained")
    FigureCanvasAgg(fig)
    for ax, key, title in zip(fig.subplots(1, 2), ("loss", "weighted_f1"), ("Hard CE", "Weighted F1")):
        for split, color in (("fit", "#1e6085"), ("dev", "#bd5929")):
            series = [float(r[split + "_" + key]) for r in rows]
            ax.plot(range(1, len(rows) + 1), series, color=color, label=split)
        ax.set(title=title, xlabel="Epoch")
        ax.legend(frameon=False)
    fig.suptitle("Synthetic CPU qualification only")
    files = {}
    for ext in ("png", "svg"):
        buf = io.BytesIO()
        fig.savefig(buf, format=ext, dpi=140)
        files["curves." + ext] = buf.getvalue()
    return files


def tables(result, tape):
    rows = result["history"]
    tags = ("Best", "E30")
    epochs = table([dict(epoch=row["epoch"], **{s + "_" + k: v for s in ("fit", "dev")
                                               for k, v in row[s].items()}) for row in rows])
    data = {"epochs.csv": epochs, "calibration.csv": table(validate_result(result, tape)),
            "steps.csv": table([dict(epoch=r["epoch"], **s) for r in rows for s in r["steps"]]),
            "endpoint.csv": table([dict(endpoint=k, **result[k]["metrics"]) for k in tags]),
            "confusion.csv": table([dict(endpoint=k, true_label=i, counts=row) for k in tags
                                    for i, row in enumerate(result[k]["confusion_matrix"])]),
            "figure_index.csv": table([dict(figure="curves." + ext, source="epochs.csv", sha256=digest(epochs),
                                            script="v2_ahr_analysis.py", filter="all", units="nats,fraction",
                                            epochs=len(rows)) for ext in ("png", "svg")])}
    for key in ("predictions", "per_class"):
        data[key + ".csv"] = table([dict(endpoint=k, **p) for k in tags for p in result[k][key]])
    for name in ("paired", "intervals", "views", "mechanism"):
        data[name + ".csv"] = table([dict(status="NA", reason="single arm synthetic eligibility only")])
    return data


def build(result_bytes, descriptor, tape, identity):
    result = decode(result_bytes)
    data = tables(result, tape)
    data.update(plots(data["epochs.csv"]))
    data["result.json"] = result_bytes
    resource = {"scope": "analytical", "ahr_candidate": resources(), "actual_arm": result["experiment"]["arm"],
                "actual_train_parameters": result["parameter_count"],
                "actual_deploy_parameters": result["deployment_parameter_count"]}
    for name, item in {"identity": identity, "descriptor": descriptor, "sampler_tape": tape,
                       "resources": resource, "initialization": result["initialization"],
                       "checkpoint_identity": result["checkpoints"],
                       "preflight": {"descriptor_sha256": digest(encode(descriptor)), "synthetic": True},
                       "decision": {"scientific": "NOT_ESTABLISHED", "analysis_updates": 0}}.items():
        data[name + ".json"] = encode(item)
    data["manifest.json"] = encode({k: digest(v) for k, v in data.items()})
    data["SHA256SUMS"] = "".join(f"{digest(v)}  {k}\n" for k, v in sorted(data.items())).encode()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, raw in data.items():
            z.writestr(name, raw)
    return buf.getvalue(), sorted(data)


def verify(raw, sha, result_sha, names):
    files = members(raw, sha, names)
    sums = files.pop("SHA256SUMS")
    if sums != "".join(f"{digest(v)}  {k}\n" for k, v in sorted(files.items())).encode():
        raise ValueError("internal hash mismatch")
    if decode(files.pop("manifest.json")) != {k: digest(v) for k, v in files.items()}:
        raise ValueError("manifest mismatch")
    exact(digest(files["result.json"]), result_sha)
    result = decode(files["result.json"])
    desc = decode(files["descriptor.json"])
    if (decode(files["identity.json"]) != desc["recipe"]
            or decode(files["checkpoint_identity.json"]) != result["checkpoints"]
            or decode(files["initialization.json"]) != result["initialization"]
            or desc["recipe"]["initialization"] != result["initialization"]
            or desc["recipe"]["runtime"]["experiment"] != result["experiment"]
            or desc["tape_sha"] != digest(files["sampler_tape.json"])
            or decode(files["preflight.json"]) != {"descriptor_sha256": digest(files["descriptor.json"]),
                                                   "synthetic": True}
            or decode(files["decision.json"]) != {"scientific": "NOT_ESTABLISHED", "analysis_updates": 0}):
        raise ValueError("archive binding changed")
    if any(files[k] != v for k, v in tables(result, decode(files["sampler_tape.json"])).items()):
        raise ValueError("analysis tables disagree")
    return files
