"""Compare the five locked Best predictions and measure deployment on V100."""

from collections import defaultdict
from math import ceil
from statistics import median
from time import perf_counter

import torch

from datasets.iemocap.tav_full_audit_dataset import collate
from models.multidag_cl.ta_v0 import LABEL_VOCAB
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import checked_input
from scripts.runtime.multidag_cl_ta_v0.training import classification_report
from scripts.workflows.benchmarks.run_merc_deep_integrated_003 import synthetic_batch

from .checks import compare_paths, difference, step_rows


LOW_MARGIN = 0.01


def _key(row):
    return tuple(row[k] for k in ("utterance_id", "dialogue_id", "position", "speaker", "true_label"))


def _scores(logits, labels):
    loss = float(torch.nn.functional.cross_entropy(logits, labels))
    return classification_report(labels.tolist(), logits.argmax(-1).tolist(), loss=loss)


def _diagnostics(rows, historical, actual, labels):
    margin = historical.topk(2, dim=-1).values.diff(dim=-1).abs().flatten()
    change = actual.argmax(-1) != historical.argmax(-1)
    buckets = defaultdict(list)
    for index, row in enumerate(rows):
        length = row["dialogue_length"]
        length_range = next((name for limit, name in ((16, "1-16"), (32, "17-32"), (64, "33-64"))
                             if length <= limit), "65+")
        buckets["class/" + LABEL_VOCAB[labels[index]]].append(index)
        buckets["length/" + length_range].append(index)
        buckets["margin/" + ("low" if margin[index] <= LOW_MARGIN else "other")].append(index)
    examples = [{"utterance_id": rows[i]["utterance_id"], "historical_margin": float(margin[i]),
                 "historical_class": int(historical[i].argmax()), "current_class": int(actual[i].argmax())}
                for i in change.nonzero().flatten().tolist()]
    return {
        "low_margin_threshold": LOW_MARGIN,
        "all": difference(actual, historical),
        "argmax_changes": len(examples), "flips": examples,
        "by_bucket": {key: {"rows": len(i), "argmax_changes": int(change[i].sum()),
                            "logits": difference(actual[i], historical[i])} for key, i in buckets.items()},
    }


@torch.inference_mode()
def best_predictions(dense, adapter, dev, run, device, tape):
    samples = {row["dialogue_id"]: row for row in dev}
    ordered = [did for batch in tape["dev"]["1"] for did in batch["dialogue_ids"]]
    if len(ordered) != 20 or len(set(ordered)) != 20 or set(ordered) != samples.keys():
        raise ValueError("archived Dev batch order differs from the loaded projection")
    archived = {_key(row): row for row in run["predictions"]}
    batches, rows = [], []
    for group in tape["dev"]["1"]:
        batch = collate([samples[did] for did in group["dialogue_ids"]])
        if int(batch["lengths"].sum()) != group["valid_targets"]:
            raise ValueError("archived Dev batch count differs from the loaded projection")
        inputs = checked_input(batch, device)
        reference = dense.dense(**inputs).logits_ta
        host = reference.cpu().tolist()
        batches.append((group["dialogue_ids"], batch["lengths"].tolist(), inputs, reference))
        for b, (did, uids) in enumerate(zip(batch["dialogue_ids"], batch["utterance_ids"])):
            for t, uid in enumerate(uids):
                key = (uid, did, t, int(batch["speaker_ids_int"][b, t]), int(batch["labels"][b, t]))
                old = archived.pop(key)
                rows.append({**{k: old[k] for k in ("utterance_id", "dialogue_id", "position", "speaker", "true_label")},
                             "dialogue_length": len(uids), "historical_logits": old["logits"],
                             "historical_class": old["predicted_label"],
                             "dense_logits": host[b][t]})
    if len(rows) != 980 or archived or len({r["utterance_id"] for r in rows}) != len(rows):
        raise ValueError("the seed must have exactly 980 one-to-one archived Dev matches")
    logits = {key: torch.tensor([r[f"{key}_logits"] for r in rows], dtype=torch.float64)
              for key in ("historical", "dense")}
    labels = torch.tensor([r["true_label"] for r in rows])
    if logits["historical"].argmax(-1).tolist() != [r["historical_class"] for r in rows]:
        raise ValueError("archived categories differ from archived logit argmax")
    history = _diagnostics(rows, logits["historical"], logits["dense"], labels)
    scores = {key: _scores(values, labels) for key, values in logits.items()}
    for key in ("accuracy", "weighted_f1", "macro_f1", "uar"):
        if abs(scores["historical"]["metrics"][key] - float(run["best"][key])) > 1e-12:
            raise ValueError(f"archived {key} differs from class reconstruction")
    result = {
        "required_pass": False, "historical_dense": history,
        "archive_representation": "CSV decimal strings from original floating-point logits, compared in float64",
        "metrics": scores, "best_epoch": int(run["best"]["epoch"]), "predictions": rows,
    }
    if history["all"]["outside"] or history["argmax_changes"]:
        result["deployment_status"] = "BLOCKED_BY_HISTORICAL_DENSE"
        return result
    checks, offset = [], 0
    for dialogue_ids, lengths, inputs, reference in batches:
        report, values = compare_paths(dense, adapter, inputs)
        if not torch.equal(reference, values["dense"]):
            raise ValueError("repeated Dense differs inside the same certified batch")
        checks.append({"dialogue_ids": dialogue_ids, "lengths": lengths, **report})
        for key in ("scan", "step"):
            for index, value in enumerate(values[key][inputs["attention_mask"]].cpu().tolist(), offset):
                rows[index][f"{key}_logits"] = value
        offset += sum(lengths)
    diagnostics = {}
    for key in ("scan", "step"):
        current = torch.tensor([r[f"{key}_logits"] for r in rows], dtype=torch.float64)
        diagnostics[key] = _diagnostics(rows, logits["dense"], current, labels)
        scores[key] = _scores(current, labels)
    result.update(required_pass=all(check["required_pass"] for check in checks),
                  native_diagnostics=checks, dense_relative=diagnostics,
                  deployment_status="EVALUATED")
    return result


def _percentile(samples):
    return sorted(samples)[ceil(.95 * len(samples)) - 1]


@torch.inference_mode()
def efficiency(dense, adapter, dev, seed100_tape, device, *, warmup=20, repeats=100):
    if device.type != "cuda" or "V100" not in torch.cuda.get_device_name(device):
        raise ValueError("efficiency requires the target V100")
    standard = checked_input(synthetic_batch([128]), device)
    samples = {s["dialogue_id"]: s for s in dev}
    groups = [row for row in seed100_tape["dev"]["1"] if len(row["dialogue_ids"]) == 16]
    group, = groups
    typical = checked_input(collate([samples[did] for did in group["dialogue_ids"]]), device)

    def timed(call, targets):
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        baseline = {"allocated": torch.cuda.memory_allocated(device), "reserved": torch.cuda.memory_reserved(device)}
        torch.cuda.reset_peak_memory_stats(device)
        for _ in range(warmup):
            call()
        torch.cuda.synchronize(device)
        raw = []
        for _ in range(repeats):
            start = perf_counter()
            call()
            torch.cuda.synchronize(device)
            raw.append(perf_counter() - start)
        return {"seconds": raw, "p50_seconds": median(raw), "p95_seconds": _percentile(raw),
                "targets_per_second": targets * repeats / sum(raw), "baseline_bytes": baseline,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}

    result = {}
    for key, inputs in (("B1_L128", standard), ("B16_archived_dev", typical)):
        shape = list(inputs["attention_mask"].shape)
        lengths = inputs["lengths"].tolist()
        result[key] = {"shape": shape, "lengths": lengths,
                       "dense": timed(lambda: dense.dense(**inputs), sum(lengths)),
                       "scan": timed(lambda: adapter.scan(**inputs), sum(lengths))}
    turns, = step_rows(standard)
    turns_by_repeat = []

    def dialogue():
        state = adapter.initial_state()
        times = []
        torch.cuda.synchronize(device)
        for turn in turns:
            start = perf_counter()
            _, state = adapter.step(state, **turn)
            torch.cuda.synchronize(device)
            times.append(perf_counter() - start)
        turns_by_repeat.append(times)
        return state

    final = dialogue()
    step = timed(dialogue, len(turns))
    raw = turns_by_repeat[-repeats:]
    pooled = [value for round_ in raw for value in round_]
    step.update(turn_seconds=raw, turn_p50_seconds=median(pooled), turn_p95_seconds=_percentile(pooled),
                turn_targets_per_second=len(pooled) / sum(pooled), persistent_state=final.storage_bytes(),
                persistent_state_with_support=adapter.initial_state(track_support=True).storage_bytes())
    return {"seed": 100, "warmup": warmup, "repeats": repeats, "shapes": result, "step_L128": step,
            "scope": "synchronized FP32 device-resident supplied features to logits",
            "comparison_007": "historical descriptive reference only",
            "original_feature_latency_and_robot_validation": "UNMEASURED"}
