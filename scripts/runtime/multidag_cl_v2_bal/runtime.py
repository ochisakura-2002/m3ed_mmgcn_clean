"""Bind BAL to the native V1 trainer and deployment contracts."""

from copy import deepcopy
import csv
import json
from pathlib import Path
import re
import tarfile
from time import perf_counter

import torch
import yaml

from datasets.iemocap.tav_full_audit_dataset import TAVAuditDataset
from models.multidag_cl.deep_integrated_003.model import PRODUCT
from scripts.runtime.multidag_cl_chain04.checks import snapshot_identity, step_rows
from scripts.runtime.multidag_cl_chain04.history import archive_evidence, reload_best
from scripts.runtime.multidag_cl_chain04.integration import PTrack
from scripts.runtime.multidag_cl_chain04.synthetic import fixture
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import CandidateRuntime, checked_input, objectives
from scripts.runtime.multidag_cl_deep_integrated_003.spec import load_recipe
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.runtime import PairedRuntime
from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.spec import recipe as paired_recipe
from scripts.runtime.multidag_cl_fusion.runtime import training_rng_identity
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity
from scripts.runtime.multidag_cl_ta_v0.training import masked_cross_entropy, seed_everything
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import SyntheticDialogues
from scripts.runtime.multidag_cl_v2_ahr.best_online import _b16, dev_jobs
from scripts.runtime.multidag_cl_v2_ahr.protocol_a import historical_inputs, shape_probe
from scripts.runtime.multidag_cl_v2_ahr.qualification import latency_ratios, stats
from scripts.runtime.multidag_cl_v2_ahr.reference import exact
from scripts.runtime.multidag_cl_v2_ahr.runtime import synthetic
from scripts.runtime.multidag_cl_v2_ahr.v100 import latency, observe_native, score_paths, stress
from scripts.runtime.multidag_cl_v2_r01_r.spec import PROJECTION_HASHES

from .credit import CreditHold, Feedback, MODES

ROOT = Path(__file__).resolve().parents[3]
TASK = "MERC-BAL-SOL-001"
SCHEMA = "merc_bal_protocol_a_v1"
HEAD = "b2ada52316b20bba044e8536e6977b43c1c20691"
CONFIG = "configs/multidag_cl/v2_bal/protocol_a.yaml"
ARMS = MODES[1:]
SCREEN = {"seeds": [100], "updates": 630, "targets": 434700, "gpu_hours": 2, "disk_gib": 3}
EXTENSION = {"seeds": [42, 2024, 2026, 3407], "updates": 2520, "targets": 1738800, "gpu_hours": 4, "disk_gib": 9}
EPOCHS, UPDATES, TARGETS = 30, 210, 144900
TINY_EPOCHS = 3
HISTORY_SEEDS = frozenset(map(str, (100, *EXTENSION["seeds"])))
LIVE_CERTIFICATE_FIELDS = {"archives", "environment", "history", "population", "projection", "rng_chains",
                           "structure", "tapes", "v1_analysis_reference_sha256"}
PREFLIGHT_ONLY_FIELDS = {"five_seed_archive", "weight_certificates"}


def config():
    expected = {"schema": SCHEMA, "task": TASK, "enabled": False, "mode": "OFF", "candidate": "BAL",
                "controls": list(ARMS[1:]), "reference": "V1_CERTIFIED_REUSE",
                "source_config": "configs/multidag_cl/deep_integrated_003/seed100.yaml",
                "paired_config": "configs/multidag_cl/deep_integrated_003_multiseed/paired_v1.yaml",
                "screen": SCREEN, "extension": EXTENSION, "epochs": EPOCHS,
                "updates_per_arm": UPDATES, "targets_per_arm": TARGETS, "test": "HOLD"}
    class UniqueLoader(yaml.SafeLoader):
        def construct_mapping(self, node, deep=False):
            result = super().construct_mapping(node, deep=deep)
            if len(result) != len(node.value):
                raise ValueError("duplicate BAL YAML keys")
            return result
    actual = yaml.load((ROOT / CONFIG).read_bytes(), Loader=UniqueLoader)
    if json_identity(actual) != json_identity(expected):
        raise ValueError("BAL configuration differs from the frozen contract")
    load_recipe()
    paired_recipe()
    return actual


class CreditRuntime:
    """Mixin around native CandidateRuntime or its seed-aware lineage."""

    feedback = None
    rng_chain = None
    before_update = None
    after_update = None

    @property
    def identity(self):
        return {**super().identity, "schema": SCHEMA + "_checkpoint"}

    def forward_batch(self, batch, *, split, active_modalities=None):
        out, ce = super().forward_batch(batch, split=split, active_modalities=active_modalities)
        if self.feedback is not None and split == "train":
            self.feedback.attach(out, batch["speaker_ids_int"], [w.weight for w in self.model.graph_core.readouts])
        return out, ce

    def train_step(self, batch):
        if self.feedback is not None:
            raise CreditHold("nested BAL training step")
        mode = self.experiment["mode"]
        if self.rng_chain is not None:
            expected = self.rng_chain[self.optimizer_steps]
            exact(json_identity(training_rng_identity(self.device)), expected[0])
        feedback = Feedback(mode) if mode != "OFF" else None
        calls = 0

        def before(_optimizer, _args, _kwargs):
            nonlocal calls
            calls += 1
            if calls != 1 or (feedback is not None and feedback.rows is None):
                raise CreditHold("expected exactly one validated backward before AdamW")
            if self.rng_chain is not None:
                exact(json_identity(training_rng_identity(self.device)), expected[1])
                if expected[2] != [{"shape": [*batch["attention_mask"].shape, 300], "training": True}]:
                    raise ValueError("historical Dropout shape differs")
            if self.before_update is not None:
                self.before_update(self.optimizer_steps + 1, int(batch["attention_mask"].sum()))

        handle = self.optimizer.register_step_pre_hook(before)
        try:
            self.feedback = feedback
            row = super().train_step(batch)
            if calls != 1:
                raise CreditHold("missing AdamW step")
            if self.after_update is not None:
                self.after_update(row["step"], row["valid_targets"])
            if self.rng_chain is not None and [row["rng_before_sha256"], row["rng_after_sha256"], row["dropout"]] != expected:
                raise ValueError("native RNG or Dropout chain differs")
            return {**row, "credit": None if feedback is None else feedback.rows}
        finally:
            handle.remove()
            if feedback is not None:
                feedback.close()
            self.feedback = None

    def validate_checkpoint(self, checkpoint):
        super().validate_checkpoint(checkpoint)
        opt = checkpoint["optimizer_state_dict"]
        state = checkpoint["model_state_dict"]
        expected = self.model.state_dict()
        params = tuple(self.model.parameters())
        if (checkpoint["epoch_complete"] is not True or set(opt["state"]) != set(range(len(params)))
                or set(state) != set(expected) or state["_extra_state"] != expected["_extra_state"]):
            raise ValueError("native checkpoint keys or epoch differ")
        for key, value in state.items():
            if key != "_extra_state" and (value.shape != expected[key].shape or value.dtype != expected[key].dtype
                                           or not torch.isfinite(value).all()):
                raise ValueError(f"invalid native checkpoint tensor {key}")
        for i, parameter in enumerate(params):
            moments = opt["state"][i]
            if (set(moments) != {"step", "exp_avg", "exp_avg_sq"} or moments["step"].ndim != 0
                    or moments["step"].item() != checkpoint["optimizer_steps"]
                    or any(t.shape != parameter.shape or t.dtype != parameter.dtype or not torch.isfinite(t).all()
                           for t in (moments["exp_avg"], moments["exp_avg_sq"]))):
                raise ValueError("AdamW moment or step differs")
        if self.rng_chain is not None:
            steps = [step for epoch in checkpoint["history"] for step in epoch["steps"]]
            actual = [[r["rng_before_sha256"], r["rng_after_sha256"], r["dropout"]] for r in steps]
            if actual != self.rng_chain[:len(steps)]:
                raise ValueError("checkpoint historical RNG chain differs")

    def resume(self, path):
        state = super().resume(path)
        self.best_checkpoint = deepcopy(self.best_checkpoint)
        return state


class ScreenRuntime(CreditRuntime, CandidateRuntime):
    pass


class ExtensionRuntime(CreditRuntime, PairedRuntime):
    pass


def synthetic_data(tiny=True):
    return {split: synthetic(split, count) for split, count in (("train", 17 if tiny else 7), ("dev", 2))}


def make_runtime(mode, seed, head, binding, *, history=None, datasets=None, device="cpu"):
    synthetic_only = history is None
    datasets = synthetic_data() if datasets is None and synthetic_only else datasets
    kind = SyntheticDialogues if synthetic_only else TAVAuditDataset
    if (mode not in MODES or set(datasets) != {"train", "dev"}
            or any(type(d) is not kind or split != d.split for split, d in datasets.items())
            or (synthetic_only and seed != 100) or (not synthetic_only and mode == "OFF")):
        raise ValueError("invalid BAL arm, seed or Train/Dev data scope")
    data, tapes, runs, rng = history if not synthetic_only else ({"synthetic": True}, {}, {}, {})
    experiment = {"arm": mode, "mode": mode, "seed": seed, "protocol": SCHEMA, "binding": binding}
    common = dict(experiment=experiment, data_identity=data, git_head=head, synthetic=synthetic_only)
    if seed == 100:
        runtime = ScreenRuntime(PRODUCT, datasets, **common,
                                device="cpu" if synthetic_only else "cuda:0",
                                historical_pairing=None if synthetic_only else runs[seed]["identity"]["batch_pairing"])
    else:
        runtime = ExtensionRuntime(PRODUCT, datasets, **common, seed=seed, tape=tapes[str(seed)])
    if synthetic_only and torch.device(device).type == "cuda":
        runtime.device = torch.device(device)
        seed_everything(runtime.device, seed)
        runtime.model.to(runtime.device)
        runtime.optimizer = torch.optim.AdamW(runtime.model.parameters(), **runtime.optimizer.defaults)
        runtime.initialization["first_update_rng"] = training_rng_identity(runtime.device)
    if not synthetic_only:
        runtime.rng_chain = rng[seed]
        if json_identity(runtime.initialization) != json_identity(runs[seed]["identity"]["initialization"]):
            raise ValueError("V1 initialization differs from the registered seed")
    return runtime


def certified_history(args, *, verify_weights):
    from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file

    for name, digest in PROJECTION_HASHES.items():
        exact(sha256_file(args.projection_dir / name), digest)
    datasets, ref, certificate = historical_inputs(args, verify_weights=verify_weights)
    _, tapes, runs, archive = archive_evidence(args.original_archive, args.paired_archive)
    with tarfile.open(args.paired_archive, "r:gz") as package:
        with package.extractfile("tables/optimizer_steps.csv") as file:
            updates = list(csv.DictReader(file.read().decode("utf-8-sig").splitlines()))
        with package.extractfile("tables/predictions.csv") as file:
            predictions = list(csv.DictReader(file.read().decode("utf-8-sig").splitlines()))
    from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.history import prediction

    rng = {}
    for seed, run in runs.items():
        rows = [r for r in updates if r["seed"] == str(seed) and r["arm"] == PRODUCT]
        exact(json_identity(rows), run["archived_update_rows_sha256"])
        if [int(r["step"]) for r in rows] != list(range(1, UPDATES + 1)):
            raise ValueError("incomplete seed-specific update chain")
        rng[seed] = [[r["rng_before_sha256"], r["rng_after_sha256"], json.loads(r["dropout_json"])] for r in rows]
        if any(left[1] != right[0] for left, right in zip(rng[seed], rng[seed][1:])):
            raise ValueError("discontinuous historical RNG chain")
        run["e30_predictions"] = [prediction(r) for r in predictions
                                  if r["seed"] == str(seed) and r["arm"] == PRODUCT and r["endpoint"] == "E30"]
    if rng[100] != ref.paired["rng_chain"]:
        raise ValueError("seed100 certified RNG chain differs")
    certificate["archives"] = archive["archives"]
    certificate["tapes"] = seed_digests({seed: json_identity(tapes[str(seed)]) for seed in runs})
    certificate["rng_chains"] = seed_digests({seed: json_identity(rows) for seed, rows in rng.items()})
    return datasets, (ref.original["data_identity"], tapes, runs, rng), certificate


def seed_digests(values):
    if (any(type(seed) is not int for seed in values) or {str(seed) for seed in values} != HISTORY_SEEDS
            or any(not re.fullmatch(r"[0-9a-f]{64}", value) for value in values.values())):
        raise ValueError("invalid five-seed historical digest map")
    return {str(seed): value for seed, value in values.items()}


def validate_history_certificate(live, saved):
    if (set(live) != LIVE_CERTIFICATE_FIELDS or set(saved) != LIVE_CERTIFICATE_FIELDS | PREFLIGHT_ONLY_FIELDS
            or any(json_identity(live[field]) != json_identity(saved[field]) for field in LIVE_CERTIFICATE_FIELDS)):
        raise ValueError("live historical assets differ from preflight")


def audit_tape(runtime, epochs, expected=None):
    tape = runtime.audit_sampler(epochs=epochs)
    if expected is not None and tape != expected:
        raise ValueError("live sampler differs from the seed-specific historical tape")
    return tape


def first_shape(runtime, tape):
    lengths = {row["dialogue_id"]: len(row["labels"]) for row in runtime.dataset("train")}
    first = [lengths[did] for did in tape["train"]["1"][0]["dialogue_ids"]]
    expected = None if runtime.rng_chain is None else runtime.rng_chain[0]
    return shape_probe(runtime, first, expected)


@torch.no_grad()
def current_logits(model, x, diagonals):
    d = x.shape[-1]
    blocks = [diag[:, None] * (x @ readout.weight[:, :d].T)
              for diag, readout in zip(diagonals, model.graph_core.readouts)]
    return model.classifier(torch.cat([x, *blocks], dim=-1))


def online_batch(dense, deployed, inputs):
    paths = observe_native(dense, deployed, inputs)
    native = ("U", "logits", "probabilities", "raw", "normalized",
              *(f"{k}{i}" for k in ("c", "H", "M") for i in range(1, 5)))
    count = int(inputs["attention_mask"].sum())
    for route, path in paths.items():
        fields = set(native) - ({"U"} if route == "fixed_x" else set())
        if not fields <= set(path) or not all(len(path[k]) == count and torch.isfinite(path[k]).all() for k in fields):
            raise ValueError(f"missing, nonfinite or incomplete PTrack observations for {route}")
    scores = score_paths(paths)
    raw = sum(r["raw_outside"] for r in scores.values())
    blockers = [[route, *item["blockers"]] for route, item in scores.items() if item["blockers"]]
    return paths["dense"], {"scores": scores, "blockers": blockers, "raw_outside": raw}


def device_probe(runtime, length):
    """Same-device native/autograd check and a synthetic B16 peak estimate, with zero AdamW steps."""
    device = runtime.device
    mode = runtime.experiment["mode"]
    inputs, labels = fixture(device, lengths=(3,), seed=766)
    inputs["speaker_ids_int"][0] = inputs["speaker_ids_int"].new_tensor([0, 0, 1])
    model = runtime.model.train()
    before = training_rng_identity(device)
    with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
        out = model(**inputs)
        ce, _ = masked_cross_entropy(out.logits_ta, labels, out.mask)
        raw, delta = torch.autograd.grad(ce, (out.layer_states[0], out.h_ta))
        rng = training_rng_identity(device)
    x, upstream = raw[0].double(), delta[0].detach().double().reshape(3, 5, 384)
    eye = torch.eye(3, dtype=torch.float64, device=device)
    k = torch.ones_like(eye).tril() / eye.new_tensor([1, 2, 3])[:, None]
    coeff = eye
    native = upstream[:, 0].clone()
    original, swapped = torch.zeros_like(x), torch.zeros_like(x)
    for level, readout in enumerate(model.graph_core.readouts, 1):
        coeff = k @ coeff + .1*eye
        same, other = (upstream[:, level] @ w for w in readout.weight.detach().double().split(384, dim=1))
        native += coeff.diag()[:, None] * same
        original[0] += coeff[1, 0]*same[1] + coeff[2, 0]*other[2]
        original[1] += coeff[2, 1]*other[2]
        swapped[0] += coeff[1, 0]*same[1] + coeff[2, 1]*other[2]
        swapped[1] += coeff[2, 0]*other[2]
    torch.testing.assert_close(x, native + original, atol=1e-6, rtol=1e-5)
    selected = original if mode == "OFF" else swapped
    if mode == "SCALE":
        selected = original * (swapped.norm() / original.norm()) if original.norm() else torch.zeros_like(original)
    with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
        repeated = model(**inputs)
        if not torch.equal(repeated.logits_ta, out.logits_ta) or training_rng_identity(device) != rng:
            raise ValueError("active-mode forward or Dropout RNG differs from native OFF")
        feedback = Feedback(mode) if mode != "OFF" else None
        observed = []
        if feedback is not None:
            feedback.attach(repeated, inputs["speaker_ids_int"], [w.weight for w in model.graph_core.readouts])
        handle = repeated.layer_states[0].register_hook(lambda g: observed.append(g.detach()))
        try:
            ce, _ = masked_cross_entropy(repeated.logits_ta, labels, repeated.mask)
            objectives(repeated, labels, ce)[0]["objective"].backward()
        finally:
            handle.remove()
            if feedback is not None:
                feedback.close()
        if len(observed) != 1:
            raise ValueError("missing native x gradient on target")
        torch.testing.assert_close(observed[0][0].double(), native + selected, atol=1e-6, rtol=1e-5)
    model.zero_grad(set_to_none=True)
    if training_rng_identity(device) != before:
        raise ValueError("synthetic autograd probe modified the training RNG")
    inputs, labels = fixture(device, lengths=(length,)*16, seed=949)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
        out = model(**inputs)
        ce, _ = masked_cross_entropy(out.logits_ta, labels, out.mask)
        feedback = Feedback(mode) if mode != "OFF" else None
        if feedback is not None:
            feedback.attach(out, inputs["speaker_ids_int"], [w.weight for w in model.graph_core.readouts])
        try:
            objectives(out, labels, ce)[0]["objective"].backward()
            if feedback is not None and feedback.rows is None:
                raise ValueError("B16 qualification did not visit both gradient hooks")
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise ValueError("B16 qualification produced a nonfinite training gradient")
        finally:
            if feedback is not None:
                feedback.close()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    reserved = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0
    return {"mode": mode, "same_point_adjoint": "PASS", "shape": [16, length],
            "probed_forward_backward_seconds": perf_counter() - start, "reserved": reserved, "optimizer_updates": 0}


def resource_gate(receipt):
    import math

    ratios = receipt.get("step_p95_ratios", {})
    return (set(ratios) == {"synthetic_step", "natural_dev_step"}
            and all(len(group) == 3 and all(math.isfinite(x) and 0 < x <= 1.25 for x in group)
                    for group in ratios.values()))


@torch.inference_mode()
def online_dev(pair, jobs, predictions, budget):
    from scripts.runtime.multidag_cl_v2_ahr.best_online import row_key

    expected = {row_key(row): row for row in predictions}
    if len(expected) != len(predictions):
        raise ValueError("duplicate archived Best keys")
    records, views, blockers, raw = [], [], [], 0
    for i, (inputs, keys) in enumerate(jobs):
        budget()
        dense, record = online_batch(*pair, inputs)
        if len(keys) != len(dense["x"]) or any(key not in expected for key in keys):
            raise ValueError("Dev keys differ from locked Best")
        refs = [expected.pop(key) for key in keys]
        errors = {k: stats(dense[k], dense[k].new_tensor([row[k] for row in refs], dtype=torch.float64))
                  for k in ("logits", "probabilities")}
        flips = int((dense["logits"].argmax(-1) != dense["slot"].new_tensor([r["predicted_label"] for r in refs])).sum())
        blockers.extend([i, name] for name, row in errors.items() if row["outside"])
        if flips:
            blockers.append([i, "argmax"])
        blockers.extend([i, *b] for b in record["blockers"])
        raw += record["raw_outside"]
        n = inputs["lengths"].tolist()
        offsets = [sum(n[:j]) for j in range(len(n))]
        prefix_scores = []
        for b, total in enumerate(n):
            length = max(1, total // 2)
            prefix = {k: v[b:b+1, :length] for k, v in inputs.items() if k != "lengths"}
            prefix["lengths"] = inputs["lengths"].new_tensor([length])
            actual = pair[0].dense(**prefix).logits_ta[0]
            reference = dense["logits"][offsets[b]:offsets[b] + length]
            score = stats(actual, reference)
            score["argmax_flips"] = int((actual.argmax(-1) != reference.argmax(-1)).sum())
            prefix_scores.append(score)
            if score["outside"] or score["argmax_flips"]:
                blockers.append([i, "prefix", b])
        z = current_logits(pair[0].model, dense["x"], [dense[f"c{j}"] for j in range(1, 5)])
        if not torch.isfinite(z).all():
            raise ValueError("nonfinite 00 logits")
        for row, slot, logits, probs in zip(refs, dense["slot"].tolist(), z.tolist(), z.softmax(-1).tolist()):
            views.append({**row, "slot": slot, "logits": logits, "probabilities": probs,
                          "predicted_label": max(range(6), key=logits.__getitem__)})
        records.append({**record, "stored_best": errors, "stored_flips": flips, "prefix": prefix_scores})
    if expected:
        raise ValueError("missing predictions in Best Dev qualification")
    budget()
    pressure = stress(pair[1])
    raw += sum(row["raw"]["outside"] for row in pressure.values())
    if any(row["normalized"]["outside"] for row in pressure.values()):
        blockers.append(["2048-fixed-x", "normalized"])
    return {"batches": records, "stress": pressure, "raw_outside": raw, "blockers": blockers, "00": views}


def matched_latency(pairs, jobs, device, budget):
    streams = [dialogue for inputs, _ in jobs for dialogue in step_rows(inputs)]
    if jobs[0][0]["attention_mask"].size(0) != 16 or len(streams) != 20 or sum(map(len, streams)) != 980:
        raise ValueError("registered latency requires B16 and the complete 20-dialogue Dev cohort")
    groups = []
    for order in ("AB", "BA", "AB"):
        measured = {}
        for label in (("V1", "BAL") if order == "AB" else ("BAL", "V1")):
            online = pairs[label][1]
            measured[label] = {"synthetic_step": latency(online, device, budget_check=budget),
                               "natural_dev_step": latency(online, device, streams=streams, budget_check=budget)}
        groups.append({"order": order, "arms": measured})
    ratios = {}
    for scope, n in (("synthetic_step", 12800), ("natural_dev_step", 980)):
        series = [(g["order"], g["arms"]["V1"][scope]["turn_seconds"], g["arms"]["BAL"][scope]["turn_seconds"])
                  for g in groups]
        ratios[scope], _ = latency_ratios(series, n=n)
    return {"step_p95_ratios": ratios, "groups": groups, "main_state_bytes": 12288,
            "canonical_b16_dev": {k: _b16(v, jobs[0][0], device, budget) for k, v in pairs.items()}}


def best_online(runtime, run, result, tape, seed, history, certificate, budget):
    from scripts.runtime.multidag_cl_chain04.checks import load_verified

    _, _, runs, _ = history
    budget()
    candidate = load_verified(run / "checkpoints/best_model.pt", result["checkpoints"]["best_model.pt"])
    runtime.validate_checkpoint(candidate)
    if candidate["epoch"] != result["best_epoch"]:
        raise ValueError("Best epoch differs from the committed selector")
    runtime.model.load_state_dict(candidate["model_state_dict"], strict=True)
    runtime.model.eval()
    deployment = runtime.model.deployment()
    deployed = load_verified(run / "checkpoints/deploy_state_dict.pt", result["checkpoints"]["deploy_state_dict.pt"])
    if snapshot_identity(deployment.state_dict()) != snapshot_identity(deployed):
        raise ValueError("deployment projection differs from selected Best")
    deployment.load_state_dict(deployed, strict=True)
    baseline_dense, baseline_online, v1_receipt = reload_best(seed, runs[seed], runtime.device)
    if json_identity(v1_receipt) != json_identity(certificate["weight_certificates"][str(seed)]):
        raise ValueError("V1 Best changed since qualification")
    pairs = {"BAL": (PTrack(runtime.model), PTrack(deployment)), "V1": (baseline_dense, baseline_online)}
    jobs = dev_jobs(runtime.dataset("dev"), tape, runtime.device)
    if sum(len(keys) for _, keys in jobs) != 980:
        raise ValueError("Best requires 980 Dev targets")
    results = {role: online_dev(pairs[role], jobs, rows, budget)
               for role, rows in (("BAL", result["Best"]["predictions"]), ("V1", runs[seed]["predictions"]))}
    performance = matched_latency(pairs, jobs, runtime.device, budget)
    return {"arms": results, "resources": performance,
            "raw_status": "WARN" if any(item["raw_outside"] for item in results.values()) else "PASS",
            "deployment": "PASS" if resource_gate(performance) and not any(item["blockers"] for item in results.values()) else "HOLD"}
