"""CPU synthetic qualification through the same entry points used for certification."""

from dataclasses import replace
from hashlib import sha256

import torch

from models.experimental.multidag_cl_design007_ecml import ATOL, RTOL
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import checked_input, objectives
from scripts.runtime.multidag_cl_ta_v0.training import cpu_snapshot, masked_cross_entropy
from scripts.workflows.benchmarks.run_merc_deep_integrated_003 import synthetic_batch

from .checks import (
    certify_weights, compare_paths, difference, fixed_h0, load_verified, new_model, step_rows,
    training_identity,
)
from .integration import FEATURES, MAX_ID, PTrack


def _require(test, message):
    if not test:
        raise ValueError(message)


def fixture(device, *, lengths=(128, 13, 6), seed=20261203):
    batch = synthetic_batch(lengths, seed=seed)
    inputs = checked_input(batch, device)
    valid = inputs["attention_mask"]
    support = valid[..., None].expand(-1, -1, 3).clone()
    if valid.size(1) >= 8:
        support[:, :8] = support.new_tensor([[bool(i & bit) for bit in (1, 2, 4)] for i in range(8)])
    ids = inputs["speaker_ids_int"]
    ids[valid & (ids == 1)] = MAX_ID
    inputs["availability"] = support & valid[..., None]
    return inputs, batch["labels"].to(device)


def rejection(call):
    try:
        call()
    except (TypeError, ValueError) as exc:
        return str(exc)
    raise ValueError("illegal call unexpectedly succeeded")


@torch.inference_mode()
def causal_and_domain(interface, inputs):
    original, _ = interface.scan(**inputs, observe=True)
    boundary = 5
    future = {k: v.clone() for k, v in inputs.items()}
    for k in FEATURES:
        future[k][:, boundary:] *= -2
    future["availability"][:, boundary:] = False
    ids = future["speaker_ids_int"]
    ids[:, boundary:] = torch.where(future["attention_mask"][:, boundary:], MAX_ID - ids[:, boundary:], -1)
    swapped = {**inputs, "speaker_ids_int": torch.where(inputs["attention_mask"],
                                                       MAX_ID - inputs["speaker_ids_int"], -1)}
    renamed = interface.scan(**swapped)
    prefix = {k: v[:1, :boundary] for k, v in inputs.items() if k != "lengths"}
    prefix["lengths"] = inputs["lengths"].new_tensor([boundary])
    comparisons = {}
    for name in ("scan", "dense"):
        forward = getattr(interface, name)
        ref = forward(**inputs).logits_ta
        for kind, actual, expected in (
                ("future", forward(**future).logits_ta[:, :boundary], ref[:, :boundary]),
                ("valid_prefix", forward(**prefix).logits_ta, ref[:1, :boundary]),
                ("id_rename", forward(**swapped).logits_ta, ref)):
            comparisons[f"{name}_{kind}"] = difference(actual, expected)
    _require(torch.equal(original.logits_ta, renamed.logits_ta)
             and all(not r["outside"] for r in comparisons.values()), "causal prefix or ID invariance differs")
    two = step_rows(inputs)[:2]
    states = [interface.initial_state(track_support=True) for _ in two]
    separate = []
    for rows in two:
        state = interface.initial_state(track_support=True)
        expected = []
        for row in rows[:8]:
            logits, state = interface.step(state, **row)
            expected.append(logits)
        separate.append(expected)
    for t in range(8):
        for b, rows in enumerate(two):
            out, states[b] = interface.step(states[b], **rows[t])
            _require(torch.equal(out, separate[b][t]), "interleaving modified independent dialogue outputs")
    row = two[0][0]
    blank = interface.initial_state(track_support=True)
    first, missing, first_view = interface.step(blank, **row, observe=True)
    _require(missing.count == 1 and missing.speakers == (0,) and not missing.support.any()
             and not first_view.history_speaker_seen.any() and not first_view.strict_history.any()
             and not first_view.h0.any(), "all-missing first event or empty history differs")
    # Force a zero numerical history while preserving read-before-write support.
    zero_features = {k: torch.zeros_like(row[k]) for k in FEATURES}
    visible = torch.ones_like(row["availability"])
    zero_prior = replace(missing, support=visible.new_tensor([[True] * 4, [False] * 4]))
    _, _, zero = interface.step(zero_prior, **{**row, **zero_features, "availability": visible}, observe=True)
    _require(zero.history_block_available[0].all() and not zero.strict_history.any(),
             "zero valued history lost declared support")
    chosen = states[0]
    _, advanced, view = interface.step(chosen, **row, observe=True)
    _require(advanced.count == chosen.count + 1 and torch.equal(advanced.sums[0], chosen.sums[0])
             and not torch.equal(advanced.sums[1:], chosen.sums[1:])
             and torch.equal(advanced.support, chosen.support) and torch.equal(view.track_states, view.strict_history),
             "all-missing valid turn did not advance numeric history correctly")
    reset, _ = interface.step(interface.initial_state(), **row)
    _require(torch.equal(reset, first), "reset retained previous dialogue state")
    saved = (chosen.sums.clone(), chosen.support.clone(), chosen.count, chosen.speakers)

    def step(state=chosen, **overrides):
        return interface.step(state, **{**row, **overrides})

    invalid = {f"id_{str(i)}": rejection(lambda: step(speaker_id=i))
               for i in (True, -1, MAX_ID + 1, 11, 0.0, torch.tensor(0))}
    invalid.update({
        "state_count": rejection(lambda: step(state=replace(chosen, count=True))),
        "state_duplicate_ids": rejection(lambda: step(state=replace(chosen, speakers=(0, 0)))),
        "state_negative_id": rejection(lambda: step(state=replace(chosen, speakers=(0, -1)))),
        "state_large_id": rejection(lambda: step(state=replace(chosen, speakers=(0, MAX_ID + 1)))),
        "state_unbound": rejection(lambda: step(state=replace(chosen, speakers=(0,)))),
        "state_nonfinite": rejection(lambda: step(state=replace(chosen, sums=chosen.sums * float("nan")))),
        "state_shape": rejection(lambda: step(state=replace(chosen, sums=chosen.sums[:1]))),
        "state_dtype": rejection(lambda: step(state=replace(chosen, sums=chosen.sums.double()))),
        "state_bad_support": rejection(lambda: step(state=replace(chosen, support=chosen.support.long()))),
        "state_support_absent": rejection(lambda: step(state=replace(chosen, support=None), observe=True)),
        "feature_nonfinite": rejection(lambda: step(text_features=row["text_features"] * float("inf"))),
        "feature_type": rejection(lambda: step(text_features=[])),
        "feature_shape": rejection(lambda: step(text_features=row["text_features"][:5])),
        "feature_device": rejection(lambda: step(text_features=torch.empty_like(row["text_features"], device="meta"))),
        "availability_dtype": rejection(lambda: step(availability=row["availability"].long())),
        "active_selector": rejection(lambda: step(active_modalities="not-a-selector")),
        "batch_bad_mask": rejection(lambda: interface.scan(**{**inputs, "attention_mask": ~inputs["attention_mask"]})),
        "batch_negative_id": rejection(lambda: interface.dense(**{**inputs, "speaker_ids_int": -torch.ones_like(ids)})),
        "batch_third_id": rejection(lambda: interface.scan(**{**inputs, "speaker_ids_int":
                                                              inputs["speaker_ids_int"].masked_fill(
                                                                  inputs["attention_mask"] &
                                                                  (torch.arange(ids.shape[1], device=ids.device) == 2), 3)})),
        "batch_bad_lengths": rejection(lambda: interface.scan(**{**inputs, "lengths": inputs["lengths"] - 1})),
        "batch_padding_nonzero": rejection(lambda: interface.scan(**{**inputs, FEATURES[0]: inputs[FEATURES[0]] + 1})),
    })
    _require(torch.equal(chosen.sums, saved[0]) and torch.equal(chosen.support, saved[1])
             and (chosen.count, chosen.speakers) == saved[2:], "a rejected call mutated its input state")
    return {"numeric": comparisons, "rejections": invalid, "interleaved_dialogues": 2, "reset": True,
            "supported_numeric_zero": True, "all_missing_advanced": True, "state_immutable": True}


def supervision(inputs, labels):
    model = PTrack(new_model(100).train())
    totals = {}
    for name, available in (("mixed", inputs["availability"]), ("empty_aux", inputs["availability"] & False)):
        values = {**inputs, "availability": available}
        output = model.dense(**values)
        ce, count = masked_cross_entropy(output.logits_ta, labels, output.mask)
        losses, counts = objectives(output, labels, ce)
        t, av = available[..., 2], available[..., :2].all(-1)
        _require(counts == {"hard_ce": count, "text_ce": int(t.sum()), "extra_ce": int(av.sum())},
                 "L0 support denominators differ")
        aux = (("T", "text_ce", "T", t), ("AV", "extra_ce", "AV", av))
        for head, key, encoders, mask in aux:
            loss = losses[key]
            expected = (torch.nn.functional.cross_entropy(output.auxiliary[head][mask], labels[mask])
                        if mask.any() else output.auxiliary[head][mask].sum())
            _require(torch.equal(loss, expected), "auxiliary objective differs from the original mask mean")
            grads = torch.autograd.grad(loss, tuple(model.model.parameters()), retain_graph=True, allow_unused=True)
            for (parameter, _), gradient in zip(model.model.named_parameters(), grads):
                target = parameter.startswith((f"auxiliary_heads.{head}.", *(f"encoders.{m}." for m in encoders)))
                _require((gradient is not None) == target and (mask.any() or gradient is None or not gradient.any()),
                         f"auxiliary gradient routing differs: {parameter}")
        totals[name] = counts
    visible = inputs["attention_mask"][..., None].expand_as(inputs["availability"])
    active = {**inputs, "availability": visible}
    for key in FEATURES:
        active[key] = inputs[key].detach().requires_grad_()
    with torch.random.fork_rng(devices=[]):
        # Train forward remains differentiable. Dropout is seeded and unchanged.
        out = model.dense(**active)
        gradients = torch.autograd.grad(out.logits_ta[0, 4].sum(), [active[k] for k in FEATURES])
    _require(all(not g[0, 5:].any() and not g[1:].any() and g[0, :4].abs().sum() > 0 for g in gradients),
             "future/cross-dialogue gradient is nonzero or lawful history gradient is absent")
    return {"denominators": totals, "auxiliary_routing": True, "future_gradient_max": 0,
            "cross_dialogue_gradient_max": 0, "legal_history_gradient": True}


def _roundtrip(model, directory, seed):
    best = {"model_state_dict": cpu_snapshot(model.state_dict())}
    deployment = cpu_snapshot(model.deployment().state_dict())
    reloaded, identities = [], {}
    for name, payload in (("best", best), ("deployment", deployment)):
        path = directory / f"synthetic_{seed}_{name}.pt"
        stream = path.open("xb")
        try:
            with stream:
                torch.save(payload, stream)
            digest = sha256(path.read_bytes()).hexdigest()
            identities[name] = {"sha256": digest, "bytes": path.stat().st_size,
                                "changed_sha_rejected": rejection(lambda: load_verified(path, "0" * 64))}
            reloaded.append(load_verified(path, digest))
        finally:
            path.unlink()
    return *reloaded, identities


def qualify(directory, device, *, training=False):
    inputs, labels = fixture(device)
    records = {}
    for seed in (100, 42):
        model = new_model(seed).eval()
        best, deployment, files = _roundtrip(model, directory, seed)
        dense, adapter, weight_certificate = certify_weights(seed, best, deployment, device)
        checks, _ = compare_paths(dense, adapter, inputs)
        fixed = fixed_h0(adapter, inputs)
        invalid = {}
        for key, broken in (
                ("missing_extra", {k: v for k, v in deployment.items() if k != "_extra_state"}),
                ("wrong_dtype", {**deployment, "classifier.0.weight": deployment["classifier.0.weight"].double()}),
                ("wrong_value", {**deployment, "classifier.0.bias": deployment["classifier.0.bias"] + 1}),
                ("wrong_seed_or_schema", {**deployment, "_extra_state": new_model(
                    42 if seed == 100 else 2024, deploy=True).get_extra_state()})):
            invalid[key] = rejection(lambda: certify_weights(seed, best, broken, device))
        invalid["training_wrong_schema"] = rejection(lambda: certify_weights(seed, deployment, deployment, device))
        records[str(seed)] = {"weights": weight_certificate, "synthetic_files": files, "refusals": invalid,
                              "native": checks, "fixed_h0": fixed, "domain": causal_and_domain(adapter, inputs)}
        if training:
            records[str(seed)]["training"] = training_identity(seed, inputs, labels)
        main_macs = sum(p.weight.numel() for p in adapter.model.modules() if isinstance(p, torch.nn.Linear))
        _require(sum(p.numel() for p in dense.model.parameters()) == 2326402
                 and sum(p.numel() for p in adapter.model.parameters()) == 2325238 and main_macs == 2322264,
                 "original parameter totals or main affine MACs differ")
        records[str(seed)]["parameters_and_cost"] = {
            "train_parameters": 2326402, "deploy_parameters": 2325238, "main_affine_mac": main_macs,
        }
    expected = {"atol": ATOL, "rtol": RTOL, "schemas": records}
    if training:
        expected["supervision"] = supervision(inputs, labels)
    expected["required_pass"] = all(row["native"]["required_pass"]
                                    and all(not r["outside"] for r in row["fixed_h0"].values())
                                    for row in records.values())
    return expected
