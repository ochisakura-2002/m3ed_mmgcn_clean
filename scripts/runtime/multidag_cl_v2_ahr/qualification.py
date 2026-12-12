"""Synthetic instruments. No serialized model or dataset inputs."""
from math import ceil

import torch
from torch.nn import functional as F

from models.experimental.v2_ahr.model import make_model, current_view, paired_readout
from models.experimental.v2_ahr.online import AHROnline
from models.experimental.multidag_cl_design007_ecml import coefficients, readout
from scripts.runtime.multidag_cl_chain04.checks import difference, step_rows, compare_paths
from scripts.runtime.multidag_cl_chain04.synthetic import fixture, causal_and_domain


def resources():
    encoder, product, graphs = 466624, 8192, 4 * 384 * 768
    main = 2 * (300 * 1920 + 300 * 300) + 6 * 300 + 6 * 384
    return {"training": 2327542 + 390 + 774, "deploy": 2327542,
            "mac": encoder + product + graphs + 4 * 384**2 + main, "state_bytes": 4 * 2 * 384 * 4,
            "folded_params": 2327542 - graphs - 300 * 1920 + 9 * 300 * 384,
            "folded_mac": encoder + product + 13 * 300 * 384 + 180000 + 1800 + 2304,
            "folded_schema": "ahr_folded_math_only_v1", "deployment_certified": False}


def latency_ratios(pairs, *, n=12800):
    def p95(samples):
        if len(samples) != n or not all(0 < s < float("inf") for s in samples):
            raise ValueError("invalid matched timing series")
        return sorted(samples)[ceil(.95 * n) - 1]
    if [order for order, _, _ in pairs] != ["AB", "BA", "AB"]:
        raise ValueError("wrong order")
    ratios = [p95(ahr) / p95(v1) for _, v1, ahr in pairs]
    return ratios, all(r <= 1.25 for r in ratios)


def matched_resources(records):
    """Consume CHAIN04 timing records only. No device access or inference here."""
    pairs = []
    for order, first, second in records:
        def series(item):
            row = item["step_L128"]
            if (item["warmup"] != 20 or item["repeats"] != 100
                    or row["persistent_state"]["sums"] != 12288
                    or len(row["turn_seconds"]) != 100 or any(len(r) != 128 for r in row["turn_seconds"])
                    or not 0 < row["peak_allocated_bytes"] <= row["peak_reserved_bytes"]):
                raise ValueError("incomplete CHAIN04 timing record")
            return [v for repeat in row["turn_seconds"] for v in repeat]
        a, b = series(first), series(second)
        pairs.append((order, a, b) if order == "AB" else (order, b, a))
    return latency_ratios(pairs)


def full_batch_probe():
    """CPU shape rehearsal. Do not assign CUDA headroom from this probe."""
    from scripts.runtime.multidag_cl_deep_integrated_003.runtime import objectives
    from scripts.runtime.multidag_cl_ta_v0.training import masked_cross_entropy
    m = make_model("AHR")
    batch, labels = fixture("cpu", lengths=(128,) * 16)
    batch["availability"].fill_(True)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(100)
        out = m(**batch)
        ce, _ = masked_cross_entropy(out.logits_ta, labels, out.mask)
        losses, counts = objectives(out, labels, ce)
        losses["objective"].backward()
    ok = all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    if not ok or set(counts.values()) != {2048}:
        raise ValueError("B16 probe failed")
    return {"device": "cpu", "shape": [16, 128], "gradient_finite": True, "updates": 0,
            "denominators": counts, "cuda_headroom": "REMOTE_REQUIRED"}


def stats(value, reference):
    result = difference(value, reference)
    e = (value.double() - reference.double()).abs()
    bad = (e > (1e-6 + 1e-5 * reference.double().abs())).nonzero()
    q = torch.quantile(e, e.new_tensor([.5, .95, .99]))
    return dict(result, outside_fraction=result["outside"] / e.numel(),
                p50=q[0].item(), p95=q[1].item(), p99=q[2].item(),
                first=bad[0].tolist() if len(bad) else None)


@torch.inference_mode()
def math64():
    """Independent lower triangular matrix powers and algebraic fold. No FP32 deploy artifact."""
    m = make_model("AHR").double().eval()
    g = torch.Generator().manual_seed(317)
    results = {}
    for n in (1, 2, 3, 17, 128, 384):
        x = torch.randn(n, 384, generator=g, dtype=torch.float64)
        eye = torch.eye(n, dtype=x.dtype)
        k = torch.ones_like(eye).tril() / torch.arange(1, n + 1)[:, None]
        slot = torch.arange(n) % 2
        same = (slot[:, None] == slot).double()
        diag = torch.cat(tuple(coefficients(torch.ones(1, n, dtype=torch.bool), x.dtype)), -1)[0]
        c = current_view(x, m.base.graph_core.readouts, diag)
        full, history = [x], [torch.zeros_like(x)]
        w1, b1 = m.classifier[0].weight, m.classifier[0].bias
        blocks = w1.split(384, -1)
        ac, ah = F.linear(x, blocks[0], b1), 0
        power = eye
        for j, layer in enumerate(m.base.graph_core.readouts):
            power = k @ power + .1 * eye
            torch.testing.assert_close(power.diagonal(), diag[:, j], atol=1e-14, rtol=0)
            s, o = (power.tril(-1) * same) @ x, (power * (1 - same)) @ x
            full.append(layer(torch.cat(((power * same) @ x, o), -1)))
            history.append(layer(torch.cat((s, o), -1)))
            ds, do = (blocks[j + 1] @ layer.weight).chunk(2, -1)
            ac = ac + diag[:, j:j+1] * F.linear(x, ds)
            ah = ah + F.linear(s, ds) + F.linear(o, do)
        full = torch.cat(full, -1)
        z = paired_readout(m.classifier, m.anchor, x, full, c, m.mode)
        tail = lambda a: m.classifier[2](a.relu()).relu()
        folded = m.anchor(x) + m.classifier[5](tail(ac + ah) - tail(ac))
        results[str(n)] = dict(decomposition=float((full - c - torch.cat(history, -1)).abs().max()),
                               folded_logits=float((folded - z).abs().max()))
    return results


@torch.inference_mode()
def zero_history():
    values, _ = fixture("cpu", lengths=(1, 2, 3, 17, 128, 384))
    lengths = values["lengths"]
    index = (torch.arange(len(lengths)), lengths - 1)
    values["availability"].zero_()
    values["availability"][index] = True
    for key in ("audio_features", "text_features", "visual_features"):
        values[key][index] = values[key][0, 0].clone()
    rows = {}
    for dtype in ("fp32", "fp64"):
        m = make_model("AHR").eval()
        x = m(**values).layer_states[0]
        if dtype == "fp64":
            m, x = m.double(), x.double()
        mask = values["attention_mask"]
        from models.common.causal_graph.graph_builders import build_causal_utterance_adjacency
        adj = build_causal_utterance_adjacency(mask, lengths, window_past=None, self_loop=False)
        rel = m.base.relation_builder.build(values["speaker_ids_int"], mask)
        if dtype == "fp32":
            u = torch.cat((x, *m.base.graph_core(x, adj, rel, mask)), -1)
        else:
            first = mask & rel.same_speaker[:, 0, :]
            initial = x[..., None, :] * torch.stack((first, mask & ~first), -1)[..., None]
            mixed, blocks = initial, [x]
            position = torch.arange(1, x.size(1) + 1, dtype=x.dtype)[None, :, None, None]
            for layer in m.base.graph_core.readouts:
                mixed = (mixed.cumsum(1) / position + .1 * initial) * mask[..., None, None]
                blocks.append(readout(layer, mixed, first))
            u = torch.cat(blocks, -1)
        _, d = m.readout(x, u, torch.cat(tuple(coefficients(mask, x.dtype)), -1), observe=True)
        selected = {key: v[index] for key, v in d.items()}
        if dtype == "fp32":
            torch.testing.assert_close(selected["logits"], m(**values).logits_ta[index], atol=0, rtol=0)
        rows[dtype] = {str(n): {
            "x_vs_first": float((x[index][i] - x[index][0]).abs().max()),
            "U-C": float((selected["U"][i] - selected["C"][i]).abs().max()),
            "BU-BC": float(selected["difference"][i].abs().max()),
            "z-anchor": float((selected["logits"][i] - selected["anchor_logits"][i]).abs().max()),
            "z-vs-first": float((selected["logits"][i] - selected["logits"][0]).abs().max())}
            for i, n in enumerate(lengths.tolist())}
    return rows


@torch.inference_mode()
def state_stress(n=2048):
    # Read the actual Step implementation using controlled h0. Independent FP64 direct recurrence.
    a = AHROnline(make_model("AHR", deploy=True).eval())
    state = a.initial_state()
    ref = state.sums.double()
    gen = torch.Generator().manual_seed(113)
    raw, target = [], []
    for t in range(1, n + 1):
        x = torch.randn(384, generator=gen)
        slot = (t - 1) % 2
        z, sums = a._step_h0(state, x, slot)
        if not torch.isfinite(z).all():
            raise ValueError("nonfinite Step")
        state = type(state)(sums, t, (0,) if t == 1 else (0, 1))
        start = torch.zeros_like(ref[0])
        start[slot] = x.double()
        levels = [start]
        for level in range(3):
            levels.append((ref[level] + levels[-1]) / t + .1 * start)
        ref = ref + torch.stack(levels)
        raw.append(sums)
        target.append(ref)
    x, y = torch.stack(raw).double(), torch.stack(target)
    t = torch.arange(1, n + 1, dtype=x.dtype)[:, None, None]
    return {str(i): {"raw": stats(x[:, i], y[:, i]), "normalized": stats(x[:, i] / t, y[:, i] / t)}
            for i in range(4)}


@torch.inference_mode()
def online_report(lengths):
    m = make_model("AHR").eval()
    d, a = AHROnline(m), AHROnline(m.deployment())
    inputs, _ = fixture("cpu", lengths=lengths)
    checks, _ = compare_paths(d, a, inputs)
    out = m(**inputs, collect_mechanism=True)
    _, e = d.dense(**inputs, observe=True)
    scan, v = a.scan(**inputs, observe=True)
    valid = e.valid

    def tensors(observation, details, logits):
        values = dict(details, x=observation.h0, U_graph=details["U"][..., 384:],
                      C_graph=details["C"][..., 384:], logits=logits, probability=logits.softmax(-1),
                      increment=logits - details["anchor_logits"])
        for layer in range(4):
            for name, tensor in (("H", observation.strict_history), ("M", observation.track_states)):
                values[name + str(layer + 1)] = tensor[..., layer, :]
            values["c" + str(layer + 1)] = observation.current_coeff[..., layer]
        return values

    ref = tensors(e, out.readout_components, out.logits_ta)
    sv = tensors(v, a.details(v), scan.logits_ta)
    st = {key: torch.zeros_like(val) for key, val in ref.items()}
    for b, dialogue in enumerate(step_rows(inputs)):
        state = a.initial_state(track_support=True)
        for t, turn in enumerate(dialogue):
            logits, state, obs = a.step(state, **turn, observe=True)
            got = a.details(obs)
            if not torch.equal(got["logits"], logits):
                raise ValueError("Step readout re-observation differs")
            for key, val in tensors(obs, got, logits).items():
                st[key][b, t] = val
    paths = {name: {k: stats(val[k][valid], ref[k][valid]) for k in ref}
             for name, val in (("scan", sv), ("step", st))}
    return {"lengths": lengths, "native": checks, "diagnostics": paths,
            "output_pass": checks["required_pass"] and all(not p["probability"]["outside"] for p in paths.values())}


def report():
    m = make_model("AHR", deploy=True).eval()
    return {"math64": math64(), "zero_history": zero_history(), "resources": resources(),
            "full_batch": full_batch_probe(),
            "domain": causal_and_domain(AHROnline(m), fixture("cpu")[0]),
            "online": [online_report(ns) for ns in ((1,), (1, 2, 3), (128, 13, 6), (384, 128, 17))],
            "state_2048": state_stress()}
