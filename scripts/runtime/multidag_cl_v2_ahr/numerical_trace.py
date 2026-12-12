"""Diagnostic observations on the original CPU FP32 operators. No parameter mutations."""
from contextlib import contextmanager
from hashlib import sha256

import torch
from scripts.runtime.multidag_cl_chain04.checks import step_rows
from scripts.runtime.multidag_cl_chain04.integration import FEATURES
from torch.nn import functional as F
from .qualification import stats


def fingerprint(t):
    value = t.detach().cpu().contiguous()
    h = sha256(str((tuple(value.shape), value.dtype)).encode())
    h.update(value.numpy().tobytes())
    return h.hexdigest()


@contextmanager
def trace(adapter):
    """Hooks observe actual linear/normalization inputs and outputs including functional GELU."""
    base = adapter.model
    records, handles = {}, []

    def watch(module, name, *, before=False):
        records[name] = []
        def record(_module, args, out):
            records[name].append((args[0] if before else out).detach())
        handles.append(module.register_forward_hook(record))

    try:
        for key, enc in base.encoders.items():
            for name, layer, pre in (
                    ("affine", enc.input_norm, True),
                    ("ln1", enc.input_norm, False), ("down", enc.down, False),
                    ("gelu", enc.up, True), ("up", enc.up, False),
                    ("residual", enc.output_norm, True), ("ln2", enc.output_norm, False),
                    ("masked", enc.factor, True), ("factor", enc.factor, False)):
                watch(layer, key + "." + name, before=pre)
        watch(base.interaction, "products", before=True)
        watch(base.interaction, "q_linear")
        watch(base.classifier[0], "readout_input", before=True)
        watch(base.classifier[3], "B")
        watch(base.classifier[4], "dropout_input", before=True)
        yield records
    finally:
        for handle in handles:
            handle.remove()


def assemble(records, valid, step, paired):
    count = int(valid.sum()) if step else 1
    def select(rows):
        if len(rows) != count:
            raise ValueError("unexpected invocation count")
        return torch.stack(rows) if step else rows[0][valid]
    data = {}
    for name, rows in records.items():
        if name in ("readout_input", "B"):
            for i, role in enumerate(("U", "C") if paired else ("U",)):
                key = role if name == "readout_input" else "B" + role
                data[key] = select(rows[i::2] if paired else rows)
        else:
            data[name] = select(rows)
    data["TA"], data["TV"] = data.pop("products").chunk(2, -1)
    if paired:
        data["difference"] = data.pop("dropout_input")
        if not torch.equal(data["difference"], data["BU"] - data["BC"]):
            raise ValueError("AHR paired hidden difference changed")
    return data


def state_fields(x, slot, tracks, history, coeff, available):
    e = x[:, None, :] * torch.stack((slot == 0, slot == 1), 1)[..., None]
    data = dict(x=x, q=x[:, -64:], E=e, availability=available, slot=slot)
    for j in range(4):
        data[f"M{j+1}"] = tracks[:, :, j, :]
        data[f"H{j+1}"] = history[:, :, j, :]
        data[f"c{j+1}"] = coeff[:, j]
    return data


def batch_fields(obs):
    return state_fields(*(v[obs.valid] for v in (obs.h0, obs.speaker_slot, obs.track_states,
                                                 obs.strict_history, obs.current_coeff, obs.availability)))


def sums_of(obs):
    """Same reference as S00-01. FP64 only measures sums of recorded native FP32 writes."""
    slot = obs.speaker_slot
    initial = obs.h0[..., None, :] * torch.stack((slot == 0, slot == 1), -1)[..., None]
    writes = torch.cat((initial.unsqueeze(3), obs.track_states[:, :, :, :3]), 3)
    return writes.transpose(2, 3).double().cumsum(1)[obs.valid]


def complete(data, logits, sums, t):
    data.update(logits=logits, probabilities=logits.softmax(-1), raw=sums,
                normalized=sums.double()/t[:, None, None, None])
    return data


@torch.inference_mode()
def observe(dense, adapter, inputs):
    """Actual Dense, Scan, Step plus a separately labelled common-x recurrence control."""
    valid = inputs["attention_mask"].bool()
    paired = hasattr(adapter, "candidate")
    positions = valid.nonzero()
    t = positions[:, 1].double()+1
    paths, metadata = {}, {}
    for name, interface in (("dense", dense), ("scan", adapter)):
        with trace(interface) as records:
            out, obs = getattr(interface, name)(**inputs, observe=True)
        data = assemble(records, valid, False, paired)
        data.update({k+".input": inputs[f][valid] for k, f in zip("AVT", FEATURES)})
        data.update(batch_fields(obs))
        if not torch.equal(valid, obs.valid) or torch.count_nonzero(out.logits_ta[~valid]):
            raise ValueError("wrong prefix or padding")
        paths[name] = complete(data, out.logits_ta[valid], sums_of(obs), t)
        metadata[name] = {k: getattr(obs, k)[valid] for k in
                          ("history_speaker_seen", "history_block_available", "speaker_ids_int")}
        if name == "dense":
            reference = obs
            if not torch.equal(out.h_ta[valid], data["U"]):
                raise ValueError("readout hook differs from the original representation")
    restored = adapter.dense(**inputs)
    if not torch.equal(restored.logits_ta[valid], paths["dense"]["logits"]):
        raise ValueError("deploy Dense differs from training Dense")
    turns = step_rows(inputs)
    step_out, controls = [], []
    with trace(adapter) as records:
        for dialogue in turns:
            state = adapter.initial_state(track_support=True)
            for turn in dialogue:
                y, state, obs = adapter.step(state, **turn, observe=True)
                if state.storage_bytes()["sums"] != 12288:
                    raise ValueError("state capacity changed")
                step_out.append((y, state.sums, obs))
    get = lambda key: torch.stack([getattr(r[2], key) for r in step_out])
    metadata["step"] = {k: get(k) for k in metadata["dense"]}
    data = assemble(records, valid, True, paired)
    data.update({k+".input": torch.stack([row[f] for dialog in turns for row in dialog])
                 for k, f in zip("AVT", FEATURES)})
    data.update(state_fields(*(get(k) for k in ("h0", "speaker_slot", "track_states",
                                                 "strict_history", "current_coeff", "availability"))))
    paths["step"] = complete(data, torch.stack([r[0] for r in step_out]), torch.stack([r[1] for r in step_out]), t)
    for name in ("scan", "step"):
        if any(not torch.equal(v, metadata[name][k]) for k, v in metadata["dense"].items()):
            raise ValueError("causal support differs")
        if any(not torch.equal(paths["dense"][k], paths[name][k]) for k in ("slot", "availability")):
            raise ValueError("support or speaker mismatch")
    # Control is never an inference implementation. Inject x only here, after actual Step.
    for b, dialogue in enumerate(turns):
        state = adapter.initial_state()
        for j in range(len(dialogue)):
            slot = int(reference.speaker_slot[b, j])
            row = adapter._step_h0(state, reference.h0[b, j], slot, observe=True)
            controls.append(row)
            state = type(state)(row[1], j+1, tuple(dict.fromkeys(
                turn["speaker_id"] for turn in dialogue[:j+1])))
    y, sums, mixed, hist, coeff = [torch.stack(col) for col in zip(*controls)]
    ctrl = state_fields(paths["dense"]["x"], paths["dense"]["slot"], mixed, hist, coeff,
                        paths["dense"]["availability"])
    paths["fixed_x"] = complete(ctrl, y, sums, t)
    return paths, positions


def compare(paths):
    report = {}
    ref = paths["dense"]
    for name in ("scan", "step", "fixed_x"):
        values = paths[name]
        errors = {k: stats(v, ref[k]) for k, v in values.items()}
        for j in range(4):
            for field in ("raw", "normalized"):
                errors[f"{field}_{j}"] = stats(values[field][:, j], ref[field][:, j])
        report[name] = {"errors": errors, "argmax_flips": int(
            (values["logits"].argmax(-1) != ref["logits"].argmax(-1)).sum())}
    return report


def violations(paths, positions, ids):
    """Emit every failed native normalized element and its writing terms."""
    ref, step, control = (paths[k] for k in ("dense", "step", "fixed_x"))
    x, y = ref["normalized"], step["normalized"]
    bad = (x-y).abs() > 1e-6 + 1e-5*x.abs()
    rows = []
    for i, layer, slot, coord in bad.nonzero().tolist():
        b, t = positions[i].tolist()
        key = "E" if layer == 0 else "M" + str(layer)
        source = "AVTq"[int(coord >= 96)+int(coord >= 160)+int(coord >= 320)]
        vals = [float(d["normalized"][i, layer, slot, coord]) for d in (ref, step, control)]
        writes = []
        for j in range(i-t, i+1):
            writes.append({"t": j-i+t+1, "slot": int(ref["slot"][j]),
                           "x": [float(d["x"][j, coord]) for d in (ref, step)],
                           "write": [float(d[key][j, slot, coord]) for d in (ref, step, control)]})
        rows.append(dict(index=[i, layer, slot, coord], dialogue=ids[b], t=t+1, source=source,
                         dense=vals[0], step=vals[1], fixed_x=vals[2], writes=writes,
                         ratio=abs(vals[0]-vals[1])/(1e-6+1e-5*abs(vals[0]))))
    return rows


@torch.inference_mode()
def isolate(base, paths, positions, ids):
    """Hold each local input at its Dense value. No such injection is used in actual Step."""
    d, s = paths["dense"], paths["step"]
    local, coordinate = {}, []
    for i, key in enumerate("AVT"):
        enc = base.encoders[key]
        field = lambda stage: key+"."+stage
        values = {}
        for stage, prev, op in (
                ("affine", "input", enc.input), ("ln1", "affine", enc.input_norm),
                ("down", "ln1", enc.down), ("gelu", "down", F.gelu),
                ("up", "gelu", enc.up), ("ln2", "residual", enc.output_norm),
                ("factor", "masked", enc.factor)):
            same = torch.stack([op(row) for row in d[field(prev)]])
            values[stage] = stats(same, d[field(stage)])
        native = d[field("affine")]
        high = F.linear(d[field("input")].double(), enc.input.weight.double(), enc.input.bias.double())
        for path in ("dense", "step"):
            delta = paths[path][field("affine")].double()-high
            values[path+"_vs_fp64_affine_rms"] = float(delta.square().mean().sqrt())

        def suffix(affine):
            n = enc.input_norm(affine)
            return enc.output_norm(n + enc.up(F.gelu(enc.down(n))))
        fixed = torch.stack([suffix(row) for row in native]).masked_fill(~d["availability"][:, i:i+1], 0.)
        values["masked_given_dense_affine"] = stats(fixed, d[field("masked")])
        local[key] = values
        for index, channel in ((5, 305), (12, 130), (7, 3)):
            if (index >= len(positions) or not (0, 96, 160)[i] <= channel < (96, 160, 320)[i]):
                continue
            b, t = positions[index].tolist()
            col = channel - (0, 96, 160)[i]
            stages = {}
            for name in ("affine", "ln1", "up", "residual", "ln2", "masked"):
                stages[name] = {k: float(paths[k][field(name)][index, col]) for k in ("dense", "step")}
            stages["masked_given_dense_affine"] = float(fixed[index, col])
            coordinate.append(dict(dialogue=ids[b], t=t+1, flattened=index, modality=key,
                                   x_channel=channel, local_channel=col, stages=stages))
    return {"same_input": local, "coordinates": coordinate}


def common_identity(paths):
    """Row-wise common tensors. Leave AHR-only C/BC/anchor and final predictions out."""
    return {route: {key: fingerprint(v) for key, v in data.items()
                    if key not in {"C", "BC", "difference", "logits", "probabilities", "dropout_input"}}
            for route, data in paths.items()}

