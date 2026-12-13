"""Compare the real folded Scan and Step with native AHR training-tree Dense."""
from contextlib import contextmanager
from dataclasses import replace

import torch

from models.experimental.multidag_cl_design007_ecml import readout
from models.experimental.v2_ahr.folded import STATE_BYTES
from models.experimental.v2_ahr.model import current_view
from models.experimental.v2_ahr.online import Session
from scripts.runtime.multidag_cl_chain04.checks import step_rows
from scripts.runtime.multidag_cl_chain04.synthetic import causal_and_domain, rejection

from .numerical_trace import batch_fields, complete, state_fields, sums_of
from .qualification import stats
from .v100 import readout_hooks, readouts, score_paths

PREACT = ("a_U", "a_C")
DIAGNOSTIC = ("U", "C")


@contextmanager
def capture(module, *, native=False):
    rows = []
    def record(_module, _args, out):
        rows.append(out.detach() if native else tuple(t.detach() for t in out))
    handle = module.register_forward_hook(record)
    try:
        yield rows
    finally:
        handle.remove()


def diagnostic_inputs(reference, x, first, c, mixed):
    """Optional certification reconstruction from observed state and native R."""
    relation = reference.model.graph_core.readouts
    full = [readout(r, m, first) for r, m in zip(relation, mixed)]
    return {"U": torch.cat([x, *full], -1), "C": current_view(x, relation, c)}


def folded_fields(folded, data, recorded, logits, diagnostics):
    actual_logits, a_c, a_u, delta, direct = recorded
    if not torch.equal(logits, actual_logits):
        raise ValueError("folded readout trace differs from returned logits")
    absent = ~torch.stack([data[f"H{i}"].ne(0).flatten(1).any(1) for i in range(1, 5)]).any(0)
    anchor = direct + folded.model.readout.output.bias
    if (not torch.equal(a_c[absent], a_u[absent]) or delta[absent].count_nonzero()
            or not torch.equal(logits[absent], anchor[absent])):
        raise ValueError("zero strict history changed the folded preactivation or current anchor")
    return {**data, **diagnostics, "a_C": a_c, "a_U": a_u, "difference": delta,
            "anchor_logits": anchor, "increment": logits - anchor}


@torch.inference_mode()
def observe_folded(reference, folded, inputs):
    valid = inputs["attention_mask"].bool()
    t = valid.nonzero()[:, 1].double() + 1
    with readout_hooks(reference) as hooks, capture(reference.model.classifier[0], native=True) as preact:
        original, dense_obs = reference.dense(**inputs, observe=True)
    dense = {**batch_fields(dense_obs), **readouts(hooks, reference, valid)}
    if len(preact) != 2 or not torch.equal(original.h_ta[valid], dense["U"]):
        raise ValueError("reference did not use native training-tree Dense")
    dense.update(zip(PREACT, (value[valid] for value in preact)))
    dense["increment"] = original.logits_ta[valid] - dense["anchor_logits"]
    paths = {"dense": complete(dense, original.logits_ta[valid], sums_of(dense_obs), t)}

    with capture(folded.model.readout) as scan:
        output, scan_obs = folded.scan(**inputs, observe=True)
    if (len(scan) != 1 or not torch.equal(output.mask, valid) or output.logits_ta[~valid].count_nonzero()
            or not torch.equal(output.prob_ta[~valid], torch.full_like(output.prob_ta[~valid], 1 / 6))):
        raise ValueError("folded Scan mask, padding or call count differs")
    scan_diagnostics = diagnostic_inputs(reference, scan_obs.h0, scan_obs.speaker_slot == 0,
                                         scan_obs.current_coeff, scan_obs.track_states.unbind(-2))
    data = folded_fields(folded, batch_fields(scan_obs), tuple(v[valid] for v in scan[0]),
                         output.logits_ta[valid], {k: v[valid] for k, v in scan_diagnostics.items()})
    paths["scan"] = complete(data, output.logits_ta[valid], sums_of(scan_obs), t)
    if not torch.equal(paths["scan"]["probabilities"], output.prob_ta[valid]):
        raise ValueError("folded Scan probability trace differs")

    stepped = []
    with capture(folded.model.readout) as step:
        for turns in step_rows(inputs):
            state = folded.initial_state(track_support=True)
            for inputs_one_turn in turns:
                logits, state, view = folded.step(state, **inputs_one_turn, observe=True)
                if state.storage_bytes()["sums"] != STATE_BYTES:
                    raise ValueError("folded state capacity differs")
                stepped.append((logits, state.sums, view))
    if len(step) != len(stepped):
        raise ValueError("folded Step readout call count differs")
    def get(name):
        return torch.stack([getattr(row[2], name) for row in stepped])
    fields = state_fields(*(get(k) for k in ("h0", "speaker_slot", "track_states", "strict_history",
                                            "current_coeff", "availability")))
    logits = torch.stack([row[0] for row in stepped])
    reconstructions = [diagnostic_inputs(reference, view.h0, view.speaker_slot == 0, view.current_coeff,
                                         view.track_states.unbind(-2)) for _, _, view in stepped]
    diagnostics = {k: torch.stack([row[k] for row in reconstructions]) for k in DIAGNOSTIC}
    data = folded_fields(folded, fields, tuple(torch.stack(x) for x in zip(*step)), logits, diagnostics)
    paths["step"] = complete(data, logits, torch.stack([row[1] for row in stepped]), t)
    for name in ("history_speaker_seen", "history_block_available", "speaker_ids_int"):
        wanted = getattr(dense_obs, name)[valid]
        if not (torch.equal(wanted, getattr(scan_obs, name)[valid]) and torch.equal(wanted, get(name))):
            raise ValueError("folded causal support differs")
    for key in ("slot", "availability"):
        if any(not torch.equal(paths[name][key], dense[key]) for name in ("scan", "step")):
            raise ValueError("folded speaker slots or modality availability differ")
    return paths


def score_folded(paths):
    scores = score_paths(paths, routes=("scan", "step"), extra_required=PREACT)
    for row in scores.values():
        row["diagnostic_errors"] = {key: row["errors"].pop(key) for key in DIAGNOSTIC}
    return scores


def folded_domain(interface, inputs):
    result = causal_and_domain(interface, inputs)
    session = Session.start(interface, "stream_a")
    turn = {**step_rows(inputs)[0][0], "availability": interface.weight.new_ones(3, dtype=torch.bool)}
    auth = {"stream_id": "stream_a", "model_hash": session.model_hash, "sequence": 0}
    logits, advanced = session.advance(interface, **auth, **turn)
    result["rejections"].update(
        wrong_stream=rejection(lambda: session.advance(interface, **{**auth, "stream_id": "stream_b"}, **turn)),
        wrong_deployment=rejection(lambda: session.advance(interface, **{**auth, "model_hash": "wrong"}, **turn)),
        repeated_sequence=rejection(lambda: advanced.advance(interface, **auth, **turn)))
    late = replace(interface.initial_state(track_support=True), count=17, speakers=(turn["speaker_id"],))
    with torch.inference_mode(), capture(interface.model.readout) as records:
        late_logits, _, obs = interface.step(late, **turn, observe=True)
        _, a_c, a_u, delta, _ = records[0]
        if (obs.strict_history.count_nonzero() or not torch.equal(a_c, a_u) or delta.count_nonzero()
                or not torch.equal(logits, late_logits)):
            raise ValueError("folded zero-history identity differed at a later legal turn")
    return {**result, "zero_history_later_turn": True, "session_binding": True}
