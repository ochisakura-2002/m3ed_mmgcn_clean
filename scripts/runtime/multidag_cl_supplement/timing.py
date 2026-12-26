"""MS: compare two production propagators and time feature-to-output Dev calls.

No loader, feature extraction or transfer is in the measured region. Quantiles
pool B=1 calls with equal repeats per dialogue, within predetermined strata.
"""

from collections import defaultdict
from math import ceil, isfinite
from statistics import median
from time import perf_counter

import torch

from scripts.runtime.multidag_cl_source_mass.model import DyadicMassTrack, MultipartyReadout


LENGTH_CUTS = {"iemocap": (35, 50, 65), "meld": (5, 10, 15)}
MODES = ("shared", "no_tracks", "no_balance")


class _Record:
    """Inspect states immediately before the production readout projections."""

    def allocate(self, own, other, current, masses, h0):
        inputs = super().allocate(own, other, current, masses, h0)
        self.traces.append(dict(own=own, other=other, current=current, masses=masses, pre_readout=inputs))
        return inputs


class _Tracks(_Record, DyadicMassTrack):
    pass


class _Columns(_Record, MultipartyReadout):
    pass


def _compare(model, batch):
    """Use the same node tensor, prefix, residual and shared four projections."""
    core = model.graph_core
    if not isinstance(core, DyadicMassTrack) or len(core.readouts) != 4:
        raise ValueError("expected the four-layer shared dyadic graph")
    captures = []
    hook = core.register_forward_hook(lambda _, args, output: captures.append((args, output)))
    try:
        model(**batch)
    finally:
        hook.remove()
    (args, actual), = captures
    node, adjacency, relations, mask = args
    # DyadicMassTrack validates full strict prefixes and at most two speakers.
    # MultipartyReadout builds its own full prefix on precisely this mask.
    dyad, columns = _Tracks(core), _Columns(core, "mass")
    dyad.traces, columns.traces = [], []
    tracks_out = dyad(node, adjacency, relations, mask)
    sources_out = columns(node, batch["speaker_ids_int"], mask)
    if len(dyad.traces) != 4 or len(columns.traces) != 4:
        raise ValueError("missing layers in graph audit")
    for layer, (left, right) in enumerate(zip(dyad.traces, columns.traces)):
        if not torch.equal(tracks_out[layer], actual[layer]):
            raise ValueError("dyadic capture changed deployment")
        errors = {key + "_max_abs": float((left[key] - right[key]).abs().max()) for key in left}
        errors["post_readout_max_abs"] = float((actual[layer] - sources_out[layer]).abs().max())
        if not all(isfinite(v) and v >= 0 for v in errors.values()):
            raise ValueError("non-finite recurrence residual")
        yield layer + 1, errors


def _band(ds, length):
    lower = 1
    for limit in LENGTH_CUTS[ds]:
        if length <= limit:
            return f"{lower}-{limit}"
        lower = limit + 1
    return f"{lower}+"


def _slice(batch, i, n):
    # Drop batch padding before any warm-up or measurements.
    return {name: (x[i:i+1] if x.ndim == 1 else x[i:i+1, :n]).contiguous()
            for name, x in batch.items()}


def _run(model, inputs, device, warmup, repeats):
    cuda = device.type == "cuda"
    for _ in range(warmup):
        model(**inputs)
    if cuda:
        torch.cuda.synchronize(device)
        base = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    times = []
    for _ in range(repeats):
        start = perf_counter()
        model(**inputs)
        if cuda:
            torch.cuda.synchronize(device)
        times.append((perf_counter() - start) * 1000)
    memory = {}
    if cuda:
        peak = torch.cuda.max_memory_allocated(device)
        memory = dict(peak_allocated_bytes=peak, peak_increment_bytes=peak-base,
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    return times, memory


@torch.inference_mode()
def measure(model, ds, batches, *, warmup=5, repeats=10):
    """Profile one checked deployment on ordered native Dev kwargs dictionaries.

    'proof' is populated only on the unmodified IEMOCAP shared deployment.
    GPU memory in bytes is process-wide. The increment is above the pre-forward
    allocation, excluding resident data and model weights. CPU memory is N/A.
    """
    mode = getattr(model, "ablation", None)
    if (model.training or not getattr(model, "deploy", False) or mode not in MODES or
            ds not in LENGTH_CUTS or model.strength != 0.5):
        raise ValueError("expected a shared or MS control deployment at inference strength")
    if any(type(x) is not int or x < 1 for x in (warmup, repeats)):
        raise ValueError("positive integer warmup and repeats required")
    device = next(model.parameters()).device
    if any(p.dtype != torch.float32 or p.device != device for p in model.parameters()):
        raise ValueError("timing requires a single FP32 device")
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else ""
    meta = dict(device=str(device), device_name=gpu, precision="float32", feature_source="pre_extracted")
    proof = defaultdict(dict)
    results = defaultdict(list)
    dialogues = turns = 0
    for batch in batches:
        if not isinstance(batch, dict) or any(t.device != device for t in batch.values()):
            raise ValueError("pass model kwargs on the deployment device")
        mask = batch["mask" if ds == "meld" else "attention_mask"]
        if ds == "iemocap" and mode == "shared":
            for layer, error in _compare(model, batch):
                for k, x in error.items():
                    proof[layer][k] = max(proof[layer].get(k, 0.0), x)
        lengths = mask.sum(1).tolist()
        for i, n in enumerate(lengths):
            if n < 1:
                raise ValueError("empty dialogue in Dev timing")
            times, mem = _run(model, _slice(batch, i, n), device, warmup, repeats)
            results[_band(ds, n)].append((n, times, mem))
            dialogues += 1
            turns += n
    if not dialogues:
        raise ValueError("empty Dev stream")
    timing = []
    for band, items in results.items():
        times = sorted(t for _, sample, _ in items for t in sample)
        memory = {key: max((mem.get(key) for _, _, mem in items if key in mem), default=None)
                  for key in ("peak_allocated_bytes", "peak_increment_bytes", "peak_reserved_bytes")}
        timing.append(dict(meta, length_band=band, dialogues=len(items), turns=sum(v[0] for v in items),
                           batch_size=1, warmup_per_dialogue=warmup, repeats_per_dialogue=repeats,
                           samples=len(times), timing_scope="forward_only_synchronized_wall_ms",
                           median_ms=median(times), p95_ms=times[ceil(0.95 * len(times))-1],
                           p95_method="nearest_rank", **memory))
    return dict(proof=[dict(meta, layer=i, dialogues=dialogues, turns=turns, **v)
                       for i, v in sorted(proof.items())], timing=timing)
