"""The same metadata-only pairing and CPU draws serve preflight and training."""

from collections import Counter
from dataclasses import dataclass

import torch

from scripts.runtime.multidag_cl_group_isolated.protocol import SESSIONS
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity

from .spec import ETA, SEEDS

CLASSES = range(6)


@dataclass(frozen=True)
class Turn:
    uid: str
    label: int
    session: str
    actor: str
    position: int


def generator(name, device="cpu"):
    return torch.Generator(device=device).manual_seed(SEEDS[name])


def _permutation(values, rng):
    return [values[i] for i in torch.randperm(len(values), generator=rng, device="cpu").tolist()]


def construct(turns, rng):
    buckets = {label: {session: [] for session in SESSIONS} for label in CLASSES}
    seen = set()
    for index, turn in enumerate(turns):
        if (not turn.uid or turn.uid in seen or type(turn.label) is not int or turn.label not in CLASSES
                or turn.session not in SESSIONS or turn.actor not in (turn.session + "F", turn.session + "M")):
            raise ValueError("duplicate/invalid utterance, label, Session or actor in Train batch")
        seen.add(turn.uid)
        buckets[turn.label][turn.session].append(index)
    support, pairs = [], [None] * len(turns)
    for label, by_session in buckets.items():
        sizes = {session: len(rows) for session, rows in by_session.items()}
        total = sum(sizes.values())
        largest = max(sizes, key=sizes.__getitem__)
        most = sizes[largest]
        maximum = min(total, 2 * (total - most))
        support.append({"label": label, "sessions": sizes, "valid": total, "maximum": maximum,
                        "no_partner": total if total == most else 0,
                        "capacity_excluded": total - maximum if total != most else 0,
                        "possible_undirected": (total**2 - sum(size**2 for size in sizes.values())) // 2})
        if maximum == 0:
            continue
        if most > total - most:
            by_session[largest] = _permutation(by_session[largest], rng)[:total - most]
        active = [key for key in SESSIONS if by_session[key]]
        bucket_order = _permutation(active, rng)
        within = {key: _permutation(by_session[key], rng) for key in active}
        ring = [i for key in bucket_order for i in within[key]]
        lower = max(len(by_session[key]) for key in active)
        shift = int(torch.randint(lower, len(ring) - lower + 1, (), generator=rng, device="cpu"))
        for k, i in enumerate(ring):
            pairs[i] = ring[(k + shift) % len(ring)]
    edges = [(i, j) for i, j in enumerate(pairs) if j is not None]
    if (len(edges) != sum(row["maximum"] for row in support)
            or {i for i, _ in edges} != {j for _, j in edges}
            or any(turns[i].label != turns[j].label or turns[i].session == turns[j].session for i, j in edges)):
        raise ValueError("pairing violates maximum one-in/one-out cross-Session contract")
    return edges, support


def replay_batch(turns, pair_rng, lambda_rng):
    edges, support = construct(turns, pair_rng)
    weights = (torch.rand((len(edges), 3), generator=lambda_rng, device="cpu", dtype=torch.float32).median(dim=1).values
               if edges else torch.empty(0, device="cpu", dtype=torch.float32))
    edge_ids = [(turns[i].uid, turns[j].uid, weight) for (i, j), weight in zip(edges, weights.tolist())]
    session_pairs = Counter((turns[i].session, turns[j].session) for i, j in edges)
    anchor_support = Counter((turns[i].label, turns[i].session) for i, _ in edges)
    for row in support:
        row["paired"] = {session: anchor_support[row["label"], session] for session in SESSIONS}
    n = len(edges)
    quantiles = (torch.quantile(weights, torch.tensor([0., .05, .5, .95, 1.], device="cpu")).tolist() if n else None)
    report = {"pair_count": n, "maximum_pairs": sum(row["maximum"] for row in support),
              "real_denominator": len(turns), "effective_weight": ETA * n / max(1, len(turns)),
              "coverage": n / len(turns) if turns else None, "support": support,
              "no_partner": sum(row["no_partner"] for row in support),
              "capacity_excluded": sum(row["capacity_excluded"] for row in support),
              "undirected_pairs": len({tuple(sorted(edge)) for edge in edges}),
              "directed_pairs": n, "max_in_degree": int(n > 0), "max_out_degree": int(n > 0),
              "session_pairs": {source: {target: session_pairs[source, target] for target in SESSIONS}
                                for source in SESSIONS},
              "lambda_quantiles_0_05_50_95_100": quantiles,
              "zero_pair_reason": None if n else ("EMPTY" if not turns else
                                  "SINGLE_SESSION" if len({t.session for t in turns}) == 1 else "NO_CLASS_SPANS_SESSIONS"),
              "trajectory_sha256": json_identity(edge_ids)}
    return edges, weights, report
