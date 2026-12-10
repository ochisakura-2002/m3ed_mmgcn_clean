from collections import Counter
import csv
from dataclasses import replace
from functools import lru_cache
from itertools import product
from pathlib import Path
from uuid import uuid4

import pytest
import torch

from datasets.iemocap.tav_full_audit_dataset import MANIFEST_FIELDS
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity
from scripts.runtime.multidag_cl_v2_r02_cs.coverage import manifest_turns, replay
from scripts.runtime.multidag_cl_v2_r02_cs.pairing import Turn, construct, generator, replay_batch


def turns(sizes, label=0):
    return [Turn(f"{s}:{i}", label, f"Ses0{s}", f"Ses0{s}F", i) for s, n in enumerate(sizes, 1) for i in range(n)]


def independent_assignment(rows):
    # An unmatched vertex has a private self assignment. A bijection with
    # cross-Session edges everywhere else is equivalent to vertex-disjoint cycles.
    @lru_cache(None)
    def maximum(i, used):
        if i == len(rows):
            return 0
        return max((int(i != j) + maximum(i + 1, used | 1 << j)
                    for j, row in enumerate(rows) if not (used & 1 << j)
                    and (i == j or rows[i].session != row.session)), default=-len(rows))
    return maximum(0, 0)


def test_exhaustive_small_buckets():
    stream = generator("pairing")
    for sizes in product(range(3), repeat=4):
        rows = turns(sizes)
        edges, support = construct(rows, stream)
        assert len(edges) == support[0]["maximum"] == independent_assignment(rows)
        assert Counter(i for i, _ in edges) == Counter(j for _, j in edges)
        assert len(set(i for i, _ in edges)) == len(edges)
        assert all(rows[i].session != rows[j].session for i, j in edges)
        assert [i for i, _ in edges] == sorted(i for i, _ in edges)
        assert all(not row["valid"] for row in support[1:])


def test_majority_trim_tied_buckets_and_rare_class_replay():
    rows = turns([11, 1, 0, 0]) + [replace(r, uid=f"rare-{r.uid}") for r in turns([2, 2, 1, 1], 5)]
    first, weights, evidence = replay_batch(rows, generator("pairing"), generator("lambda"))
    second, repeated, same = replay_batch(rows, generator("pairing"), generator("lambda"))
    assert first == second and evidence == same and torch.equal(weights, repeated)
    expected = torch.rand((8, 3), generator=generator("lambda")).median(1).values
    torch.testing.assert_close(weights, expected, atol=0, rtol=0)
    assert evidence["pair_count"] == 8 and len(rows) == evidence["real_denominator"] == 18
    assert evidence["capacity_excluded"] == 10 and evidence["no_partner"] == 0
    assert tuple(reversed(first[0])) == first[1]
    assert evidence["effective_weight"] == pytest.approx(.2 * 8 / 18)


@pytest.mark.parametrize("sizes", [[0, 0, 0, 0], [5, 0, 0, 0]])
def test_zero_pair_does_not_draw(sizes):
    pair, mix = generator("pairing"), generator("lambda")
    before = [g.get_state() for g in (pair, mix)]
    edges, weights, report = replay_batch(turns(sizes), pair, mix)
    assert not edges and len(weights) == 0 and report["pair_count"] == 0
    assert all(torch.equal(g.get_state(), old) for g, old in zip((pair, mix), before))


@pytest.mark.parametrize("change", [{"label": -100}, {"label": 6}, {"session": "Ses05"}, {"actor": "Ses02F"}, {"uid": "1:1"}])
def test_rejects_invalid_valid_turn(change):
    rows = turns([2, 1])
    rows[0] = replace(rows[0], **change)
    with pytest.raises(ValueError, match="Train batch"):
        construct(rows, generator("pairing"))


def test_manifest_uses_utterance_actor_and_orders_turns():
    path = Path("tmp/r2_implementation_002/test_cases") / f"manifest-{uuid4().hex}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    base = {"dialogue_id": "Ses01F_impro01", "split": "train", "asset_dialogue_id": "d0", "audio_sha256": "fixture"}
    rows = [{**base, "utterance_id": "Ses01F_impro01_M003", "asset_row_index": 0, "speaker": "M",
             "canonical_dialogue_order": 3, "benchmark_label": "hap", "benchmark_label_id": 0},
            {**base, "utterance_id": "Ses01F_impro01_F002", "asset_row_index": 1, "speaker": "F",
             "canonical_dialogue_order": 2, "benchmark_label": "sad", "benchmark_label_id": 1},
            {"split": "dev", "benchmark_label_id": "never-parse"}]
    for split in ("dev", "test"):
        rows[-1]["split"] = split
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        if split == "dev":
            result = manifest_turns(path)[base["dialogue_id"]]
            assert [r.actor for r in result] == ["Ses01F", "Ses01M"]
            assert [r.position for r in result] == [2, 3]
        else:
            with pytest.raises(ValueError, match="Train/Dev-only"):
                manifest_turns(path)


def _tape(dialogues, ids, epochs):
    batches = []
    for start in range(0, len(ids), 16):
        chunk = ids[start:start + 16]
        ordered = [(did, [turn.uid for turn in dialogues[did]]) for did in chunk]
        batches.append({"dialogue_ids": chunk, "valid_targets": sum(len(ids) for _, ids in ordered),
                        "sha256": json_identity(ordered)})
    return {str(e): [dict(b) for b in batches] for e in range(1, epochs + 1)}


def test_replay_full_budget_real_schema_pass_and_below_target():
    dialogues = {}
    for i in range(100):
        session = f"Ses0{i % 4 + 1}"
        labels = [j % 6 for j in range(48 + (i < 30))]
        dialogues[str(i)] = [Turn(f"{i}:{t}", label, session, session + "FM"[t % 2], t)
                             for t, label in enumerate(labels)]
    formal_fixture = _tape(dialogues, list(dialogues), 30)
    report = replay(dialogues, formal_fixture, formal=True)
    assert report["status"] == "PASS" and all(report["gates"].values())
    assert len(report["batches"]) == 210 and len(report["short_tail_batches"]) == 30
    assert report["overall"]["valid"] == 144900 and report["overall"]["coverage"] == 1
    assert all(r["valid"] == r["anchor"] == r["partner"] == 30 for r in report["exposure"].values())
    assert report["pair_reuse"]["directed_exposures"] == 144900
    assert sum(row["pair_count"] for row in report["batches"]) == report["overall"]["paired"]
    under = replay(dialogues, _tape(dialogues, sorted(dialogues, key=lambda did: int(did) % 4), 30), formal=True)
    assert under["status"] == "BELOW_TARGET" and under["zero_pair_batches"]
    formal_fixture["2"][0]["sha256"] = "wrong"
    with pytest.raises(ValueError, match="utterance identities"):
        replay(dialogues, formal_fixture, formal=True)
