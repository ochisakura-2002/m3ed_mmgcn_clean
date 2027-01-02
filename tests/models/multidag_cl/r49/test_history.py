"""Synthetic-only recovery checks for the R49 historical tables."""
import csv
from importlib import import_module
import io
import json
import sys
from zipfile import ZipFile, ZIP_DEFLATED

import pytest


@pytest.fixture
def kit(monkeypatch):
    for name in ("reproduce", "tables", "history_check"):
        mod = import_module("scripts.runtime.multidag_cl_r49." + name)
        monkeypatch.setitem(sys.modules, name, mod)
    return mod


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def plan_for(h):
    refs = []
    for ds in h.LABELS:
        for seed in h.SEEDS:
            for rule, mode in h.MODES.items():
                origin, path = h.job_path(ds, rule, seed)
                digest = h.sha(f"{ds}_{seed}_{rule}".encode())
                refs.append(dict(dataset=ds, seed=str(seed), train_rule=rule, mode=mode, selected_epoch="1",
                                 origin=origin, original_revision=h.V[origin], expected_location=path,
                                 config_sha256=digest, best_pt_sha256=digest, historical_result_id=digest,
                                 digest_source="synthetic", n=str(h.DEV[ds][1]), population_sha256=digest,
                                 historical_prediction_sha256=digest))
    return dict(checkpoints=refs)


def test_missing_and_untrusted_returns_keep_only_pins(kit, tmp_path):
    h = kit
    root, out = tmp_path / "root", tmp_path / "out"
    bad = root / h.ARCHIVES["IEMOCAP"]
    bad.parent.mkdir(parents=True)
    bad.write_bytes(b"untrusted")
    plan = plan_for(h)
    status = h.prepare(out, root, plan)
    assert status == {"IEMOCAP": "invalid_archive", "MELD": "missing_archive"}
    assert not read(out / h.COUNTS) and not read(out / h.STRATA_FILE)
    jobs, inventory = read(out / "jobs.csv"), read(out / "checkpoints.csv")
    assert len(jobs) == len({r["job_id"] for r in jobs}) == 40
    assert len(inventory) == 20
    for ref, panel in zip(plan["checkpoints"], inventory):
        assert all(panel[k] == v for k, v in ref.items())
        assert panel["expected_native_correct"] == panel["expected_native_wf1_pct"] == ""
    with pytest.raises(ValueError, match="output_exists"):
        h.prepare(out, root, plan)


def test_plan_rejects_other_weights_and_split(kit, tmp_path):
    h = kit
    plan = plan_for(h)
    plan["checkpoints"][0]["expected_location"] = "unregistered"
    with pytest.raises(ValueError, match="plan_identity"):
        h.prepare(tmp_path / "out", tmp_path / "missing", plan)
    plan = plan_for(h)
    plan["checkpoints"][0]["best_pt_sha256"] = plan["checkpoints"][1]["best_pt_sha256"]
    with pytest.raises(ValueError, match="duplicate_weights"):
        h.prepare(tmp_path / "out", tmp_path / "missing", plan)


def population():
    """Produce the reference and transition sizes with synthetic binary toggles."""
    changes = 201
    for d in range(20):
        last, sp = {}, 0
        for t in range(49):
            if 1 <= t <= 32 + int(d < 10):
                sp ^= 1
            y = last.get(sp, 0)
            if sp in last and t <= 32 + int(d < 10) and changes:
                changes -= 1
                y ^= 1
            last[sp] = y
            yield dict(dialogue_id=f"i{d+1:04d}", turn=t, speaker_id=sp, true_id=y,
                       visible_T=1, visible_A=1, visible_V=1)


def archive(h, target, plan):
    ds = "IEMOCAP"
    rows = list(population())
    meta = h.describe(ds, rows)
    predictions = [0 for _ in rows]
    result = h.compare(ds, meta, predictions, dict(n=len(rows), expected_native_wf1_pct="0"))
    pin = h.sha(f"{result['correct']}|{result['wf1_pct']:.8f}".encode())
    plan["native_pins"] = {ds: {}}
    manifest, selected, epochs, detail, cells, groups = [], [], [], [], [], []
    for ref in plan["checkpoints"]:
        if ref["dataset"] != ds:
            continue
        seed, rule = int(ref["seed"]), ref["train_rule"]
        plan["native_pins"][ds][f"{seed}_{rule}"] = pin
        ref.update(historical_prediction_sha256=result["prediction_sha256"], population_sha256=meta["identity"])
        base = dict(dataset=ds.lower(), split="Dev", mode=ref["mode"], seed=seed)
        manifest.append(dict(base, version=ref["original_revision"], checkpoint_status="ok",
                             checkpoint_sha256=ref["best_pt_sha256"], config_sha256=ref["config_sha256"],
                             result_sha256=ref["historical_result_id"], selected_epoch=1))
        selected.append(dict(base, n=len(rows), epoch=1, correct=result["correct"], weighted_f1_pct=result["wf1_pct"]))
        for epoch in range(1, 31):
            epochs.append(dict(base, epoch=epoch, is_selected=int(epoch == 1), weighted_f1_pct=result["wf1_pct"],
                               dev_ce=1))
        for rec, refs in zip(rows, meta["refs"]):
            t = refs[int(rule == "M")]
            detail.append(dict(base, **rec, epoch=1, pred_id=0, reference_turn=t, eligible=int(t is not None)))
        cells.extend(h.counts(ds, seed, "historical", rule, rule, meta, predictions))
        if rule == "M":
            groups.extend(h.strata(ds, seed, "historical", "independent", meta, predictions, predictions))
    plan["tables"] = {ds: {h.COUNTS: h.table_digest(cells), h.STRATA_FILE: h.table_digest(groups)}}
    payload = {}
    for name, block in (("manifest", manifest), ("selected", selected), ("epochs", epochs), ("predictions", detail)):
        op = io.StringIO()
        writer = csv.DictWriter(op, list(block[0]))
        writer.writeheader()
        writer.writerows(block)
        payload[name + ".csv"] = op.getvalue().encode()
    payload["SHA256SUMS.txt"] = "".join(f"{h.sha(b)}  {k}\n" for k, b in payload.items()).encode()
    payload["manifest.json"] = json.dumps({k: h.sha(v) for k, v in payload.items()}).encode()
    target.parent.mkdir(parents=True)
    with ZipFile(target, "x", ZIP_DEFLATED) as z:
        for k, data in payload.items():
            z.writestr(k, data)


def test_single_archive_and_digest_isolation(kit, tmp_path, monkeypatch):
    h = kit
    root, out = tmp_path / "root", tmp_path / "out"
    plan = plan_for(h)
    path = root / h.ARCHIVES["IEMOCAP"]
    archive(h, path, plan)
    monkeypatch.setitem(h.HIST, "IEMOCAP", h.sha(path.read_bytes()))
    assert h.prepare(out, root, plan) == {"IEMOCAP": "PASS", "MELD": "missing_archive"}
    for name in (h.COUNTS, h.STRATA_FILE):
        rows = read(out / name)
        assert {r["dataset"] for r in rows} == {"IEMOCAP"}
        assert h.table_digest(rows) == plan["tables"]["IEMOCAP"][name]
    plan["tables"]["IEMOCAP"][h.COUNTS] = "wrong"
    other = tmp_path / "new"
    assert h.prepare(other, root, plan)["IEMOCAP"] == "invalid_archive"
    assert not read(other / h.COUNTS) and not read(other / h.STRATA_FILE)
