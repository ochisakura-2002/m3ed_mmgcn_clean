"""MELD only. Replay and diagnose R37, score three rules, then fit three text arms."""
import argparse
from hashlib import sha256
import json
import shutil

import torch
import torch.distributed.nn  # noqa: F401

from scripts.runtime.multidag_cl_r3_screen.evidence import ROOT, durable_json, git_head, inside, require
from scripts.runtime.multidag_cl_r38 import analysis, fusion, protocol, replay, training
from scripts.runtime.multidag_cl_supplement import bundle
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from scripts.workflows.benchmarks.original_dev_stage_b import batch_lock
from scripts.workflows.benchmarks.run_merc_r35 import to_csv


def _gate_audit(probs, labels, stage):
    """Direct paired ablation for each switch, including true positives lost elsewhere."""
    comparisons = (("multi_safe", "multi"),) if stage == "enhanced" else (
        ("dual_rescue", "b_long"), ("local_vote", "b_long"))
    rows = []
    for m, ref in comparisons:
        for seed in sorted({s for _, s in probs}):
            before, after = [probs[name, seed].argmax(1) for name in (ref, m)]
            changed = after != before
            added = changed & (after == fusion.S)
            lost = changed & (before == fusion.S)
            hit = labels == fusion.S
            rows.append(dict(mode=m, reference=ref, seed=seed, switched=int(changed.sum()),
                             corrected=int((changed & (after == labels)).sum()),
                             broken=int((changed & (before == labels)).sum()),
                             surprise_recovered=int((added & hit).sum()),
                             surprise_lost=int((lost & hit).sum()),
                             false_alarms_added=int((added & ~hit).sum()),
                             false_alarms_removed=int((lost & ~hit).sum()),
                             other_correct_lost_to_surprise=int((added & (before == labels)).sum())))
    return rows


def panel(stage, history, data, tiny, trained=None):
    files, overview = {}, []
    for endpoint, suffix in (("best", ""), ("last", "last_")):
        old = replay.probabilities(history, data[4], endpoint)
        scores = fusion.panel(old, endpoint, stage, trained)
        tables = analysis.tables(scores, data[3], data[1], tiny=tiny)
        if stage != "history":
            tables["gate_audit.csv"] = _gate_audit(scores, data[3], stage)
        for name, rows in tables.items():
            files[stage + "_" + suffix + name] = to_csv(rows).decode("utf8")
        surprise = {r["mode"]: r for r in tables["classwise_summary.csv"] if r["class_id"] == fusion.S}
        summaries = {r["mode"]: r for r in tables["summary.csv"]}
        base = summaries["b_long"]["weighted_f1_pct_mean"]
        for mode, row in summaries.items():
            # The two later panels repeat references only in their detailed tables.
            if stage != "history" and mode in fusion.OLD:
                continue
            s = surprise[mode]
            wf = row["weighted_f1_pct_mean"]
            overview.append(dict(stage=stage, endpoint=endpoint, primary=int(
                mode == fusion.PRIMARY and endpoint == "best"), **row, delta_b_long_pp=wf-base,
                delta_b_dual_pp=wf-summaries["b_dual"]["weighted_f1_pct_mean"],
                surprise_recall=s["recall_pct_mean"], surprise_precision=s["precision_pct_mean"],
                surprise_f1=s["f1_pct_mean"], surprise_fp=s["fp_mean"],
                recall_vs_a_pp=s["recall_pct_mean"]-surprise["mix_a"]["recall_pct_mean"]))
            print(f"[R38 {stage}/{endpoint}] {mode} W-F1={wf:.3f} +/- {row['weighted_f1_pct_sd']:.3f}"
                  f" vs B-long={wf-base:+.3f} surprise R={s['recall_pct_mean']:.3f}"
                  f" F1={s['f1_pct_mean']:.3f} FP={s['fp_mean']:.1f}", flush=True)
        if stage == "history":
            for r in tables["surprise_summary.csv"]:
                if r["mode"] == "b_long" and r["reference"] == "mix_a":
                    print(f"[R38 B-long vs A/{endpoint}] surprise / {r['rival']}"
                          f" recovered={r['gain_mean']:.1f} lost={r['loss_mean']:.1f}"
                          f" added FP={r['fp_added_mean']:.1f} removed FP={r['fp_removed_mean']:.1f}", flush=True)
    return dict(files=files, overview=overview)


def pack(target, rec, checks, state, first, final, records):
    cfg = rec["plan"]
    epochs, ledger = [], []
    for (mode, seed), run in records.items():
        meta = dict(dataset="meld", split="Dev", mode=mode, seed=seed, source="r38_single_text")
        epochs.extend(dict(meta, **dict(sorted(row.items())), selected=int(run["selected"] == row["epoch"]))
                      for row in run["history"])
        ledger.append(dict(meta, selected_epoch=run["selected"], train_params=run["parameters"],
                           checkpoint_sha256=run["best_sha256"], peak_reserved=run["peak_reserved"],
                           result_sha256=state["completed"][f"{mode}_{seed}"]))
    counts = dict(synthetic=rec["synthetic"], fits=len(ledger), epochs=len(epochs), seeds=len(cfg["seeds"]),
                  updates=sum(e["steps"] for e in epochs), diagnostic_updates=0, fusion_updates=0,
                  historical_matrices=first["proof"]["r37"]["matrices"], zero_modes=len(fusion.ZERO),
                  enhanced_modes=len(fusion.ADDED))
    require(counts["fits"] == cfg["fits"] and counts["epochs"] == cfg["epochs"]*cfg["fits"]
            and counts["updates"] == cfg["updates"], "R38 budget drift")
    parts = (first["history"], first["zero"], final)
    files = {k:v.encode("utf8") for part in parts for k, v in part["files"].items()}
    stats = [r for part in parts for r in part["overview"]]
    expected = {(stage, m, ep) for stage in cfg["stages"] for m in cfg[stage] for ep in cfg["endpoints"]}
    require(len(stats) == len(expected) and {(r["stage"], r["mode"], r["endpoint"]) for r in stats} == expected
            and sum(r["primary"] for r in stats) == 1, "R38 coverage drift")
    files.update({"overview.csv":to_csv(stats), "epochs.csv":to_csv(epochs), "manifest.csv":to_csv(ledger),
                  "plan.json":bundle.as_json(cfg), "replay.json":bundle.as_json(first["proof"]),
                  "preflight.json":bundle.as_json(checks), "sources.json":bundle.as_json(rec["sources"]),
                  "report.json":bundle.as_json(dict(rec, counts=counts, failures=state["fit_failures"],
                                                    stage_one_sha256=state["first"], exploratory=True))})
    files["readme.txt"] = (
        "Enhanced MELD Train/Dev exploration, Test HOLD. Separate from the original shared model.\n"
        "overview.csv has each mode once per endpoint. Primary: multi_safe best vs b_long best.\n"
        "b_dual is a secondary control. mix_a is the R36 surprise reference. All estimates reuse Dev.\n"
        "history_ diagnoses archived scores. zero_ applies three frozen rules. enhanced_ adds three\n"
        "fresh text branches, swaps, pairs and a joint mixture with and without surprise rescue.\n"
        "Later panels repeat controls in detail. New text arms also pair with long192. See plan.json for rules.\n"
        "Each seed stays separate. Dev-best text epochs use maximum W-F1, minimum CE, earliest.\n"
        "last_ fixes each text branch to its last epoch. Original shared scores never change.\n"
        "Means and sample SD across seeds. Rates in percent, candidate minus reference in pp, CE in nats.\n"
        "surprise.csv rival denotes competing predicted class on misses or true class on false alarms.\n"
        "gate_audit compares switches to their bases. multi_safe also pairs with multi. Error strata are diagnostic only.\n"
        "dialogue_counts are sparse anonymized matrices. bootstrap uses matched dialogue and seed draws.\n"
        "Intervals are descriptive without search correction. Report all modes, even those below control.\n"
        "No texts, per-utterance predictions, private weights or optimizer states are included.\n"
    ).encode()
    files["SHA256SUMS.txt"] = "".join(f"{sha256(v).hexdigest()}  {k}\n" for k,v in sorted(files.items())).encode()
    target.parent.mkdir(parents=True, exist_ok=True)
    return bundle.seal(target, files)


def execute(paths, paths36, paths35, rec, root, data, device, *, preflight=False, pause=False):
    """One writer. A durable, verified stage-one result is required before any fit."""
    cfg, tiny = rec["plan"], rec["synthetic"]
    require(not pause or tiny, "synthetic interruption only")
    man = paths.manifest_root
    ledger = inside(man/"state.json", man)
    receipt = inside(man/"receipt.json", man)
    first = inside(man/"stage_one.json", man)
    proof = inside(man/"preflight.json", man)
    target = inside(paths.analysis_root/"r38_meld.zip", paths.experiment_root)
    binding = sha256(bundle.as_json(rec)).hexdigest()
    if not ledger.exists():
        require(not paths.runs_root.exists() and not target.exists() and not first.exists()
                and not proof.exists(), "R38 output collision without ledger")
        if receipt.exists():
            require(json.loads(receipt.read_bytes()) == rec, "R38 receipt collision")
        else:
            durable_json(receipt, rec)
        state = dict(phase="REPLAY", binding=binding, completed={}, pending=None, failures=[])
        durable_json(ledger, state)
    state = json.loads(ledger.read_bytes())
    require(state["binding"] == binding and rec == json.loads(receipt.read_bytes()),
            "R38 input, runtime or receipt drift")
    if state["phase"] == "ARCHIVED":
        info = bundle.verify(target, state["sha256"])
        sidecar = inside(target.with_suffix(".sha256"), target.parent)
        expected = info["sha256"] + "  " + target.name + "\n"
        if not sidecar.exists():
            with sidecar.open("x", encoding="ascii", newline="") as stream:
                stream.write(expected)
        require(sidecar.read_text(encoding="ascii") == expected, "R38 checksum file differs")
        return info
    require(state["phase"] in ("REPLAY", "FUSED", "READY", "RUNNING", "COMPLETE"), "unknown R38 phase")
    jobs = [(m,s) for m in cfg["modes"] for s in cfg["seeds"]]
    names = [f"{m}_{s}" for m,s in jobs]
    done = state["completed"]
    require(set(done) == set(names[:len(done)]) and
            (state["pending"] is None or (len(done) < len(jobs) and state["pending"] == names[len(done)]))
            and (state["phase"] != "COMPLETE" or len(done) == len(jobs)), "R38 job order drift")
    try:
        print("[R38 1/3] Verify R35/R36 and reproduce R37 before error analysis", flush=True)
        initial, audit = replay.load(paths36, paths35, data, tiny=tiny)
        if state["phase"] == "REPLAY":
            history = panel("history", initial, data, tiny)
            print("[R38 2/3] Score fixed decision rules, no training", flush=True)
            payload = dict(history=history, zero=panel("zero", initial, data, tiny),
                           proof=audit, binding=binding)
            if first.exists():
                require(json.loads(first.read_bytes()) == payload, "R38 interrupted analysis differs")
            else:
                durable_json(first, payload)
            state.update(phase="FUSED", first=sha256_file(first))
            durable_json(ledger, state)
            del history, payload
        require(sha256_file(first) == state["first"], "R38 stage one changed")
        frozen = json.loads(first.read_bytes())
        require(frozen["proof"] == audit and frozen["binding"] == binding, "R38 historical inputs changed")
        print(f"R38_DIAGNOSIS_OK matrices={audit['r37']['matrices']} zero={len(fusion.ZERO)} updates=0", flush=True)
        if state["phase"] == "FUSED":
            require(tiny or shutil.disk_usage(man).free >= 15*(1<<30), "R38 requires 15 GiB free")
            checks = dict(updates=0) if tiny else protocol.smoke(root, data, audit, device)
            durable_json(proof, checks)
            state.update(phase="READY", proof=sha256_file(proof))
            durable_json(ledger, state)
        require(state["proof"] == sha256_file(proof), "R38 preflight changed")
        checks = json.loads(proof.read_bytes())
        print(f"R38_PREFLIGHT_OK phase={state['phase']} completed={len(done)} preflight_updates=0", flush=True)
        if preflight:
            return dict(phase=state["phase"], fits=cfg["fits"], preflight=checks)

        print(f"[R38 3/3] MELD single-text arms {cfg['fits']} fits", flush=True)
        results = {}
        for i, (mode, seed) in enumerate(jobs):
            key = names[i]
            ident = dict(binding=binding, mode=mode, seed=seed, synthetic=tiny)
            folder = inside(paths.runs_root/key, paths.runs_root)
            output = inside(folder/"result.json", folder)
            if key in done:
                require(sha256_file(output) == done[key], "R38 completed result changed")
                results[mode, seed] = training.read(folder, ident, data[3], cfg)
                continue
            require(state["pending"] == key or not folder.exists(), f"unexpected R38 run collision: {key}")
            state.update(phase="RUNNING", pending=key)
            durable_json(ledger, state)
            print(f"[R38 {i+1}/{len(jobs)}] {key}", flush=True)
            slots = inside(paths.runs_root/"rolling", paths.runs_root)
            results[mode, seed] = training.fit(folder, slots, ident, cfg, root, data, device)
            done[key] = sha256_file(output)
            state.update(pending=None)
            durable_json(ledger, state)
            if pause:
                return dict(completed=len(done))
        # Keep the sealed payload byte-stable even if interrupted after the ZIP rename.
        # Later publication attempts are logged separately in state.json.
        if state["phase"] != "COMPLETE":
            state.update(phase="COMPLETE", fit_failures=list(state["failures"]))
            durable_json(ledger, state)
        if not tiny:
            for (mode, seed), result in results.items():
                folder = inside(paths.runs_root/f"{mode}_{seed}", paths.runs_root)
                require(sha256_file(inside(folder/"result.json", folder)) == done[f"{mode}_{seed}"]
                        and sha256_file(inside(folder/"best.pt", folder)) == result["best_sha256"],
                        "R38 result changed before sealing")
            require(replay.load(paths36, paths35, data)[1] == audit, "R38 source replay changed")
            require(protocol.assets._present(root) == set(protocol.assets.HASHES), "R38 input changed")
            require(protocol.source_files() == rec["sources"] and git_head() == rec["head"], "R38 source changed")
        require(sha256_file(first) == state["first"], "R38 stage one changed during training")
        text_panel = panel("enhanced", initial, data, tiny, results)
        info = pack(target, rec, checks, state, frozen, text_panel, results)
        state.update(phase="ARCHIVED", sha256=info["sha256"])
        durable_json(ledger, state)
        return info
    except Exception as exc:
        state["failures"].append(dict(phase=state["phase"], job=state["pending"], error=type(exc).__name__))
        durable_json(ledger, state)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "preflight", "status"))
    parser.add_argument("--candidate-head", required=True)
    args = parser.parse_args()
    protocol.guard(args.candidate_head)
    paths, paths36, paths35 = protocol.paths_for(inside(ROOT/"outputs", ROOT))
    man = paths.manifest_root
    ledger = inside(man/"state.json", man)
    if args.action == "status":
        if not ledger.exists():
            print("R38 has no committed progress yet")
            return
        state = json.loads(ledger.read_bytes())
        print(json.dumps(dict(phase=state["phase"], completed=len(state["completed"]), pending=state["pending"],
                              failures=state["failures"], sha256=state.get("sha256"))))
        return
    man.mkdir(parents=True, exist_ok=True)
    with batch_lock(inside(man/"r38.lock", man)):
        torch.set_num_threads(4)
        torch.cuda.set_per_process_memory_fraction(.8, 0)
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
        rec = protocol.receipt(args.candidate_head)
        root, data = protocol.inputs(paths35)
        info = execute(paths, paths36, paths35, rec, root, data, torch.device("cuda:0"), preflight=args.action == "preflight")
        print(json.dumps(info, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
