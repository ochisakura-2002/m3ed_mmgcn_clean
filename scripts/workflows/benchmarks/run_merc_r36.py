"""Replay MELD R35, finish three zero-update mixtures, then train three paired text controls."""
import argparse
from hashlib import sha256
import json
import shutil

import torch
import torch.distributed.nn  # noqa: F401

from scripts.runtime.multidag_cl_r3_screen.evidence import ROOT, durable_json, git_head, inside, require
from scripts.runtime.multidag_cl_r36 import analysis, protocol, replay, training
from scripts.runtime.multidag_cl_supplement import bundle
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from scripts.workflows.benchmarks.original_dev_stage_b import batch_lock
from scripts.workflows.benchmarks.run_merc_r35 import to_csv


def panel(stage, records, data, tiny):
    """Keep fixed-last sensitivity separate from Dev-selected text scores."""
    files, overview = {}, []
    for key, suffix in (("best", ""), ("last", "last_")):
        chosen = {k:torch.tensor(r[key], dtype=torch.float64) for k, r in records.items()}
        tables = analysis.tables(chosen, data[4], data[3], tiny=tiny, stage=stage)
        for name, rows in tables.items():
            files[stage + "_" + suffix + name] = to_csv(rows).decode("utf8")
        for row in tables["summary.csv"]:
            overview.append(dict(endpoint=key, **row))
            if row["role"] == "candidate":
                print(f"[R36 {stage}/{key}] {row['mode']} Dev W-F1={row['weighted_f1_pct_mean']:.3f}"
                      f" +/- {row['weighted_f1_pct_sd']:.3f} Acc={row['accuracy_pct_mean']:.3f}", flush=True)
    return dict(files=files, overview=overview)


def pack(target, rec, checks, state, fusion, text_panel, records):
    cfg = rec["plan"]
    epochs, ledger = [], []
    for (mode, seed), run in records.items():
        meta = dict(dataset="meld", split="Dev", mode=mode, seed=seed, source="r36_single_text")
        epochs.extend(dict(meta, **dict(sorted(row.items())), selected=int(run["selected"] == row["epoch"])) for row in run["history"])
        ledger.append(dict(meta, selected_epoch=run["selected"], train_params=run["parameters"],
                           checkpoint_sha256=run["best_sha256"], peak_reserved=run["peak_reserved"],
                           result_sha256=state["completed"][f"{mode}_{seed}"]))
    counts = dict(synthetic=rec["synthetic"], fits=len(ledger), epochs=len(epochs), seeds=len(cfg["seeds"]),
                  updates=sum(e["steps"] for e in epochs), r35_replayed_matrices=fusion["proof"]["matrices"],
                  fusion_updates=0, fusion_combinations=2*len(analysis.MIXES)*len(cfg["seeds"]))
    require(counts["fits"] == cfg["fits"] and counts["epochs"] == cfg["epochs"]*cfg["fits"]
            and counts["updates"] == cfg["updates"]
            and counts["fusion_combinations"] == cfg["fusion_combinations_both_endpoints"], "R36 budget drift")
    files = {k:v.encode("utf8") for part in (fusion, text_panel) for k,v in part["files"].items()}
    stats = fusion["overview"] + text_panel["overview"]
    require(len(files) == 36 and len(stats) == 26, "incomplete R36 results")
    files.update({"overview.csv":to_csv(stats), "epochs.csv":to_csv(epochs), "manifest.csv":to_csv(ledger),
                  "plan.json":bundle.as_json(cfg), "r35_replay.json":bundle.as_json(fusion["proof"]),
                  "preflight.json":bundle.as_json(checks), "sources.json":bundle.as_json(rec["sources"]),
                  "report.json":bundle.as_json(dict(rec, counts=counts, failures=state["fit_failures"],
                                                    fusion_sha256=state["fusion"], exploratory=True))})
    files["readme.txt"] = (
        "R36 uses only MELD Train/Dev. Test HOLD. Dev exploration, not an independent evaluation.\n"
        "Start with overview.csv. Each panel repeats R35 controls for comparison. Do not pool them.\n"
        "fusion_ uses saved R35 scores only. mix_a/b/c average probabilities within one seed, in the\n"
        "order current, prefix, focus, shared with integer percentages from plan.json.\n"
        "text_ compares individual RoBERTa-base arms to R35 focus. no_weight uses ordinary CE,\n"
        "recent6 drops same-speaker priority only, long192 raises the token budget only.\n"
        "Best per branch and seed uses maximum Dev W-F1, minimum ordinary CE, earliest epoch.\n"
        "last_ fixes each text branch to its last epoch. Original shared scores never change.\n"
        "Shared is the original archived R19 reference. Attribute enhanced results separately.\n"
        "Metrics are percentages, paired rows subtract reference within seed (pp), CE uses nats.\n"
        "SD is sample SD. loo_min/max omit each seed once. Confusion rows are true classes.\n"
        "Transitions count changes from reference to mode on the same utterances.\n"
        "Only aggregates, provenance and digests leave the host. Checkpoints and scores stay private.\n"
    ).encode()
    files["SHA256SUMS.txt"] = "".join(f"{sha256(v).hexdigest()}  {k}\n" for k,v in sorted(files.items())).encode()
    target.parent.mkdir(parents=True, exist_ok=True)
    return bundle.seal(target, files)


def execute(paths, old, rec, root, data, device, *, preflight=False, pause=False):
    """One writer. A durable, verified stage-one result is required before any fit."""
    cfg, tiny = rec["plan"], rec["synthetic"]
    require(not pause or tiny, "synthetic interruption only")
    man = paths.manifest_root
    ledger = inside(man/"state.json", man)
    receipt = inside(man/"receipt.json", man)
    first = inside(man/"fusion.json", man)
    proof = inside(man/"preflight.json", man)
    target = inside(paths.analysis_root/"r36_meld.zip", paths.experiment_root)
    binding = sha256(bundle.as_json(rec)).hexdigest()
    if not ledger.exists():
        require(not paths.runs_root.exists() and not target.exists() and not first.exists()
                and not proof.exists(), "R36 output collision without ledger")
        if receipt.exists():
            require(json.loads(receipt.read_bytes()) == rec, "R36 receipt collision")
        else:
            durable_json(receipt, rec)
        state = dict(phase="REPLAY", binding=binding, completed={}, pending=None, failures=[])
        durable_json(ledger, state)
    state = json.loads(ledger.read_bytes())
    require(state["binding"] == binding and rec == json.loads(receipt.read_bytes()),
            "R36 input, runtime or receipt drift")
    if state["phase"] == "ARCHIVED":
        info = bundle.verify(target, state["sha256"])
        sidecar = inside(target.with_suffix(".sha256"), target.parent)
        expected = info["sha256"] + "  " + target.name + "\n"
        if not sidecar.exists():
            with sidecar.open("x", encoding="ascii", newline="") as stream:
                stream.write(expected)
        require(sidecar.read_text(encoding="ascii") == expected, "R36 checksum file differs")
        return info
    require(state["phase"] in ("REPLAY", "FUSED", "READY", "RUNNING", "COMPLETE"), "unknown R36 phase")
    jobs = [(m,s) for m in cfg["modes"] for s in cfg["seeds"]]
    names = [f"{m}_{s}" for m,s in jobs]
    done = state["completed"]
    require(set(done) == set(names[:len(done)]) and
            (state["pending"] is None or (len(done) < len(jobs) and state["pending"] == names[len(done)]))
            and (state["phase"] != "COMPLETE" or len(done) == len(jobs)), "R36 job order drift")
    try:
        print("[R36 1/2] Checking saved R35 Dev scores and both endpoint panels", flush=True)
        initial, audit = replay.load(old, data, tiny=tiny)
        if state["phase"] == "REPLAY":
            fusion = dict(panel("fusion", initial, data, tiny), proof=audit, binding=binding)
            if first.exists():
                require(json.loads(first.read_bytes()) == fusion, "R36 interrupted fusion differs")
            else:
                durable_json(first, fusion)
            state.update(phase="FUSED", fusion=sha256_file(first))
            durable_json(ledger, state)
        require(sha256_file(first) == state["fusion"], "R36 fusion file changed")
        fusion = json.loads(first.read_bytes())
        require(fusion["proof"] == audit and fusion["binding"] == binding, "R35 inputs changed after stage one")
        print(f"R36_FUSION_COMPLETE matrices={audit['matrices']} mixtures={len(analysis.MIXES)} updates=0", flush=True)
        if state["phase"] == "FUSED":
            require(tiny or shutil.disk_usage(man).free >= 15*(1<<30), "R36 requires 15 GiB free")
            checks = dict(updates=0) if tiny else protocol.smoke(root, data, audit, device)
            durable_json(proof, checks)
            state.update(phase="READY", proof=sha256_file(proof))
            durable_json(ledger, state)
        require(state["proof"] == sha256_file(proof), "R36 preflight changed")
        checks = json.loads(proof.read_bytes())
        print(f"R36_PREFLIGHT_OK phase={state['phase']} completed={len(done)} updates=0", flush=True)
        if preflight:
            return dict(phase=state["phase"], fits=cfg["fits"], preflight=checks)

        print(f"[R36 2/2] MELD single-text arms {cfg['fits']} fits", flush=True)
        results = {}
        for i, (mode, seed) in enumerate(jobs):
            key = names[i]
            ident = dict(binding=binding, mode=mode, seed=seed, synthetic=tiny)
            folder = inside(paths.runs_root/key, paths.runs_root)
            output = inside(folder/"result.json", folder)
            if key in done:
                require(sha256_file(output) == done[key], "R36 completed result changed")
                results[mode, seed] = training.read(folder, ident, data[3], cfg)
                continue
            require(state["pending"] == key or not folder.exists(), f"unexpected R36 run collision: {key}")
            state.update(phase="RUNNING", pending=key)
            durable_json(ledger, state)
            print(f"[R36 {i+1}/{len(jobs)}] {key}", flush=True)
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
            require(protocol.source_files() == rec["sources"] and git_head() == rec["head"], "R36 source changed")
        require(sha256_file(first) == state["fusion"], "R36 fusion changed during training")
        text_panel = panel("text", {**initial, **results}, data, tiny)
        info = pack(target, rec, checks, state, fusion, text_panel, results)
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
    paths, old = protocol.paths_for(inside(ROOT/"outputs", ROOT))
    man = paths.manifest_root
    ledger = inside(man/"state.json", man)
    if args.action == "status":
        if not ledger.exists():
            print("R36 has no committed progress yet")
            return
        state = json.loads(ledger.read_bytes())
        print(json.dumps(dict(phase=state["phase"], completed=len(state["completed"]), pending=state["pending"],
                              failures=state["failures"], sha256=state.get("sha256"))))
        return
    man.mkdir(parents=True, exist_ok=True)
    with batch_lock(inside(man/"r36.lock", man)):
        torch.set_num_threads(8)
        torch.cuda.set_per_process_memory_fraction(.8, 0)
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
        rec = protocol.receipt(args.candidate_head)
        root, data = protocol.inputs(old)
        info = execute(paths, old, rec, root, data, torch.device("cuda:0"), preflight=args.action == "preflight")
        print(json.dumps(info, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
