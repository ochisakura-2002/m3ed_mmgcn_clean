"""Train and report an enhanced MELD system separately from the R42 paper controls."""
import argparse
import csv
from hashlib import sha256
from importlib.metadata import version
import io
import json
import shutil
import sys

import torch
import torch.distributed.nn  # noqa: F401

from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD
from scripts.runtime.multidag_cl_r3_screen.evidence import (
    ROOT, candidate_source_binding, durable_json, git_head, inside, require,
)
from scripts.runtime.multidag_cl_r35 import analysis, assets, text, training
from scripts.runtime.multidag_cl_r42.protocol import guard
from scripts.runtime.multidag_cl_supplement import bundle
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from scripts.workflows.benchmarks.original_dev_stage_b import batch_lock
from utils.output_paths import resolve_output_paths

CONFIG = "configs/multidag_cl/r35/plan.json"
ENTRY = "scripts/workflows/benchmarks/text_r35.sh"
RUNNER = "scripts/workflows/benchmarks/run_merc_r35.py"
PLAN_SHA = "9fbf6e7b74bd94f7053bb359e1177688c845879ef938f4d4b9063ae266ce9bae"


def recipe():
    require(sha256_file(ROOT/CONFIG) == PLAN_SHA, "R35 plan changed")
    p = json.loads((ROOT/CONFIG).read_bytes())
    require(p["test"] == "HOLD" and p["modes"] == list(text.MODES) == list(analysis.TEXT)
            and p["seeds"] == list(assets.SEEDS) and p["primary"] == analysis.MAIN
            and (p["epochs"], p["batch"], p["micro"], p["encoder_lr"], p["head_lr"], p["warmup"]) ==
            (text.EPOCHS, text.EFFECTIVE_BATCH, text.MICRO_BATCH, text.LR, text.HEAD_LR, text.WARMUP)
            and p["updates"] == p["epochs"]*p["fits"]*p["updates_per_epoch"], "R35 registration drift")
    return p


def paths_for(head):
    guard(head)
    base = inside(ROOT/"outputs", ROOT)
    paths = resolve_output_paths(output_base=base, experiment_date="20261231",
                                 experiment_group="merc_r35", batch_id="r35_meld")
    for p in (paths.runs_root, paths.manifest_root, paths.analysis_root):
        inside(p, base)
    return paths


def source_files():
    names = [CONFIG, ENTRY, RUNNER, "scripts/workflows/benchmarks/r42_r35.sh"]
    names.extend("scripts/runtime/multidag_cl_r35/"+n+".py" for n in ("analysis", "assets", "text", "training"))
    names.extend(["scripts/runtime/multidag_cl_r42/protocol.py", "scripts/runtime/multidag_cl_supplement/bundle.py",
                  "scripts/runtime/multidag_cl_paper_validation/training.py"])
    return {name:sha256_file(inside(ROOT/name, ROOT)) for name in sorted(names)}


def token_digest(batch):
    return sha256(b"".join(batch[k].numpy().tobytes() for k in ("input_ids", "attention_mask"))).hexdigest()


def prepare(paths, head):
    require(version("transformers") == "4.49.0", "use the R35 launcher to provision the isolated text runtime")
    files = source_files()
    require(head == git_head() and candidate_source_binding(head, files)["candidate_verified"], "unbound R35 code")
    plan = recipe()
    root = assets.stage(ROOT.parent, inside(paths.experiment_root/"private", paths.experiment_root))
    data = assets.load(root)
    env = dict(python=sys.version.split()[0], torch=str(torch.__version__), cuda=torch.version.cuda,
               packages={p:version(p) for p in ("transformers","tokenizers","safetensors","huggingface-hub")},
               gpu=torch.cuda.get_device_name(0), threads=torch.get_num_threads(),
               deterministic=torch.are_deterministic_algorithms_enabled())
    rec = dict(schema=plan["schema"], plan=plan, assets=assets.HASHES, environment=env, sources=files,
               head=head, synthetic=False, hold=HOLD)
    return rec, root, data


def smoke(root, data, device):
    tr, dv, yt, yd, shared = data
    tokenizer, model, _ = text.build(root/"roberta", 42, device)
    params = sum(p.numel() for p in model.parameters())
    require(params == 124651015 and len(tr) == len(yt) == 9989 and len(dv) == len(yd) == 1109,
            "R35 parameter or input count mismatch")
    ids = {}
    for mode in text.MODES:
        ids[mode] = [token_digest(text.encode(tokenizer, rows, mode)) for rows in (tr, dv)]
    # The probe uses dummy tokens and synthetic labels only. No optimizer update.
    model.train()
    fake = torch.full((text.MICRO_BATCH, text.MAX_TOKENS), 42, dtype=torch.long, device=device)
    loss = model(input_ids=fake, attention_mask=torch.ones_like(fake), labels=torch.arange(len(fake), device=device)).loss
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    require(torch.isfinite(loss), "non-finite R35 probe")
    shared_metrics = {str(s): training.endpoint(z, yd) for s,z in shared.items()}
    require(abs(sum(v["weighted_f1_pct"] for v in shared_metrics.values())/5-55.618317241266546) < 1e-9,
            "R19 shared reference changed")
    return dict(parameters=params, token_digests=ids, historical=shared_metrics, backward=1, updates=0)


def to_csv(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf8")


def pack(target, rec, checks, state, records, data):
    cfg = rec["plan"]
    _, _, _, labels, ref = data
    seeds = cfg["seeds"]
    tiny = rec["synthetic"]
    files = {}
    for key in ("best", "last"):
        chosen = {k:torch.tensor(v[key], dtype=torch.float64) for k,v in records.items()}
        tables = analysis.tables(chosen, ref, labels, tiny=tiny)
        prefix = "" if key == "best" else "last_"
        for name, rows in tables.items():
            files[prefix+name] = to_csv(rows)
        if key == "best":
            primary = next(r for r in tables["summary.csv"] if r["primary"])
    epochs, ledger = [], []
    for (m,s), r in records.items():
        meta = dict(dataset="meld", split="Dev", mode=m, seed=s, source="enhanced_roberta")
        epochs.extend(dict(meta, **row, selected=int(r["selected"] == row["epoch"])) for row in r["history"])
        ledger.append(dict(meta, selected_epoch=r["selected"], train_params=r["parameters"],
                           checkpoint_sha256=r["best_sha256"], result_sha256=state["completed"][f"{m}_{s}"],
                           peak_reserved=r["peak_reserved"]))
    counts = dict(synthetic=tiny, fits=len(ledger), epochs=len(epochs), updates=sum(e["steps"] for e in epochs),
                  seeds=len(seeds), primary_wf1_pct=primary["weighted_f1_pct_mean"])
    require(counts["fits"] == cfg["fits"] and counts["epochs"] == cfg["epochs"]*cfg["fits"]
            and counts["updates"] == cfg["updates"], "R35 totals changed")
    files.update({"epochs.csv":to_csv(epochs), "manifest.csv":to_csv(ledger), "plan.json":bundle.as_json(cfg),
                  "preflight.json":bundle.as_json(checks), "sources.json":bundle.as_json(rec["sources"]),
                  "report.json":bundle.as_json(dict(rec, counts=counts, failures=state["failures"],
                                                      exploratory=True, primary=primary))})
    files["readme.txt"] = (
        "R35 is a new MELD system. Only the shared row is the archived original model.\n"
        "The enhanced runs use private Train/Dev utterance text plus a fine-tuned RoBERTa-base model per arm.\n"
        "current uses the target only. prefix adds up to three prior speaker-tagged turns. focus adds up to six,\n"
        "target speaker cues, recent same-speaker priority and Train frequency weighting. No future turns.\n"
        "text75_shared25 averages the four probability vectors within each seed: shared, current, prefix, focus.\n"
        "Text weights are selected independently by Dev W-F1, then lower ordinary CE, then earlier epoch.\n"
        "last_ swaps in last-epoch text checkpoints only. The archived shared predictions remain fixed.\n"
        "Report enhanced system costs separately. Three text encoders plus original at inference for primary.\n"
        "Percent scores, paired differences in percentage points. CE in nats. Test HOLD. No raw inputs or weights.\n"
    ).encode()
    files["SHA256SUMS.txt"] = "".join(f"{sha256(raw).hexdigest()}  {k}\n"
                                        for k,raw in sorted(files.items())).encode()
    target.parent.mkdir(parents=True, exist_ok=True)
    return bundle.seal(target, files)


def execute(action, paths, rec, root, data, device, pause=False):
    """Interruption and re-entry are safe at either job or committed epoch boundaries."""
    cfg, tiny = rec["plan"], rec["synthetic"]
    require(not pause or tiny, "synthetic interruption only")
    man = paths.manifest_root
    ledger = inside(man/"state.json", man)
    receipt = inside(man/"receipt.json", man)
    proof = inside(man/"preflight.json", man)
    target = inside(paths.analysis_root/"r35_meld.zip", paths.experiment_root)
    binding = sha256(bundle.as_json(rec)).hexdigest()
    if not ledger.exists():
        require(action == "preflight" and not paths.runs_root.exists(), "preflight R35 first")
        require(tiny or shutil.disk_usage(man).free >= 15*(1<<30), "R35 requires 15 GiB free")
        checks = dict(updates=0) if tiny else smoke(root, data, device)
        durable_json(receipt, rec)
        durable_json(proof, checks)
        state = dict(phase="READY", binding=binding, completed={}, pending=None, failures=[],
                     proof=sha256_file(proof))
        durable_json(ledger, state)
    state = json.loads(ledger.read_bytes())
    require(state["binding"] == binding and rec == json.loads(receipt.read_bytes())
            and state["proof"] == sha256_file(proof), "R35 input, runtime or receipt drift")
    checks = json.loads(proof.read_bytes())
    if state["phase"] == "ARCHIVED":
        return bundle.verify(target, state["sha256"])
    if action == "preflight":
        return dict(phase=state["phase"], fits=cfg["fits"], preflight=checks)
    require(action == "resume" or (action == "collect" and state["phase"] == "COMPLETE"), "resume R35 first")
    jobs = [(m,s) for m in cfg["modes"] for s in cfg["seeds"]]
    names = [f"{m}_{s}" for m,s in jobs]
    done = state["completed"]
    require(set(done) == set(names[:len(done)]), "R35 job order drift")
    result = {}
    try:
        for i, (m,s) in enumerate(jobs):
            key = names[i]
            ident = dict(binding=binding, mode=m, seed=s, synthetic=tiny)
            folder = inside(paths.runs_root/key, paths.runs_root)
            digest_path = inside(folder/"result.json", folder)
            if key in done:
                require(sha256_file(digest_path) == done[key], "R35 completed result changed")
                result[m,s] = training.read(folder, ident, data[3], cfg)
                continue
            require(action == "resume" and state["pending"] in (None,key), "invalid R35 pending run")
            state.update(phase="RUNNING", pending=key)
            durable_json(ledger, state)
            print(f"[R35 {i+1}/{len(jobs)}] {key}", flush=True)
            slots = inside(paths.runs_root/"rolling", paths.runs_root)
            result[m,s] = training.fit(folder, slots, ident, cfg, root, data, device)
            done[key] = sha256_file(digest_path)
            state.update(pending=None)
            durable_json(ledger, state)
            if pause:
                return dict(completed=len(done))
        if not tiny:
            require(source_files() == rec["sources"] and git_head() == rec["head"], "R35 code changed")
        if action == "resume":
            state["phase"] = "COMPLETE"
            durable_json(ledger, state)
            return dict(phase="COMPLETE", fits=len(done))
        info = pack(target, rec, checks, state, result, data)
        state.update(phase="ARCHIVED", sha256=info["sha256"])
        durable_json(ledger, state)
        return info
    except Exception as exc:
        state["failures"].append(dict(action=action, job=state["pending"], error=type(exc).__name__))
        durable_json(ledger, state)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "resume", "collect", "status"))
    parser.add_argument("--candidate-head", required=True)
    args = parser.parse_args()
    paths = paths_for(args.candidate_head)
    man = paths.manifest_root
    if args.action == "status":
        state = json.loads(inside(man/"state.json", man).read_bytes())
        print(json.dumps(dict(phase=state["phase"], completed=len(state["completed"]), pending=state["pending"],
                              sha256=state.get("sha256"))))
        return
    man.mkdir(parents=True, exist_ok=True)
    with batch_lock(inside(man/"r35.lock", man)):
        torch.set_num_threads(8)
        torch.cuda.set_per_process_memory_fraction(.8, 0)
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
        rec, root, data = prepare(paths, args.candidate_head)
        info = execute(args.action, paths, rec, root, data, torch.device("cuda:0"))
        print(json.dumps(info, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
