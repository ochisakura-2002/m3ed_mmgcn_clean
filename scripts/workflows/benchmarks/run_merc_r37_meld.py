"""R37 MELD Dev scorer. No model loading, new inference, fitting or search."""
import argparse
from hashlib import sha256
import json

import torch

from scripts.runtime.multidag_cl_r3_screen.evidence import ROOT, git_head, inside, require
from scripts.runtime.multidag_cl_r37_meld import analysis, protocol, verify
from scripts.runtime.multidag_cl_supplement import bundle
from scripts.workflows.benchmarks.original_dev_stage_b import batch_lock
from scripts.workflows.benchmarks.run_merc_r35 import to_csv


README = """R37 MELD Dev, exploratory probability fusion. Test HOLD.
This is an enhanced RoBERTa system. Frozen R16 and original shared results are unchanged.
No model forwards, training, hyperparameter search or new checkpoint selection.
R35 and R36 source ZIPs, receipts and saved result digests are verified before scoring.
replay.json gives the two source identities and historical token digests. The private
scores, inputs, predictions and weights stay on the host. branches.csv lists source epochs.
Read overview.csv first. The best endpoint uses each text run's archived Dev selection
(max W-F1, min ordinary CE, earliest epoch). last_ uses each text run's last epoch instead.
Both endpoints keep the same original shared scores. Do not pool the endpoints.
plan.json records the fixed arithmetic mean weights on per-branch softmax probabilities.
Each candidate uses its own seed's inputs. The 64 and 68 targets apply only to W-F1.
per_seed, classwise, confusion and neutral give counts or percentages. Confusion rows are
true labels. All summaries average across training seeds with sample SD.
paired subtracts each reference within seed in percentage points, CE in nats (lower better).
The primary comparison is each candidate vs mix_a at best. vs_own_recipe marks its source
recipe comparison. loo_min/max give the range of means after leaving out one seed at a time.
classwise_paired includes all emotion recall and F1 changes, including losses.
transitions counts reference-to-mode corrections and reversals on identical Dev utterances.
strata crosses the hit indicators of the reference (A or B) and long192. Within each
cell candidate_correct and candidate_wrong partition n. In the (0,1) cell these are
the potential corrections retained and missed. In (1,0), candidate_wrong counts new errors.
Each seed reuses the same Dev dialogues. These are descriptive results on a reused split.
"""


@torch.no_grad()
def execute(paths, paths36, paths35, rec, data):
    cfg, tiny = rec["plan"], rec["synthetic"]
    labels, shared = data[3:]
    seeds = cfg["seeds"]
    require(seeds == sorted(shared) and cfg["test"] == "HOLD"
            and cfg["fits"] == cfg["updates"] == cfg["forwards"] == 0, "R37 scope changed")
    target = inside(paths.analysis_root/"r37_meld.zip", paths.experiment_root)
    print("[R37 1/2] Checking archived R35 panels and R36 A, B, long192 at both endpoints", flush=True)
    records, controls, proof = verify.load(paths36, paths35, data, tiny=tiny)
    require(proof["r36"]["matrices"] == cfg["control_matrices_both_endpoints"], "R37 control budget drift")
    print(f"R37_CONTROLS_OK r35={proof['r35']['matrices']} r36={proof['r36']['matrices']} matrices", flush=True)

    print("[R37 2/2] Three same-seed probability mixtures, no model forwards", flush=True)
    files, overview, ledger = {}, [], []
    for (mode, seed), item in records.items():
        ledger.append(dict(dataset="meld", split="Dev", origin="R36" if mode == "long192" else "R35",
                           mode=mode, seed=seed, selected_epoch=item["selected"], last_epoch=len(item["history"]),
                           selected_weight_sha256=item["best_sha256"]))
    combinations = 0
    for endpoint in cfg["endpoints"]:
        fresh = analysis.evaluate(records, shared, labels, endpoint, controls=False, tiny=tiny)
        combinations += len(fresh)
        tables = analysis.tables({**controls[endpoint], **fresh}, seeds, labels)
        prefix = "" if endpoint == "best" else "last_"
        for name, rows in tables.items():
            files[prefix + name + ".csv"] = to_csv(rows)
        for row in tables["summary"]:
            overview.append(dict(endpoint=endpoint, **row))
            print(f"[R37 {endpoint}] {row['mode']} Dev W-F1={row['weighted_f1_pct_mean']:.3f}"
                  f" +/- {row['weighted_f1_pct_sd']:.3f} Acc={row['accuracy_pct_mean']:.3f}", flush=True)
    require(combinations == cfg["fusion_combinations_both_endpoints"] and len(overview) == 12
            and len(ledger) == 4*len(seeds) and len(files) == 30, "incomplete R37 panel")
    if not tiny:
        require(protocol.source_files() == rec["sources"] and git_head() == rec["head"], "R37 source changed")
    counts = dict(synthetic=tiny, fits=0, updates=0, forwards=0, seeds=len(seeds), dev_rows=len(labels),
                  score_files=len(ledger), r35_replayed_matrices=proof["r35"]["matrices"],
                  r36_replayed_matrices=proof["r36"]["matrices"], fusion_combinations=combinations)
    files.update({"overview.csv": to_csv(overview), "branches.csv": to_csv(ledger),
                  "plan.json": bundle.as_json(cfg), "sources.json": bundle.as_json(rec["sources"]),
                  "replay.json": bundle.as_json(proof), "readme.txt": README.encode(),
                  "report.json": bundle.as_json(dict(rec, counts=counts, exploratory=True))})
    files["SHA256SUMS.txt"] = "".join(f"{sha256(v).hexdigest()}  {k}\n" for k, v in sorted(files.items())).encode()
    target.parent.mkdir(parents=True, exist_ok=True)
    return bundle.seal(target, files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run",))
    parser.add_argument("--candidate-head", required=True)
    args = parser.parse_args()
    protocol.guard(args.candidate_head)
    paths, paths36, paths35 = protocol.paths_for(inside(ROOT/"outputs", ROOT))
    paths.manifest_root.mkdir(parents=True, exist_ok=True)
    with batch_lock(inside(paths.manifest_root/"r37_meld.lock", paths.manifest_root)):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        rec = protocol.receipt(args.candidate_head)
        info = execute(paths, paths36, paths35, rec, protocol.inputs(paths35))
        print(json.dumps(info, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
