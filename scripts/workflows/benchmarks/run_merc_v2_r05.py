"""R05 local synthetic lifecycle and approval-gated remote Protocol A preparation."""

from pathlib import Path
import subprocess
import sys
import traceback
from uuid import uuid4

import torch

from models.experimental.v2_r05.model import ADDED_PARAMETERS, HEAD_PARAMETERS, MACS, PARAMETERS
from models.multidag_cl.deep_integrated_003.model import PRODUCT
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, validate_hold
from scripts.analysis.models.multidag_cl.v2_r05_analysis import export, verify
from scripts.runtime.multidag_cl_deep_integrated_003.spec import PARAMETERS as V1_PARAMETERS
from scripts.runtime.multidag_cl_e1.runtime import train_arm
from scripts.runtime.multidag_cl_group_isolated.protocol import read_json
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file, write_json_atomic
from scripts.runtime.multidag_cl_v2_r01_r.reference import load_reference
from scripts.runtime.multidag_cl_v2_r01_r.spec import PROJECTION_HASHES
from scripts.runtime.multidag_cl_v2_r05 import history, resources
from scripts.runtime.multidag_cl_v2_r05.qualification import online_qualification, qualification
from scripts.runtime.multidag_cl_v2_r05.runtime import completed, make_runtime
from scripts.runtime.multidag_cl_v2_r05.spec import ARM, BASE, CONFIG, GROUP, ROOT, SCHEMA, SYNTHETIC_ROOT, TASK, UPDATES, load_recipe
from scripts.workflows.benchmarks import run_merc_v2_r03 as lifecycle
from scripts.workflows.benchmarks.original_dev_stage_b import canonical
from utils.output_paths import resolve_experiment_date, resolve_output_paths


class Batch(lifecycle.Batch):
    task, arm, schema, group = TASK, ARM, SCHEMA, GROUP
    config, synthetic_root, run_prefix = CONFIG, SYNTHETIC_ROOT, "v2_r05_s100"
    extra_source_files = (Path(__file__).resolve(), Path(resources.__file__).resolve())
    load_recipe = staticmethod(load_recipe)
    make_runtime = staticmethod(make_runtime)
    qualify = staticmethod(qualification)
    verify_archive = staticmethod(verify)
    add_history_arguments = staticmethod(history.arguments)

    def execute(self):
        try:
            return super().execute()
        except (Exception, KeyboardInterrupt) as error:
            if hasattr(self, "state") and self.manifest.is_dir():
                evidence = self.manifest / f"failure-{self.args.action}-{uuid4().hex}.json"
                write_json_atomic(evidence, {**HOLD, "action": self.args.action,
                    "source_sha256": self.source_sha, "status": lifecycle.error_status(error),
                    "state": self.state, "traceback": traceback.format_exc()})
                print(f"Failure evidence saved to {evidence}", file=sys.stderr)
            raise

    @staticmethod
    def history_status(args):
        receipt, reference = load_reference(args.paired_archive, args.original_archive)
        assets = {**history.asset_paths(args),
                  **{name: args.projection_dir / name for name in PROJECTION_HASHES}}
        missing = [key for key, path in assets.items() if not path.is_file()]
        if reference is None or missing:
            return {**HOLD, "status": "ASSET_UNAVAILABLE", "missing": missing, "v1": receipt}
        for name, expected in PROJECTION_HASHES.items():
            if sha256_file(assets[name]) != expected:
                raise history.ReferenceError(f"projection hash mismatch: {name}")
        result = history.cohort(args, reference)
        return {**HOLD, "status": "CERTIFIED", "v1": receipt, "projection": PROJECTION_HASHES,
                "cohort": {key: value for key, value in result.items() if key != "keys"}}

    def structure_record(self, reference):
        structure = super().structure_record(reference)
        for row in structure["batches"]:
            row["strict_any_available"] = row["targets"] - len(row["dialogue_ids"])
        structure["strict_history_support"] = sum(row["strict_any_available"] for row in structure["batches"])
        structure["cohort"] = history.cohort(self.args, reference)
        return structure

    def real_structure(self):
        result = super().real_structure()
        receipt = self.read_receipt("structure", result["structure_sha256"])
        return {"status": "PASS", "structure_sha256": result["structure_sha256"],
                "targets": receipt["targets"], "strict_history_support": receipt["strict_history_support"],
                "history_cohort_sha256": receipt["cohort"]["sha256"]}

    def gpu_preflight(self):
        result = super().gpu_preflight()
        return {**result, "summary": summarize(self.manifest)}

    def train_and_export(self, fresh):
        action = self.args.action
        result_exists = (self.run / "result.json").is_file()
        if action.startswith("resume-") and result_exists != (action == "resume-analysis"):
            raise ValueError("resume-analysis requires a committed result and resume-training an unfinished run")
        if action == "run" and self.run.exists():
            raise ValueError("R05 run already exists")
        epochs = self.args.epochs if fresh else self.state["epochs"]
        data = self.prepare_synthetic(epochs, fresh=fresh) if self.args.synthetic else self.prepare_formal()
        runtime, entries, identity, tape, support, receipt, reference = data
        private = getattr(runtime, "transport_initialization", None)
        if receipt["probes"].get("private_initialization") != private:
            raise ValueError("R05 initialization differs from the preflight receipt")
        if action != "resume-analysis":
            self.commit("training")
            self.in_training = True
            stop = self.args.stop_after if fresh else None
            train_arm(runtime, self.run, epochs=epochs,
                      resume=action == "resume-training" and self.run.exists(), stop_after=stop)
            self.in_training = False
            if stop is not None:
                self.commit("training_paused")
                return {"status": "TRAINING_PAUSED", "committed_epoch": stop}
        self.commit("analysis")
        result = completed(runtime, self.run, epochs=epochs)
        checked = export(self.analysis, self.archive, result, dev=runtime.dataset("dev"), expected=entries["dev"],
                         identity=identity, preflight=receipt, tape=tape, support=support, reference=reference,
                         deployment=lambda: online_qualification(runtime.model), private=private)
        self.commit("complete", archive=checked, classification=checked["classification"])
        return {"archive_path": str(self.archive), **checked}


def summarize(manifest):
    """Verify receipt bindings and expose the fields required for review."""
    state = read_json(manifest / "state.json")
    validate_hold(state)
    if state["task"] != TASK or state["schema"] != f"{SCHEMA}_batch_v1":
        raise ValueError("wrong R05 batch state")
    result = {**HOLD, "task": TASK, "phase": state["phase"], "git_head": state["git_head"],
              "batch_id": state["batch_id"], "source_sha256": state["source_sha256"]}
    if state.get("failure"):
        result["failure"] = state["failure"]
    for name, key in (("structure", "structure_sha256"), ("preflight", "preflight_sha256")):
        if key not in state:
            continue
        path = manifest / f"{name}.json"
        receipt = read_json(path)
        validate_hold(receipt)
        if (state[key] != sha256_file(path) or receipt["source_sha256"] != state["source_sha256"]
                or receipt["status"] != "PASS" or receipt["optimizer_updates"] or receipt["real_inferences"]):
            raise ValueError(f"invalid R05 {name} receipt")
        result[key] = state[key]
        if name == "structure":
            result.update(population=receipt["population"], strict_history_support=receipt["strict_history_support"],
                          cohort_sha256=receipt["cohort"]["sha256"], projection_sha256=receipt["projection_sha256"])
        elif state["mode"] == "formal":
            probes = receipt["probes"]
            if receipt["structure_sha256"] != result.get("structure_sha256") or not probes["deployment"]["path_parity"]["required_pass"]:
                raise ValueError("GPU preflight does not certify the registered R05 structure")
            result.update(resources=probes["resources"], initialization=probes["private_initialization"],
                          sampler_sha256=receipt["sampler_sha256"], rng_chain_sha256=receipt["rng_chain_sha256"])
            result["review_issues"] = ([] if probes["resources"]["step_p95_meets_review_target"]
                                       else ["STEP_P95_EXCEEDS_1_25X_V1"])
    return {**result, "status": "PASS" if "preflight_sha256" in result and "failure" not in result else "PENDING",
            "optimizer_updates": 0, "real_inferences": 0}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "preflight-summary":
        if len(argv) != 2:
            raise SystemExit("usage: preflight-summary MANIFEST_DIR")
        try:
            summary = summarize(Path(argv[1]))
            print(canonical(summary))
            return 0 if summary["status"] == "PASS" else 5
        except (OSError, ValueError, KeyError) as error:
            print(canonical({"status": lifecycle.error_status(error), "detail": str(error)}), file=sys.stderr)
            return 5
    if argv and argv[0] == "synthetic-check":
        argv[0] = "smoke"
    args = lifecycle.parse(argv, batch_type=Batch,
                           description=__doc__ + " 'synthetic-check' is an alias for 'smoke'.")
    try:
        if args.action == "verify":
            result = verify(args.archive)
        else:
            recipe = load_recipe(args.config)
            if args.action == "plan":
                enabled = recipe["enabled"]
                result = {**HOLD, "status": "PLANNED_ONLY", "recipe": recipe, "formal_updates": UPDATES,
                          "base_head": BASE, "train_deploy_parameters": PARAMETERS if enabled else V1_PARAMETERS[PRODUCT],
                          "head_parameters": HEAD_PARAMETERS if enabled else [668406],
                          "added_parameters": ADDED_PARAMETERS if enabled else 0,
                          "classification_affine_macs": MACS if enabled else 667800,
                          "formal_training": "REQUIRES_SEPARATE_APPROVAL"}
            elif args.action == "history-check":
                result = Batch.history_status(args)
            else:
                args.experiment_date = resolve_experiment_date(args.experiment_date, config=recipe)
                paths = resolve_output_paths(output_base=args.synthetic_root if args.synthetic else ROOT / recipe["output"]["root"],
                    experiment_date=args.experiment_date, experiment_group=GROUP + ("_synthetic" if args.synthetic else ""),
                    batch_id=args.batch_id, run_id=f"{Batch.run_prefix}_{args.batch_id}")
                if args.action == "status":
                    result = read_json(paths.manifest_root / "state.json")
                    validate_hold(result)
                else:
                    if args.synthetic:
                        torch.set_num_threads(1)
                    identity = lifecycle.source_identity(args, recipe, formal=not args.synthetic, batch_type=Batch)
                    if not args.synthetic:
                        check_frozen_source(identity)
                    result = Batch(args, paths, identity).execute()
        print(canonical(result))
        return 3 if result.get("status") == "ASSET_UNAVAILABLE" else 0
    except (Exception, KeyboardInterrupt) as error:
        status = lifecycle.error_status(error)
        print(canonical({"status": status, "detail": str(error)}), file=sys.stderr)
        return {"ASSET_UNAVAILABLE": 3, "IDENTITY_MISMATCH": 4, "UNSUPPORTED_SCHEMA": 7, "INTERRUPTED": 130}.get(status, 5)


def check_frozen_source(identity):
    head = identity["git_head"]
    if subprocess.run(["git", "--no-optional-locks", "merge-base", "--is-ancestor", BASE, head],
                      cwd=ROOT, check=False).returncode:
        raise history.ReferenceError("approved R05 HEAD must descend from the reviewed base")
    changes = lifecycle.git("diff", "--name-only", BASE, head, "--", *sorted(identity["files_sha256"]))
    r05 = ("models/experimental/v2_r05/", "configs/experimental/v2_r05/", "scripts/runtime/multidag_cl_v2_r05/",
           "scripts/analysis/models/multidag_cl/v2_r05_analysis.py", "scripts/workflows/benchmarks/run_merc_v2_r05.py")
    if any(not name.startswith(r05) for name in changes.splitlines()):
        raise history.ReferenceError("frozen dependency source differs from the reviewed base")


if __name__ == "__main__":
    raise SystemExit(main())
