"""Synthetic R04 lifecycle and approval-gated Protocol A Train/Dev preflight."""

from pathlib import Path
import sys

from models.multidag_cl.deep_integrated_003.model import PRODUCT
from models.experimental.v2_r04.model import ADDED_PARAMETERS, PARAMETERS
from scripts.analysis.models.multidag_cl.pairwise_preflight_inputs import HOLD, validate_hold
from scripts.analysis.models.multidag_cl.v2_r04_analysis import export, verify
from scripts.runtime.multidag_cl_deep_integrated_003.spec import PARAMETERS as V1_PARAMETERS
from scripts.runtime.multidag_cl_e1.runtime import train_arm
from scripts.runtime.multidag_cl_group_isolated.protocol import read_json
from scripts.runtime.multidag_cl_v2_r04.qualification import online_qualification, qualification
from scripts.runtime.multidag_cl_v2_r04.runtime import completed, make_runtime
from scripts.runtime.multidag_cl_v2_r04.spec import ARM, CONFIG, GROUP, ROOT, SCHEMA, SYNTHETIC_ROOT, TASK, UPDATES, load_recipe
from scripts.workflows.benchmarks import run_merc_v2_r03 as lifecycle
from scripts.workflows.benchmarks.original_dev_stage_b import canonical
from utils.output_paths import resolve_experiment_date, resolve_output_paths


class Batch(lifecycle.Batch):
    task, arm, schema, group = TASK, ARM, SCHEMA, GROUP
    config, synthetic_root, run_prefix = CONFIG, SYNTHETIC_ROOT, "v2_r04_s100"
    extra_source_files = (Path(__file__).resolve(),)
    load_recipe = staticmethod(load_recipe)
    make_runtime = staticmethod(make_runtime)
    qualify = staticmethod(qualification)
    verify_archive = staticmethod(verify)

    def train_and_export(self, fresh):
        action = self.args.action
        result_exists = (self.run / "result.json").is_file()
        if action.startswith("resume-") and result_exists != (action == "resume-analysis"):
            raise ValueError("resume-analysis requires a committed result and resume-training an unfinished run")
        if action == "run" and self.run.exists():
            raise ValueError("R04 run already exists")
        epochs = self.args.epochs if fresh else self.state["epochs"]
        data = self.prepare_synthetic(epochs, fresh=fresh) if self.args.synthetic else self.prepare_formal()
        runtime, entries, identity, tape, support, receipt, reference = data
        private = getattr(runtime, "condition_initialization", None)
        if receipt["probes"].get("private_initialization") != private:
            raise ValueError("R04 private initialization differs from the preflight receipt")
        if action != "resume-analysis":
            self.commit("training")
            self.in_training = True
            stop = self.args.stop_after if fresh else None
            train_arm(runtime, self.run, epochs=epochs, resume=action == "resume-training" and self.run.exists(), stop_after=stop)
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


def main(argv=None):
    args = lifecycle.parse(argv, batch_type=Batch, description=__doc__)
    try:
        if args.action == "verify":
            result = verify(args.archive)
        else:
            recipe = load_recipe(args.config)
            if args.action == "plan":
                enabled = recipe["enabled"]
                result = {**HOLD, "status": "PLANNED_ONLY", "recipe": recipe, "formal_updates": UPDATES,
                          "train_deploy_parameters": PARAMETERS if enabled else V1_PARAMETERS[PRODUCT],
                          "added_parameters": ADDED_PARAMETERS if enabled else 0,
                          "added_deployment_linear_macs": ADDED_PARAMETERS if enabled else 0,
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
                    identity = lifecycle.source_identity(args, recipe, formal=not args.synthetic, batch_type=Batch)
                    result = Batch(args, paths, identity).execute()
        print(canonical(result))
        return 3 if result.get("status") == "ASSET_UNAVAILABLE" else 0
    except (Exception, KeyboardInterrupt) as error:
        status = lifecycle.error_status(error)
        print(canonical({"status": status, "detail": str(error)}), file=sys.stderr)
        return {"ASSET_UNAVAILABLE": 3, "IDENTITY_MISMATCH": 4, "UNSUPPORTED_SCHEMA": 7, "INTERRUPTED": 130}.get(status, 5)


if __name__ == "__main__":
    raise SystemExit(main())
