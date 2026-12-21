"""Compare complete causal fusion networks while retaining the last verified champion."""
from scripts.runtime.multidag_cl_context_fusion import bundle, champion
from scripts.runtime.multidag_cl_context_fusion.evidence import (
    IemoTrial, archived_controls, meld_inputs, prepare,
)
from scripts.runtime.multidag_cl_context_fusion.model import meld_model
from scripts.runtime.multidag_cl_context_fusion.training import meld_step, read_completed
from scripts.runtime.multidag_cl_context_fusion.spec import MELD_MODES
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as paired
from scripts.runtime.multidag_cl_r3_screen.evidence import ROOT, require
from scripts.workflows.benchmarks.run_merc_parallel_study import ParallelStudy
from scripts.workflows.benchmarks.run_merc_role_history import main


class ContextStudy(ParallelStudy):
    @staticmethod
    def meld_modes(receipt):
        return receipt["meld"].get("modes", MELD_MODES)

    @staticmethod
    def live_data(receipt):
        tiny = receipt["synthetic"]
        controls, source = (None, "SYNTHETIC") if tiny else archived_controls(ROOT)
        require(source == receipt["reference_source"], "round-ten receipt changed")
        return meld_inputs(ROOT, tiny, controls, source)

    @staticmethod
    def train_meld(mode, data, receipt, folder):
        require(mode in receipt["meld"]["modes"] and mode in MELD_MODES, "unregistered MELD run")
        return paired.fit_arm(mode, data, receipt, folder, model_type=meld_model,
                              loss_fn=paired.objective, training_step=meld_step,
                              expected_initial=receipt["meld"]["arm_initial"][mode], on_commit=champion.meld_epoch)

    @staticmethod
    def read_result(trial, run, epochs):
        return read_completed(trial, run, epochs=epochs)

    @staticmethod
    def initialize_tracking(paths, receipt):
        return champion.initialize(paths.runs_root.parent, receipt["synthetic"])

    @staticmethod
    def completed_iemocap(run, mode, result):
        best = result["best_epoch"]
        champion.iemocap_epoch(run, mode, best, result["history"][best - 1]["dev"])

    def describe(self, paths, receipt):
        return dict(super().describe(paths, receipt), iemocap_prototype_control=receipt["reference_source"],
                    meld_control=receipt["meld"].get("control", "SKIPPED"),
                    meld_training=receipt["meld"].get("modes", []))

    def additional_runs(self, paths, receipt, *, collecting):
        extras, updates = super().additional_runs(paths, receipt, collecting=collecting)
        # A completed run can bypass fit_arm on resume or collection. Replay only
        # verified local slots before merging any archived control results.
        for mode, result in extras["meld"].items():
            folder = self.folder(paths, mode)
            ck = paired._committed(folder, result["identity"])
            require(ck is not None and ck["history"] == result["epochs"], "MELD champion history mismatch")
            selected = ck["best_epoch"]
            champion.meld_epoch(folder, mode, selected, ck["history"][selected - 1]["dev"], ck["best_model"])
            del ck
        if receipt["meld"].get("control") == "REUSE_R10":
            controls, source = archived_controls(ROOT)
            require(source == "REUSE_R10" and not set(controls["meld"]).intersection(extras["meld"]),
                    "MELD controls changed")
            extras["meld"].update(controls["meld"])
        return extras, updates


STUDY = ContextStudy("merc_context_fusion", "context_fusion_2026", "context_fusion_",
                     prepare, IemoTrial, bundle, date="20261221")


if __name__ == "__main__":
    main(study=STUDY)
