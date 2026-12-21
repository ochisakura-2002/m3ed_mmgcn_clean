"""Compare signed speaker changes and weight averaging while retaining the last verified champion."""
from scripts.runtime.multidag_cl_speaker_change import audit, bundle, champion
from scripts.runtime.multidag_cl_speaker_change.evidence import (
    IemoTrial, archived_controls, meld_inputs, prepare,
)
from scripts.runtime.multidag_cl_speaker_change.model import meld_model
from scripts.runtime.multidag_cl_speaker_change.training import meld_step, post_step, read_completed
from scripts.runtime.multidag_cl_speaker_change.spec import MELD_MODES, AVERAGES, CHANGES, DECODERS
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as paired
from scripts.runtime.multidag_cl_r3_screen.evidence import ROOT, require
from scripts.workflows.benchmarks.run_merc_parallel_study import ParallelStudy
from scripts.workflows.benchmarks.run_merc_role_history import main


class ChangeStudy(ParallelStudy):
    @staticmethod
    def meld_modes(receipt):
        return receipt["meld"].get("modes", MELD_MODES)

    @staticmethod
    def live_data(receipt):
        tiny = receipt["synthetic"]
        controls, source = (None, "SYNTHETIC") if tiny else archived_controls(ROOT)
        require(source == receipt["reference_source"], "round-thirteen receipt changed")
        return meld_inputs(ROOT, tiny, controls, source)

    @staticmethod
    def train_meld(mode, data, receipt, folder):
        require(mode in receipt["meld"]["modes"] and mode in MELD_MODES, "unregistered MELD run")
        return paired.fit_arm(mode, data, receipt, folder, model_type=meld_model,
                              loss_fn=paired.objective, training_step=meld_step, on_step=post_step,
                              expected_initial=receipt["meld"]["arm_initial"][mode], on_commit=champion.meld_epoch)

    @staticmethod
    def read_result(trial, run, epochs):
        result = read_completed(trial, run, epochs=epochs)
        if trial.trajectory in DECODERS:
            result["decoder_dev"] = audit.iemocap(trial)
        if trial.trajectory in CHANGES + AVERAGES:
            result["views_dev"] = audit.views_iemocap(trial)
        return result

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
        if collecting and extras["meld"]:
            data, plan = self.live_data(receipt)
            require(plan == receipt["meld"], "MELD Dev evidence changed before readout")
        for mode, result in extras["meld"].items():
            folder = self.folder(paths, mode)
            ck = paired._committed(folder, result["identity"])
            require(ck is not None and ck["history"] == result["epochs"], "MELD champion history mismatch")
            selected = ck["best_epoch"]
            champion.meld_epoch(folder, mode, selected, ck["history"][selected - 1]["dev"], ck["best_model"])
            if collecting and mode in DECODERS:
                result["decoder_dev"] = audit.meld(ck, mode, data, plan, receipt["synthetic"])
            if mode in AVERAGES:
                for key, epoch in (("model", len(ck["history"])), ("best_model", selected)):
                    require(ck[key]["average_steps"].item() == sum(len(h["steps"]) for h in ck["history"][:epoch]),
                            "averaged MELD checkpoint is stale")
                result["moving_average_steps"] = {
                    "selected": int(ck["best_model"]["average_steps"].item()),
                    "last": int(ck["model"]["average_steps"].item())}
            if collecting and mode in CHANGES + AVERAGES:
                result["views_dev"] = audit.views_meld(ck, mode, data, plan, receipt["synthetic"])
            del ck
        if receipt["meld"].get("control") == "REUSE_R13":
            controls, source = archived_controls(ROOT)
            require(source == "REUSE_R13" and not set(controls["meld"]).intersection(extras["meld"]),
                    "MELD controls changed")
            extras["meld"].update(controls["meld"])
        return extras, updates


STUDY = ChangeStudy("merc_speaker_change", "speaker_change_2026", "speaker_change_",
                     prepare, IemoTrial, bundle, date="20261221")


if __name__ == "__main__":
    main(study=STUDY)
