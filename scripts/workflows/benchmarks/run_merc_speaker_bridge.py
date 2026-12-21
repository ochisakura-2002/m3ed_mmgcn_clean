"""Train matched source graphs, record separate pair scores and publish single-graph leaders."""
from scripts.runtime.multidag_cl_speaker_bridge import audit, bundle, champion
from scripts.runtime.multidag_cl_speaker_bands import audit as reference_audit
from scripts.runtime.multidag_cl_speaker_bridge.evidence import (
    IemoTrial, archived_controls, meld_inputs, prepare,
)
from scripts.runtime.multidag_cl_speaker_bridge.model import meld_model
from scripts.runtime.multidag_cl_speaker_bridge.training import meld_step, optimizer_step, read_completed, finish_step, clip_gradients
from scripts.runtime.multidag_cl_speaker_bridge.spec import MELD_MODES
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as paired
from scripts.runtime.multidag_cl_r3_screen.evidence import ROOT, require
from scripts.workflows.benchmarks.run_merc_parallel_study import ParallelStudy
from scripts.workflows.benchmarks.run_merc_role_history import main


class BridgeStudy(ParallelStudy):
    @staticmethod
    def meld_modes(receipt):
        return receipt["meld"].get("modes", MELD_MODES)

    @staticmethod
    def live_data(receipt):
        tiny = receipt["synthetic"]
        controls, source = (None, "SYNTHETIC") if tiny else archived_controls(ROOT)
        require(source == receipt["reference_source"], "round-fifteen receipt changed")
        return meld_inputs(ROOT, tiny, controls, source)

    @staticmethod
    def train_meld(mode, data, receipt, folder):
        require(mode in receipt["meld"]["modes"] and mode in MELD_MODES, "unregistered MELD run")
        return paired.fit_arm(mode, data, receipt, folder, model_type=meld_model,
                              loss_fn=paired.objective, training_step=meld_step, optimizer_step=optimizer_step,
                              on_step=finish_step, clip_fn=clip_gradients,
                              expected_initial=receipt["meld"]["arm_initial"][mode], on_commit=champion.meld_epoch)

    @staticmethod
    def read_result(trial, run, epochs):
        result = read_completed(trial, run, epochs=epochs)
        if trial.trajectory == "inertia":
            result["decoder_dev"] = reference_audit.iemocap(trial)
        if trial.trajectory == "delta":
            result["views_dev"] = reference_audit.views_iemocap(trial)
        if trial.trajectory in ("merge", "guard"):
            audit.verify_weights(run, result["history"])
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
            if collecting and mode == "inertia":
                result["decoder_dev"] = reference_audit.meld(ck, mode, data, plan, receipt["synthetic"])
            if collecting and mode == "delta":
                result["views_dev"] = reference_audit.views_meld(ck, mode, data, plan, receipt["synthetic"])
            del ck
        if receipt["meld"].get("control") == "REUSE_R15":
            controls, source = archived_controls(ROOT)
            require(source == "REUSE_R15" and not set(controls["meld"]).intersection(extras["meld"]),
                    "MELD controls changed")
            extras["meld"].update(controls["meld"])
        return extras, updates


STUDY = BridgeStudy("merc_speaker_bridge", "speaker_bridge_2026", "speaker_bridge_",
                     prepare, IemoTrial, bundle, date="20261221")


if __name__ == "__main__":
    main(study=STUDY)
