"""Compare equal weighting, constant attenuation and cosine-conditioned history."""
from scripts.runtime.multidag_cl_history_readout import bundle
from scripts.runtime.multidag_cl_history_readout.evidence import (
    IemoTrial, archived_controls, meld_inputs, prepare,
)
from scripts.runtime.multidag_cl_history_readout.model import MeldModel
from scripts.runtime.multidag_cl_history_readout.spec import MELD_MODES
from scripts.runtime.multidag_cl_parallel_study import meld_runtime as paired
from scripts.runtime.multidag_cl_r3_screen.evidence import ROOT, require
from scripts.workflows.benchmarks.run_merc_parallel_study import ParallelStudy
from scripts.workflows.benchmarks.run_merc_role_history import main


class HistoryStudy(ParallelStudy):
    @staticmethod
    def meld_modes(receipt):
        return receipt["meld"].get("modes", MELD_MODES)

    @staticmethod
    def live_data(receipt):
        tiny = receipt["synthetic"]
        controls, source = (None, "SYNTHETIC") if tiny else archived_controls(ROOT)
        require(source == receipt["reference_source"], "round-eight receipt changed")
        return meld_inputs(ROOT, tiny, controls, source)

    @staticmethod
    def train_meld(mode, data, receipt, folder):
        require(mode in receipt["meld"]["modes"] and mode in MELD_MODES, "unregistered MELD run")
        return paired.fit_arm(mode, data, receipt, folder, model_type=MeldModel, loss_fn=paired.objective)

    def describe(self, paths, receipt):
        return dict(super().describe(paths, receipt), iemocap_mass_control=receipt["reference_source"],
                    meld_control=receipt["meld"].get("control", "SKIPPED"),
                    meld_training=receipt["meld"].get("modes", []))

    def additional_runs(self, paths, receipt, *, collecting):
        extras, updates = super().additional_runs(paths, receipt, collecting=collecting)
        if receipt["meld"].get("control") == "REUSE_R08":
            controls, source = archived_controls(ROOT)
            require(source == "REUSE_R08" and not set(controls["meld"]).intersection(extras["meld"]),
                    "MELD controls changed")
            extras["meld"].update(controls["meld"])
        return extras, updates


STUDY = HistoryStudy("merc_history_readout", "history_readout_2026", "history_readout_",
                     prepare, IemoTrial, bundle, date="20261221")


if __name__ == "__main__":
    main(study=STUDY)
