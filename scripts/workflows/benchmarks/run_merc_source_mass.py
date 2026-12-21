"""One owner, disjoint checkpoints, one return archive for both datasets."""
from scripts.runtime.multidag_cl_r3_screen.evidence import ROOT, require
from scripts.runtime.multidag_cl_source_mass import bundle
from scripts.runtime.multidag_cl_source_mass.evidence import archived_control, meld_inputs, prepare
from scripts.runtime.multidag_cl_source_mass.training import IemoTrial, fit
from scripts.runtime.multidag_cl_source_mass.spec import MELD_MODES
from scripts.workflows.benchmarks.run_merc_parallel_study import ParallelStudy
from scripts.workflows.benchmarks.run_merc_role_history import main


class SourceStudy(ParallelStudy):
    @staticmethod
    def meld_modes(receipt):
        return receipt["meld"].get("modes", MELD_MODES)

    @staticmethod
    def live_data(receipt):
        return meld_inputs(ROOT, receipt["synthetic"])

    train_meld = staticmethod(fit)

    def describe(self, paths, receipt):
        return dict(super().describe(paths, receipt), meld_control=receipt["meld"].get("control", "SKIPPED"),
                    meld_training=receipt["meld"].get("modes", []))

    def additional_runs(self, paths, receipt, *, collecting):
        extras, updates = super().additional_runs(paths, receipt, collecting=collecting)
        if receipt["meld"].get("control") == "REUSE_R07":
            reference, source = archived_control(ROOT)
            require(source == "REUSE_R07" and "speaker" not in extras["meld"], "MELD reference changed")
            extras["meld"]["speaker"] = reference
        return extras, updates


STUDY = SourceStudy("merc_source_mass", "source_mass_2026", "source_mass_", prepare, IemoTrial, bundle,
                    date="20261221")


if __name__ == "__main__":
    main(study=STUDY)
