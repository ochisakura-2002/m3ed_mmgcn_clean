"""A single lock, independent optimizers and one verified archive for both datasets."""
from math import ceil

from scripts.runtime.multidag_cl_group_isolated.protocol import read_json
from scripts.runtime.multidag_cl_parallel_study import bundle
from scripts.runtime.multidag_cl_parallel_study.evidence import IemoTrial, prepare
from scripts.runtime.multidag_cl_parallel_study.meld_runtime import data_for, digest, fit
from scripts.runtime.multidag_cl_parallel_study.spec import MELD_MODES
from scripts.runtime.multidag_cl_r3_screen.evidence import ROOT, inside, require
from scripts.runtime.multidag_cl_ta_v0.formal import sha256_file
from scripts.workflows.benchmarks.run_merc_role_history import Study, main


class ParallelStudy(Study):
    def folder(self, paths, mode):
        return inside(paths.runs_root / f"meld_{mode}_{self.batch}", paths.output_base)

    @staticmethod
    def meld_modes(receipt):
        return MELD_MODES

    @staticmethod
    def live_data(receipt):
        return data_for(ROOT, receipt["synthetic"])

    @staticmethod
    def train_meld(mode, data, receipt, folder):
        return fit(mode, data, receipt, folder)

    def describe(self, paths, receipt):
        plan = receipt["meld"]
        steps = len(receipt["new"]) * len(receipt["batches"])
        status = {"meld": plan["status"], "planned_updates": steps}
        if plan["status"] == "READY":
            status["planned_updates"] += len(self.meld_modes(receipt)) * plan["epochs"] * ceil(
                plan["counts"]["train"][0] / plan["batch_size"])
            status["meld_epochs_committed"] = {}
            for mode in self.meld_modes(receipt):
                commit = inside(self.folder(paths, mode) / "commit.json", paths.output_base)
                status["meld_epochs_committed"][mode] = read_json(commit)["epoch"] if commit.is_file() else 0
        return status

    def additional_runs(self, paths, receipt, *, collecting):
        # The shared batch stays RUNNING under its owner lock throughout these
        # fits. Resume can therefore reuse all completed IEMOCAP runs.
        plan = receipt["meld"]
        results = {}
        if plan["status"] != "READY":
            require(not any(self.folder(paths, m).exists() for m in self.meld_modes(receipt)), "unexpected MELD run")
            return {"meld": results}, 0
        if not collecting:
            data, live = self.live_data(receipt)
            require(live == plan, "MELD data or plan changed since preflight")
        for mode in self.meld_modes(receipt):
            folder = self.folder(paths, mode)
            result_path = inside(folder / "result.json", paths.output_base)
            if not result_path.is_file():
                require(not collecting, "cannot collect incomplete MELD runs")
                print(f"Training MELD/{mode}, seed {receipt['seed']}", flush=True)
                self.train_meld(mode, data, receipt, folder)
            result = read_json(result_path)
            state = read_json(inside(folder / "commit.json", folder))
            checkpoint = inside(folder / ("slot%d.pt" % (plan["epochs"] % 2)), folder)
            require(state["epoch"] == plan["epochs"] and state["identity"] == result["identity"]
                    and result["identity"]["binding"] == receipt["binding_sha256"]
                    and result["identity"]["mode"] == mode
                    and state["history_sha256"] == digest(result["epochs"])
                    and state["checkpoint_sha256"] == sha256_file(checkpoint), "MELD commit mismatch")
            results[mode] = result
        return {"meld": results}, sum(r["updates"] for r in results.values())


STUDY = ParallelStudy("merc_parallel_study", "parallel_study_2026", "parallel_study_",
                      prepare, IemoTrial, bundle)


if __name__ == "__main__":
    main(study=STUDY)
