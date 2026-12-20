"""One formal seed-2026 fit using the verified speaker baseline."""
from scripts.runtime.multidag_cl_speaker_reference import bundle
from scripts.runtime.multidag_cl_speaker_reference.evidence import ReferenceTrial, prepare
from scripts.workflows.benchmarks.run_merc_role_history import Study, main


STUDY = Study("merc_speaker_reference", "speaker_reference_2026", "speaker_reference_",
              prepare, ReferenceTrial, bundle)


if __name__ == "__main__":
    main(study=STUDY)
