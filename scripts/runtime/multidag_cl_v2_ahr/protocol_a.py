"""Protocol A arm configuration, historical inputs and frozen training adapter."""
from copy import deepcopy
from pathlib import Path

import torch
import yaml

from datasets.iemocap.tav_full_audit_dataset import TAVAuditDataset
from models.experimental.v2_ahr.model import AHRModel, MODES, make_model
from models.multidag_cl.deep_integrated_003.model import PRODUCT
from scripts.runtime.multidag_cl_chain04.checks import _strict_load, load_verified, snapshot_identity
from scripts.runtime.multidag_cl_chain04.history import archive_evidence, reload_best
from scripts.runtime.multidag_cl_deep_integrated_003.runtime import CandidateRuntime, observe_dropout
from scripts.runtime.multidag_cl_deep_integrated_003.spec import TRAINING
from scripts.runtime.multidag_cl_fusion.original_dev_alignment import load_inputs
from scripts.runtime.multidag_cl_fusion.runtime import state_digest, training_rng_identity
from scripts.runtime.multidag_cl_group_isolated.protocol import read_frozen
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity
from scripts.runtime.multidag_cl_tav_full_audit_v1.runtime import SyntheticDialogues
from scripts.runtime.multidag_cl_v2_r01_r.spec import HISTORY_ORIGINAL, HISTORY_PAIRED, PROJECTION
from scripts.runtime.multidag_cl_v2_r03.preflight import structure
from scripts.workflows.benchmarks.run_merc_deep_integrated_003 import synthetic_batch
from scripts.workflows.benchmarks.run_merc_design003_paired5seed import formal_environment
from scripts.workflows.benchmarks.run_merc_v2_r03 import history

from .reference import TRAIN, exact
from .runtime import synthetic
from .spec import CALENDARS, ROOT, STATIC, configuration

SCHEMA = "merc_ahr_sol_protocol_a_v1"
ROLES = {"AHR": "primary_candidate", "SKIP": "capacity_matched_control", "LOCAL": "current_only_control"}
EPOCHS, UPDATES, TARGETS = 30, 210, 144900
ASSETS = {"original_archive": HISTORY_ORIGINAL, "paired_archive": HISTORY_PAIRED, "projection_dir": PROJECTION}


def config_path(arm):
    if arm not in MODES:
        raise ValueError("Protocol A requires an explicit AHR, SKIP or LOCAL arm")
    return Path("configs/multidag_cl/v2_ahr") / (arm.lower() + "_seed100.yaml")


def config(arm):
    path = config_path(arm)
    configuration("OFF")  # Validate the frozen S00 and paired recipe first.
    expected = {key: STATIC[key] for key in ("seed", "protocol", "test", "source_config", "paired_config")}
    expected.update(schema=SCHEMA, arm=arm, role=ROLES[arm], enabled=True, epochs=EPOCHS,
                    updates=UPDATES, targets=TARGETS)
    observed = yaml.safe_load((ROOT / path).read_bytes())
    if json_identity(observed) != json_identity(expected):
        raise ValueError(f"arm configuration differs from the locked recipe: {arm}")
    return expected


def baseline_reference(ref):
    return ref.paired["references"][PRODUCT]


class ProtocolRuntime(CandidateRuntime):
    """Install one paired readout on the new arm's own native V1 training tree."""
    def __init__(self, data, *, experiment, data_identity, git_head, synthetic_only, reference=None):
        dataset_type = SyntheticDialogues if synthetic_only else TAVAuditDataset
        if (synthetic_only != (reference is None) or set(data) != {"train", "dev"}
                or any(type(dataset) is not dataset_type or dataset.split != split for split, dataset in data.items())):
            raise ValueError("require explicit synthetic data or a certified V1 reference")
        super().__init__(PRODUCT, data, experiment=experiment, data_identity=data_identity,
                         git_head=git_head, device="cpu" if synthetic_only else "cuda:0",
                         synthetic=synthetic_only, historical_pairing=None if synthetic_only else reference.paired["pairing"])
        self.rng_chain = None if synthetic_only else reference.paired["rng_chain"]
        if not synthetic_only and json_identity(self.initialization) != json_identity(reference.paired["p"]["initialization"]):
            raise ValueError("seed100 native initialization or first-update RNG differs")
        self.model = AHRModel(self.model, experiment["arm"], 100)
        self.model.audit_config = {"schema": "ahr_loader_v1", "training": {"seed": 100, "curriculum": False}}
        self.initialization.update(anchor_seed=self.model.anchor_seed,
                                   anchor_sha256=state_digest({"anchor.weight": self.model.anchor.weight.detach().cpu()}))
        self.parameter_count = sum(p.numel() for p in self.model.parameters())
        self.deployment_parameter_count = sum(p.numel() for p in self.model.deployment().parameters())
        if (self.parameter_count, self.deployment_parameter_count) != (2328706, 2327542):
            raise ValueError("unregistered training/deployment parameter count")
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=TRAINING["learning_rate"],
                                           betas=tuple(TRAINING["betas"]), eps=TRAINING["eps"],
                                           weight_decay=TRAINING["weight_decay"], foreach=TRAINING["foreach"])
        if training_rng_identity(self.device) != self.initialization["first_update_rng"]:
            raise ValueError("anchor and arm setup changed the shared RNG")

    @property
    def identity(self):
        return {**super().identity, "schema": "ahr_protocol_a_checkpoint_v1"}

    def paired_update(self, batch, update):
        if self.rng_chain is None:
            return update(batch)
        before, after, dropout = self.rng_chain[self.optimizer_steps]
        if json_identity(training_rng_identity(self.device)) != before:
            raise ValueError("historical RNG before update differs")
        row = update(batch)
        if [row["rng_before_sha256"], row["rng_after_sha256"], row["dropout"]] != [before, after, dropout]:
            raise ValueError("historical RNG/Dropout after update differs")
        return row

    def validate_checkpoint(self, checkpoint):
        super().validate_checkpoint(checkpoint)
        self.model.validate_state(checkpoint["model_state_dict"])
        opt = checkpoint["optimizer_state_dict"]
        params = list(self.model.parameters())
        if (opt["param_groups"] != self.optimizer.state_dict()["param_groups"]
                or set(opt["state"]) != set(range(len(params))) or checkpoint["epoch_complete"] is not True):
            raise ValueError("checkpoint optimizer schema or epoch differs")
        for i, parameter in enumerate(params):
            state = opt["state"][i]
            if (set(state) != {"step", "exp_avg", "exp_avg_sq"} or state["step"].ndim
                    or state["step"].item() != checkpoint["optimizer_steps"]
                    or any(t.shape != parameter.shape or t.dtype != parameter.dtype or not torch.isfinite(t).all()
                           for t in (state["exp_avg"], state["exp_avg_sq"]))):
                raise ValueError("checkpoint AdamW moment differs")

    def resume(self, path):
        checkpoint = super().resume(path)
        self.best_checkpoint = deepcopy(self.best_checkpoint)
        return checkpoint


def shape_probe(runtime, lengths, historical):
    """Match seed100's first native dropout using synthetic features of the paired shape."""
    batch = synthetic_batch(lengths, seed=873)
    keys = ("text_features", "audio_features", "visual_features", "lengths", "speaker_ids_int", "attention_mask")
    inputs = {key: batch[key].to(runtime.device) for key in keys}
    signature = []
    devices = [runtime.device.index] if runtime.device.type == "cuda" else []
    for model in [make_model("OFF").to(runtime.device).train(), runtime.model]:
        with torch.random.fork_rng(devices=devices), torch.no_grad(), observe_dropout(model.classifier[4]) as calls:
            before = json_identity(training_rng_identity(runtime.device))
            out = model(**inputs)
            signature.append([before, json_identity(training_rng_identity(runtime.device)), calls])
            if not torch.isfinite(out.logits_ta).all():
                raise ValueError("nonfinite first-shape synthetic probe")
    if signature[0] != signature[1] or historical is not None and signature[0] != historical:
        raise ValueError("first-shape RNG or Dropout signature differs")
    return signature[0]


def historical_inputs(args, *, verify_weights):
    """Called after authorization. No real model forward, training or Test loader."""
    ref = history(args)
    record = structure(args.projection_dir, ref)
    exact(json_identity(ref.paired["tape"]["train"]), TRAIN)
    if record["targets"] != TARGETS or len(record["batches"]) != UPDATES:
        raise ValueError("historical update/target budget differs")
    environment = formal_environment(ref.original)
    frozen, _ = read_frozen(ROOT)
    population = {"data_identity": ref.original["data_identity"], "batch_pairing": ref.paired["pairing"]}
    datasets, entries, projection, summary = load_inputs(args.projection_dir, frozen, population, ref.original["f0_bridge"])
    if (list(entries["dev"]) != ref.paired["dev"] or projection != ref.paired["projection"]
            or set(datasets) != {"train", "dev"} or len(entries["train"]) != 4830 or len(entries["dev"]) != 980):
        raise ValueError("loaded Train/Dev population differs from the certified V1 population")
    certificate = {"history": ref.receipt, "structure": record, "environment": environment,
                   "projection": projection, "population": summary,
                   "v1_analysis_reference_sha256": json_identity(baseline_reference(ref))}
    if verify_weights:
        _, _, runs, archived = archive_evidence(args.original_archive, args.paired_archive)
        certificates = {}
        for seed, run in runs.items():
            dense, adapter, item = reload_best(seed, run, torch.device("cpu"))
            last = run["weights"]["last_model.pt"]
            state = load_verified(ROOT / last["path"], last["sha256"])
            best = state["best_checkpoint"]
            if (state["epoch_complete"] is not True or state["epoch"] != EPOCHS
                    or state["optimizer_steps"] != UPDATES or state["batch_pairing"] != run["identity"]["batch_pairing"]
                    or state["selector"] != item["selector"] or state["experiment"] != run["identity"]["experiment"]
                    or state["initialization"] != run["identity"]["initialization"]
                    or state["git_head"] != run["git_head"] or state["synthetic_only"] is not False
                    or best["epoch"] != item["best_epoch"]
                    or snapshot_identity(best["model_state_dict"]) != snapshot_identity(dense.model.state_dict())):
                raise ValueError(f"historical V1 Last contract differs for seed {seed}")
            _strict_load(dense.model, state["model_state_dict"])
            certificates[str(seed)] = item
            del dense, adapter, state, best
        certificate.update(weight_certificates=certificates, five_seed_archive=archived)
    return datasets, ref, certificate


def prepare(binding, args, *, verify_weights):
    synthetic_only = binding["synthetic_only"]
    arm = binding["config"]["arm"]
    if synthetic_only:
        train_n, dev_n, epochs = CALENDARS["tiny"]
        datasets = {split: synthetic(split, n) for split, n in (("train", train_n), ("dev", dev_n))}
        data_identity = {"kind": "SOL_001_synthetic_fixture", "not_historical": True}
        reference, cert = None, {"scope": "SYNTHETIC_ONLY"}
    else:
        datasets, reference, cert = historical_inputs(args, verify_weights=verify_weights)
        data_identity, epochs = reference.original["data_identity"], EPOCHS
    experiment = {"arm": arm, "seed": 100, "protocol": SCHEMA, "binding": json_identity(binding)}
    runtime = ProtocolRuntime(datasets, experiment=experiment, data_identity=data_identity,
                              git_head=binding["head"], synthetic_only=synthetic_only, reference=reference)
    tape = runtime.audit_sampler(epochs=epochs)
    if reference is not None and tape != reference.paired["tape"]:
        raise ValueError("live CL_OFF loader order differs from the certified sampler tape")
    ids = tape["train"]["1"][0]["dialogue_ids"]
    lengths = {row["dialogue_id"]: len(row["labels"]) for row in datasets["train"]}
    # Native checkpoint construction uses only private CPU initialization streams.
    cert["first_shape_probe"] = shape_probe(runtime, [lengths[did] for did in ids],
                                           None if reference is None else reference.paired["rng_chain"][0])
    if training_rng_identity(runtime.device) != runtime.initialization["first_update_rng"]:
        raise ValueError("preflight changed the first-update RNG")
    return runtime, tape, cert
