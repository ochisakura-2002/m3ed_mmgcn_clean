"""Same update and recovery contract. Only the graph varies across the four runs."""
import gc

import torch

from scripts.runtime.multidag_cl_deep_integrated_003.spec import PARAMETERS
from scripts.runtime.multidag_cl_fusion.runtime import state_digest
from scripts.runtime.multidag_cl_r3_screen.evidence import require
from scripts.runtime.multidag_cl_r3_screen.runtime import rng_digest
from scripts.runtime.multidag_cl_role_history.runtime import Routing, SEED
from scripts.runtime.multidag_cl_ta_v0.formal import json_identity
from .model import GraphModel


class GraphTrial(Routing):
    def __init__(self, datasets, mode, **kwargs):
        if not kwargs["synthetic"]:
            # Reclaim cycles including optimizer hooks from a completed graph.
            gc.collect()
            torch.cuda.empty_cache()
        # Construct the certified reference first, without taking an optimizer step.
        super().__init__(datasets, "speaker", **kwargs)
        trial = GraphModel(SEED, mode).to(self.device)
        trial.audit_config = self.model.audit_config
        params = {name: p.detach().cpu() for name, p in trial.named_parameters()}
        shared = {name: p for name, p in params.items() if not name.startswith("graph_core.")}
        expected = {name: p for name, p in self.model.named_parameters() if not name.startswith("graph_core.")}
        require(list(shared) == list(expected)
                and all(torch.equal(p.cpu(), shared[name]) for name, p in expected.items()),
                "shared parameter names, order or initialization changed")
        full = state_digest(params)
        if mode != "original":
            require(full == self.initialization["all_sha256"], "track weights changed")
        else:
            seeds = self.initialization["seeds"]
            del seeds["track"]
            seeds["original"] = SEED * 100000 + 302
        self.initialization.update(shared_sha256=state_digest(shared), all_sha256=full)
        self.parameter_count = sum(p.numel() for p in params.values())
        self.deployment_parameter_count = sum(p.numel() for p in trial.deployment().parameters())
        self.model, self.arm, self.trajectory = trial, trial.arm, mode
        self.experiment.update(routing=mode, protocol="turn_graph_v1")
        require((self.parameter_count, self.deployment_parameter_count) == PARAMETERS[self.arm],
                "graph parameter counts changed")
        self.optimizer = torch.optim.AdamW(self.model.parameters(), **self.optimizer.defaults)
        self.optimizer.register_step_pre_hook(self._before)
        require(rng_digest(self.device) == json_identity(self.initialization["first_update_rng"]),
                "graph construction changed the paired random stream")
