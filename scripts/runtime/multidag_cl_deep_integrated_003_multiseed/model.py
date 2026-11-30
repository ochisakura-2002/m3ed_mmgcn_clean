"""Seeded construction of the frozen DESIGN_003 Track pair."""

import torch
from torch import nn

from models.multidag_cl.deep_integrated_003.model import (
    BLOCKS, BOTTLENECK, FACTOR, PRIVATE, RAW, DeepIntegrated003, ResidualEncoder,
)
from models.multidag_cl.graph_core_variants.track import TrackCore
from models.multidag_cl.paper_reimplementation.graph import SpeakerRelationBuilder
from .spec import ARMS, SEEDS


def streams(seed):
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError("unregistered DESIGN_003 confirmation seed")
    return {"shared": seed, "track": seed * 100000 + 301, "shared_classifier_tail": seed * 100000 + 303}


class SeededTrack(DeepIntegrated003):
    """Only construction and seed-tagged deployment differ from the frozen class."""

    def __init__(self, arm, *, seed=100, deploy=False):
        nn.Module.__init__(self)
        if arm not in ARMS:
            raise ValueError("paired confirmation supports N0-Track and P-Track")
        seeds = streams(seed)
        self.arm, self.seed, self.deploy = arm, seed, deploy
        self.w100_fixture, self.graph_width = False, 384
        self.relation_builder = SpeakerRelationBuilder()
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            rng = torch.random.default_generator
            rng.manual_seed(seeds["shared"])
            self.encoders = nn.ModuleDict({
                m: ResidualEncoder(RAW[m], PRIVATE[m], BOTTLENECK[m]) for m in BLOCKS
            })
            self.interaction = nn.Linear(2 * FACTOR, FACTOR, bias=False)
            first = nn.Linear(5 * self.graph_width, 300)
            if not deploy:
                self.auxiliary_heads = nn.ModuleDict({
                    "T": nn.Linear(FACTOR, 6), "AV": nn.Linear(2 * FACTOR, 6)
                })
            rng.manual_seed(seeds["shared_classifier_tail"])
            self.classifier = nn.Sequential(first, nn.ReLU(), nn.Linear(300, 300),
                                            nn.ReLU(), nn.Dropout(0.4), nn.Linear(300, 6))
            rng.manual_seed(seeds["track"])
            self.graph_core = TrackCore(self.graph_width, initial_residual=0.1)
        self.float()

    def get_extra_state(self):
        return {**super().get_extra_state(), "confirmation_schema": "design003_track_pair_v1",
                "seed": self.seed}

    def deployment(self):
        model = SeededTrack(self.arm, seed=self.seed, deploy=True).to(next(self.parameters()).device)
        state = {k: v for k, v in self.state_dict().items() if not k.startswith("auxiliary_heads.")}
        state["_extra_state"] = model.get_extra_state()
        model.load_state_dict(state, strict=True)
        return model.eval()
