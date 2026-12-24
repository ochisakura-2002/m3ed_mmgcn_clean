"""R19 seeded R18 models, matched reference availability and auxiliary baselines."""

import torch
from torch import nn
from torch.nn import functional as F

from scripts.runtime.multidag_cl_deep_integrated_003_multiseed.spec import SEEDS
from scripts.runtime.multidag_cl_paper_validation import ablation, baselines, training
from scripts.runtime.multidag_cl_paper_validation.spec import ARMS, MODES as R18_MODES
from scripts.runtime.multidag_cl_parallel_study.meld_model import MeldModel
from scripts.runtime.multidag_cl_role_history.model import RoleModel

AUX_BASE = {"multidag_aux": "multidag_matched", "gru_aux": "uni_gru"}
PAIRED = frozenset(ARMS) | {"adjacent_matched"}
MODES = (*R18_MODES, "adjacent_matched", *AUX_BASE)


class _MatchedSource:
    def _source(self, node, factors, speakers, visible, mask):
        # Gate the target only. A first utterance can still serve as a later source.
        same = speakers[:, :, None] == speakers[:, None, :]
        eligible = (same & mask[:, None, :]).tril(-1).any(-1) & mask
        # Only the difference lookup sees the common ID. The graph keeps real IDs.
        adjusted = super()._source(node, factors, torch.zeros_like(speakers), visible, mask)
        return torch.where(eligible[..., None], adjusted, node)


class _MatchedIemocap(_MatchedSource, ablation._Iemocap):
    pass


class _MatchedMeld(_MatchedSource, ablation._Meld):
    pass


class _Auxiliary:
    """Keep the R18 core, parameter names, feature checks and forward unchanged."""

    def __init__(self, base, meld, seed):
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.random.default_generator.manual_seed(seed)
            super().__init__(base, meld)
            self.meld = meld
            self.seed = seed
            width = 100 if base == "multidag_matched" else 128
            classes = 7 if meld else 6
            torch.random.default_generator.manual_seed(seed * 100000 + 305)
            self.auxiliary_heads = nn.ModuleDict({
                "T": nn.Linear(width, classes), "AV": nn.Linear(2 * width, classes),
            })
            self.float()

    def _predict(self, text, audio, visual, speakers, mask, *, meld):
        z = super()._predict(text, audio, visual, speakers, mask, meld=meld)
        if not self.training:
            return z
        # Re-evaluate the deterministic local projections with shared parameters.
        # No hooks, cached activations, second context pass or additional dropout.
        core = self.core
        if self.mode == "multidag_matched":
            t = core.text(text)
            a = F.relu(core.audio(audio))
            v = F.relu(core.visual(visual))
        else:
            projection = core.modality_projections
            t = F.gelu(projection["text"](text))
            a = F.gelu(projection["audio"](audio))
            v = F.gelu(projection["visual"](visual))
        a_ok = mask & audio.ne(0).any(-1) if meld else mask
        v_ok = mask & visual.ne(0).any(-1) if meld else mask
        av = torch.cat((a * a_ok[..., None], v * v_ok[..., None]), dim=-1)
        available = a_ok | v_ok
        return {"logits": z, "text_logits": self.auxiliary_heads["T"](t) * mask[..., None],
                "av_logits": self.auxiliary_heads["AV"](av) * available[..., None],
                "av_mask": available}

    @torch.no_grad()
    def deployment(self):
        model = baselines.model_for(self.mode, meld=self.meld, seed=self.seed)
        model.to(next(self.parameters()).device)
        model.core.load_state_dict(self.core.state_dict(), strict=True)
        return model.eval()


class _AuxIemocap(_Auxiliary, baselines._Iemocap):
    pass


class _AuxMeld(_Auxiliary, baselines._Meld):
    pass


def build(mode, meld, seed):
    """Construct without consuming the caller's RNG or mutating R18 registration."""
    if mode not in MODES or type(meld) is not bool or type(seed) is not int or seed not in SEEDS:
        raise ValueError("expected an R19 mode, bool MELD flag and registered integer seed")
    if mode in AUX_BASE:
        return (_AuxMeld if meld else _AuxIemocap)(AUX_BASE[mode], meld, seed)
    if mode == "adjacent_matched":
        return (_MatchedMeld if meld else _MatchedIemocap)(seed)._configure(mode)
    if mode in baselines.BASELINES:
        return baselines.model_for(mode, meld=meld, seed=seed)
    if mode == "track_matched":
        return MeldModel("speaker", seed) if meld else RoleModel(seed, "speaker")
    # R18's public ablation factory is pinned to 2026. Its constructors are seeded.
    name = "shared" if mode in ("single_delta", "hard_ce") else mode
    return (ablation._Meld if meld else ablation._Iemocap)(seed)._configure(name)


def objective(model, mode, inputs, labels, meld, index):
    """R18 loss for existing arms and both matched views, plus two CE controls."""
    if mode not in MODES:
        raise ValueError(f"unknown R19 mode {mode!r}")
    if mode not in AUX_BASE:
        arm = "shared" if mode == "adjacent_matched" else mode
        return training.objective(model, arm, inputs, labels, meld, index)
    out = model(**inputs)
    valid = inputs["mask" if meld else "attention_mask"]
    av = out["av_mask"]
    main = F.cross_entropy(out["logits"][valid], labels[valid])
    text = F.cross_entropy(out["text_logits"][valid], labels[valid])
    extra = (F.cross_entropy(out["av_logits"][av], labels[av]) if av.any()
             else 0 * out["av_logits"].sum())
    return main + 0.1 * (text + extra)
