"""Train two views or two models, and export a single causal speaker graph."""

import torch

from models.multidag_cl.deep_integrated_003.model import FACTOR
from scripts.runtime.multidag_cl_context_fusion.model import _check_logits, _count
from scripts.runtime.multidag_cl_parallel_study.iemocap_model import _synthetic_inputs
from scripts.runtime.multidag_cl_parallel_study.meld_model import _synthetic
from scripts.runtime.multidag_cl_role_decoder.model import _predict
from scripts.runtime.multidag_cl_source_mass.model import _exact
from scripts.runtime.multidag_cl_speaker_bands import model as bands
from .spec import ARMS, CONTROLS, MELD_MODES, PAIRED, PLAN, VIEWS, parameter_counts

MODES = tuple(ARMS)
ANCHOR = PLAN["anchor"]["start"]


def _logits(output):
    return output["logits"] if isinstance(output, dict) else output.logits_ta


def _pack_peer(module, state, prefix, metadata):
    # The IEMOCAP checkpoint validator admits one non-tensor entry at the root.
    state.pop(prefix + "peer._extra_state")


def _unpack_peer(module, state, prefix, metadata, strict, missing, unexpected, errors):
    key = prefix + "peer._extra_state"
    if key in state:
        raise ValueError("duplicate peer identity")
    state[key] = state[prefix + "_extra_state"]["peer"]


class _Bridge:
    def _setup_bridge(self, mode, make_peer):
        if mode not in (*VIEWS, *PAIRED):
            raise ValueError("unknown speaker bridge mode")
        if self.deploy or mode not in PAIRED:
            return
        self.peer = make_peer()
        if mode == "full":
            self.register_buffer("bridge_epoch", torch.zeros(1, dtype=torch.long, device="cpu"))
            for name, param in self._main().items():
                self.register_buffer(self._anchor_name(name), torch.zeros_like(param))

    @staticmethod
    def _anchor_name(name):
        return "anchor_" + name.replace(".", "__")

    def _main(self):
        return {k: p for k, p in self.named_parameters() if not k.startswith("peer.")}

    def _midpoint(self):
        peer = dict(self.peer.named_parameters())
        return {k: 0.5 * p if k == "change.weight" else 0.5 * (p + peer[k])
                for k, p in self._main().items()}

    def _inference_weights(self):
        if self.deploy or self.mode not in PAIRED:
            return self._main()
        weights = self._midpoint()
        if self.mode == "full":
            epoch = self.bridge_epoch.item()
            if epoch > ANCHOR:
                for name, value in weights.items():
                    anchor = getattr(self, self._anchor_name(name))
                    weights[name] = anchor + (value - anchor) / (epoch - ANCHOR + 1)
        return weights

    @torch.no_grad()
    def finish_epoch(self, epoch):
        """Capture the E8 midpoint once, leaving both optimizer trajectories untouched."""
        if self.mode != "full" or self.deploy:
            return
        previous = self.bridge_epoch.item()
        if type(epoch) is not int or epoch < 1 or epoch < previous or previous < ANCHOR < epoch:
            raise ValueError("invalid epoch or missing E8 anchor")
        if previous < ANCHOR == epoch:
            for name, value in self._midpoint().items():
                getattr(self, self._anchor_name(name)).copy_(value)
        self.bridge_epoch.fill_(epoch)

    def _source(self, node, factors, speakers, visible, mask):
        shift = self.change(factors, speakers, visible, mask)
        if self.mode in VIEWS and (self.deploy or not self.training):
            shift = 0.5 * shift
        return torch.cat((node[..., :-FACTOR], node[..., -FACTOR:] + shift), -1)

    def _read(self, node, speakers, mask, graph_args, branch):
        # R15's mode named "full" selected two heads. R16 always reads one.
        if branch is not None:
            raise ValueError("a speaker bridge has one inference graph")
        states = (node, *self.graph_core(node, *graph_args))
        return states, *_predict(self, states, speakers, mask)

    def forward(self, *args, _direct=False, **kwargs):
        if not self.deploy and not _direct:
            if self.training and self.mode in VIEWS:
                kwargs["without_change"] = True
            elif not self.training and self.mode in PAIRED:
                # Preserve autograd for mechanism diagnostics and never copy
                # evaluation weights into the optimizer's live parameters.
                return torch.func.functional_call(self, self._inference_weights(), args,
                                                  dict(kwargs, _direct=True))
        return super().forward(*args, **kwargs)

    def alternate(self, *args, **kwargs):
        """Training-only second forward. The caller controls dropout replay."""
        if self.deploy or not self.training:
            raise ValueError("alternate requires a training model")
        if self.mode in PAIRED:
            return self.peer(*args, **kwargs)
        kwargs["without_change"] = False
        if self.mode == "side":
            frozen = {k: p.detach() for k, p in self.named_parameters() if k != "change.weight"}
            return torch.func.functional_call(self, frozen, args, dict(kwargs, _direct=True))
        return super().forward(*args, **kwargs)

    def raw_pair(self, *args, **kwargs):
        if self.training or self.deploy or self.mode not in PAIRED:
            raise ValueError("raw_pair requires an undeployed evaluation pair")
        return _logits(super().forward(*args, **kwargs)), _logits(self.peer(*args, **kwargs))

    def deployment_parameter_count(self):
        return sum(p.numel() for name, p in self._main().items() if not name.startswith("auxiliary_heads."))

    @torch.no_grad()
    def deployment(self):
        model = self._new_deployment().to(next(self.parameters()).device)
        state = {k: v for k, v in self._inference_weights().items() if not k.startswith("auxiliary_heads.")}
        if isinstance(model, _Candidate):
            state["_extra_state"] = model.get_extra_state()
        model.load_state_dict(state, strict=True)
        return model.eval()


class _Candidate(_Bridge, bands._Candidate):
    def __init__(self, seed, mode, deploy=False):
        super().__init__(seed, "delta", deploy=deploy)
        self.mode = mode
        self._setup_bridge(mode, lambda: bands.candidate(seed, "cool"))
        if hasattr(self, "peer"):
            self.register_state_dict_post_hook(_pack_peer)
            self.register_load_state_dict_pre_hook(_unpack_peer)

    def get_extra_state(self):
        state = {**super().get_extra_state(), "speaker_bridge_schema": "single_graph_v1"}
        if hasattr(self, "peer"):
            state["peer"] = self.peer.get_extra_state()
        return state

    def _new_deployment(self):
        return _Candidate(self.seed, self.mode, deploy=True)


class _MeldModel(_Bridge, bands._MeldModel):
    def __init__(self, mode, seed, *, deploy=False):
        super().__init__("delta", seed, deploy=deploy)
        self._mode = mode
        self._setup_bridge(mode, lambda: bands.meld_model("cool", seed))

    def _new_deployment(self):
        return _MeldModel(self.mode, self.seed, deploy=True)


def candidate(seed, mode, deploy=False):
    if mode in CONTROLS or mode == "shield":
        return bands.candidate(seed, "delta" if mode == "shield" else mode, deploy=deploy)
    return _Candidate(seed, mode, deploy=deploy)


def meld_model(mode, seed=2026):
    if mode in CONTROLS or mode == "shield":
        return bands.meld_model("delta" if mode == "shield" else mode, seed)
    return _MeldModel(mode, seed)


@torch.no_grad()
def _probe_dataset(seed, device, *, meld):
    if meld:
        data = dict(zip(("text", "audio", "visual", "speakers", "mask"), _synthetic(seed, device)))
        changed = {k: v.clone() for k, v in data.items()}
        changed["text"][0, 4:].neg_()
        changed["speakers"][0, 4:] = 3
        mask, prefix, modes = data["mask"], 4, MELD_MODES
    else:
        data = _synthetic_inputs(seed, device)
        changed = {k: v.clone() for k, v in data.items()}
        changed["audio_features"][0, 3:].neg_()
        changed["speaker_ids_int"][0, 3:] = 4
        mask, prefix, modes = data["attention_mask"], 3, MODES

    def make(mode):
        model = meld_model(mode, seed) if meld else candidate(seed, mode)
        return model.to(device).eval()

    reference = make("prototype")
    expected = _logits(reference(**data))
    shared = dict(reference.named_parameters())
    training, deployment = {}, {}
    for mode in modes:
        model = make(mode)
        actual = dict(model.named_parameters())
        for k, value in shared.items():
            _exact(actual[k], value)
            if mode in PAIRED:
                peer = actual["peer." + k]
                if peer.data_ptr() == actual[k].data_ptr():
                    raise ValueError("paired parameters share storage")
                _exact(peer, value)
        if mode != "speaker":
            _exact(_logits(model(**data)), expected)
        if mode == "inertia":
            k = expected.size(-1)
            model.decoder.weight.copy_(.25 * torch.eye(k, device=device))
        elif mode not in ("speaker", "prototype", "cool"):
            weight = model.change.weight
            if weight.count_nonzero() or not weight.requires_grad:
                raise ValueError("invalid initial correction")
            weight[:, :FACTOR].copy_(.1 * torch.eye(FACTOR, device=device))
        if mode in PAIRED:
            model.finish_epoch(ANCHOR)
            model.peer.classifier[5].bias[0].add_(.25)
            model.finish_epoch(ANCHOR + 1)
            delta, cool = model.raw_pair(**data)
            if torch.equal(delta, cool):
                raise ValueError("paired diagnostics lost branch identity")
        logits = _logits(model(**data))
        _check_logits(logits, _logits(model(**changed)), mask, prefix)
        training[mode] = _count(model)
        if meld and mode in bands.CONTROLS:
            deployment[mode] = model.deployment_parameter_count()
        else:
            deployed = model.deployment()
            _exact(_logits(deployed(**data)), logits)
            if hasattr(deployed, "auxiliary_heads") or hasattr(deployed, "peer"):
                raise ValueError("training modules survived deployment")
            deployment[mode] = _count(deployed)
        if meld and deployment[mode] != model.deployment_parameter_count():
            raise ValueError("incorrect MELD deployment count")
        if (training[mode], deployment[mode]) != parameter_counts(mode, meld):
            raise ValueError("unexpected speaker bridge parameter count")
    return dict(modes=list(modes), training_parameters=training, deployment_parameters=deployment)


def probe(seed, device):
    """Check paired initialization, prefix isolation and single-graph deployment."""
    return dict(seed=seed, status="PASS", synthetic_only=True,
                iemocap=_probe_dataset(seed, device, meld=False), meld=_probe_dataset(seed, device, meld=True))
