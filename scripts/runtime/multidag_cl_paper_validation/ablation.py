"""Paired, single-seed controls on R16's shared model for both corpora.

Keep the R16 state schema. The run config selects the intervention and the
caller replays dropout as in speaker_bridge.training._alternate. Prototype
and auxiliary losses are controlled by the training objective.
"""

import torch
from torch.nn import functional as F

from models.common.causal_graph.graph_builders import build_causal_utterance_adjacency
from models.multidag_cl.deep_integrated_003.model import (
    BLOCKS, FACTOR, RAW, SQRT2, CandidateOutput, interaction_pairs,
)
from models.multidag_cl.graph_core_variants.common import valid_prefix
from scripts.runtime.multidag_cl_parallel_study.meld_model import DIMS
from scripts.runtime.multidag_cl_source_mass.model import DyadicMassTrack, MultipartyReadout
from scripts.runtime.multidag_cl_speaker_bridge import model as bridge
from scripts.runtime.multidag_cl_speaker_reference.model import _visibility


MODES = ("shared", "adjacent", "no_change", "no_product", "no_tracks", "no_context",
         "half_delta", "no_prototype", "no_aux", "no_modulation", "no_balance")


class _Unscaled:
    @staticmethod
    def allocate(own, other, current, masses, h0):
        return torch.cat((own, other), dim=-1)


class _RawDyad(_Unscaled, DyadicMassTrack):
    pass


class _RawMultiparty(_Unscaled, MultipartyReadout):
    pass


class _Anonymous(MultipartyReadout):
    """Feed each readout [current + past/2, past/2] without using speaker IDs."""

    def __init__(self, original):
        super().__init__(original, "balanced")

    def forward(self, h0, *graph_args):
        # R16 passes (speakers, mask) on MELD and (adjacency, relations, mask) on IEMOCAP.
        return super().forward(h0, None, graph_args[-1])


class _Local(DyadicMassTrack):
    """Keep the four original projections with the kernel reduced to self loops."""

    def forward(self, h0, *graph_args):
        current = h0
        residual = self.initial_residual * h0
        other = torch.zeros_like(h0)
        states = []
        for readout in self.readouts:
            current = current + residual
            states.append(readout(torch.cat((current, other), -1)) * graph_args[-1][..., None])
        return tuple(states)


class _Controls:
    def _configure(self, mode, strength=0.5):
        self.ablation = mode
        self.strength = strength
        if mode == "no_balance":
            if isinstance(self.graph_core, DyadicMassTrack):
                self.graph_core = _RawDyad(self.graph_core)
            else:
                self.graph_core = _RawMultiparty(self.graph_core, "mass")
        elif mode == "no_tracks":
            self.graph_core = _Anonymous(self.graph_core)
        elif mode == "no_context":
            self.graph_core = _Local(self.graph_core)
        return self

    def _new_deployment(self):
        return type(self)(self.seed, deploy=True)._configure(self.ablation, self.strength)

    def _source(self, node, factors, speakers, visible, mask):
        if self.ablation == "adjacent":
            # A single ID on the valid prefix makes the original latest-source
            # search select the preceding utterance. Keep real IDs in the graph.
            speakers = torch.zeros_like(speakers)
        if self.ablation in ("no_change", "no_context"):
            # Preserve change.weight and its zero gradient, with no history lookup.
            shift = F.linear(node.new_zeros((*mask.shape, 5 * FACTOR)), self.change.weight)
        elif self.ablation == "no_modulation":
            # Suppress only the final two blocks of the bias-free linear map.
            weight = F.pad(self.change.weight[:, :3 * FACTOR], (0, 2 * FACTOR))
            shift = torch.func.functional_call(self.change, {"weight": weight},
                                               (factors, speakers, visible, mask))
        elif self.ablation == "half_delta" and self.training and not self.deploy:
            # Single-view training at the exact inference strength, after tanh.
            shift = 0.5 * self.change(factors, speakers, visible, mask)
        elif self.strength == 0.5 or (self.training and not self.deploy):
            return super()._source(node, factors, speakers, visible, mask)
        else:
            shift = self.change(factors, speakers, visible, mask)
        if self.deploy or not self.training:
            shift = self.strength * shift
        return torch.cat((node[..., :-FACTOR], node[..., -FACTOR:] + shift), -1)

    def forward(self, *args, **kwargs):
        if self.ablation == "no_product":
            direct = kwargs.pop("_direct", False)
            if self.training and not self.deploy and not direct:
                kwargs["without_change"] = True
            return self._additive(*args, **kwargs)
        return super().forward(*args, **kwargs)

    def alternate(self, *args, **kwargs):
        if self.ablation == "no_product" and self.training and not self.deploy:
            kwargs["without_change"] = False
            return self._additive(*args, **kwargs)
        return super().alternate(*args, **kwargs)

    def _additive_node(self, features, dims, visible, mask, speakers, without_change):
        # R16 hard-codes multiplicative fusion in a free function. Use the
        # original additive control here without replacing that function globally.
        parts, factors = {}, {}
        for i, key in enumerate(BLOCKS):
            x = features[key]
            if x.dtype != torch.float32 or x.shape != (*mask.shape, dims[key]):
                raise TypeError(f"{key} features must be float32 [B,T,{dims[key]}]")
            if not torch.isfinite(x).all() or torch.count_nonzero(x[~mask]):
                raise ValueError(f"{key} features must be finite with exact zero padding")
            parts[key], factors[key] = self.encoders[key](x, visible[..., i])
        pairs = interaction_pairs(factors, visible, additive=True)
        q = self.interaction(torch.cat((pairs["TA"], pairs["TV"]), dim=-1)) / SQRT2
        node = torch.cat((*parts.values(), q), dim=-1)
        if not without_change:
            node = self._source(node, factors, speakers, visible, mask)
        return node, parts, factors, pairs


class _Iemocap(_Controls, bridge._Candidate):
    def __init__(self, seed, deploy=False):
        super().__init__(seed, "shared", deploy=deploy)

    def _additive(self, *, text_features, audio_features, visual_features, lengths,
                  speaker_ids_int, attention_mask, active_modalities=None, availability=None,
                  collect_mechanism=False, without_change=False, branch=None):
        mask = valid_prefix(attention_mask)
        features = {"A": audio_features, "V": visual_features, "T": text_features}
        if any(x.device != mask.device for x in (*features.values(), lengths, speaker_ids_int)):
            raise ValueError("all model inputs must share one device")
        if lengths.dtype != torch.int64:
            raise ValueError("lengths must be int64 [B]")
        adjacency = build_causal_utterance_adjacency(mask, lengths, window_past=None, self_loop=False)
        graph_args = adjacency, self.relation_builder.build(speaker_ids_int, mask), mask
        visible = _visibility(mask, availability, active_modalities)
        node, parts, factors, pairs = self._additive_node(
            features, RAW, visible, mask, speaker_ids_int, without_change)
        states, representation, logits, details = self._read(node, speaker_ids_int, mask, graph_args, branch)
        details.update(pairs, q=node[..., -FACTOR:])
        auxiliary = {}
        if not self.deploy and (self.training or collect_mechanism):
            auxiliary = {"T": self.auxiliary_heads["T"](factors["T"]),
                         "AV": self.auxiliary_heads["AV"](torch.cat((factors["A"], factors["V"]), -1))}
        components = self._track_components(node, *graph_args) if collect_mechanism else {}
        return CandidateOutput(representation, logits, logits.softmax(-1), mask, states, parts, adjacency,
                               visible, auxiliary, factors, details, components)


class _Meld(_Controls, bridge._MeldModel):
    def __init__(self, seed, deploy=False):
        super().__init__("shared", seed, deploy=deploy)

    def _additive(self, text, audio, visual, speakers, mask, *, return_current=False,
                  without_change=False, branch=None):
        if mask.dtype != torch.bool or speakers.dtype != torch.int64 or speakers.shape != mask.shape:
            raise TypeError("expected bool mask and int64 speaker IDs of shape [B,T]")
        if any(x.device != mask.device for x in (text, audio, visual, speakers)):
            raise ValueError("all MELD inputs must share a device")
        mask = valid_prefix(mask)
        if torch.any(torch.where(mask, (speakers < 0) | (speakers > 8), speakers != -1)):
            raise ValueError("speaker IDs must be 0..8 on valid utterances and -1 on padding")
        visible = torch.stack((audio.ne(0).any(-1), visual.ne(0).any(-1), mask), -1) & mask[..., None]
        features = {"A": audio, "V": visual, "T": text}
        node, _, factors, _ = self._additive_node(features, DIMS, visible, mask, speakers, without_change)
        _, _, logits, details = self._read(node, speakers, mask, (speakers, mask), branch)
        result = {"logits": logits}
        if not self.deploy:
            av = torch.cat((factors["A"], factors["V"]), -1)
            result["text_logits"] = self.auxiliary_heads["T"](factors["T"]) * mask[..., None]
            result["av_logits"] = self.auxiliary_heads["AV"](av) * mask[..., None]
        if return_current:
            result.update(details)
        return result


def model_for(mode, *, meld=False, seed=2026):
    """Build a paired R16 candidate. Use the same mode when restoring a checkpoint."""
    if mode not in MODES or type(meld) is not bool or type(seed) is not int or seed != 2026:
        raise ValueError("expected a registered R18 mode, a boolean MELD flag and seed 2026")
    return (_Meld if meld else _Iemocap)(seed)._configure(mode)


def set_strength(model, alpha):
    """Set the post-tanh evaluation multiplier without editing weights or training views."""
    if not isinstance(model, _Controls) or type(alpha) not in (int, float) or alpha not in (0, 0.5, 1):
        raise ValueError("expected an R18 model and a strength of 0, 0.5 or 1")
    model.strength = float(alpha)
    return model
