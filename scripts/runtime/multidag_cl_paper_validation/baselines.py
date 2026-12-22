"""R18 controls on the R16 supplied features. The caller owns the loss and split."""

import torch
from torch import nn
from torch.nn import functional as F

from models.dialoguegcn.unified.causal_dialoguegcn_graph import (
    CausalEdgeAttention, build_causal_dialoguegcn_graph,
)
from models.dialoguegcn.unified.relational_graph_conv import RelationalGraphConv
from models.multidag_cl.deep_integrated_003.model import RAW
from models.multidag_cl.graph_core_variants.common import valid_prefix
from models.multidag_cl.paper_reimplementation.dag_layer import MultiDAGLayer
from scripts.runtime.multidag_cl_parallel_study.meld_model import DIMS


BASELINES = ("multidag_matched", "dialoguegcn_matched", "uni_gru", "utterance_mlp")


def _dag_state(layer, previous, same, mask):
    """MultiDAGLayer on the complete strict past, batched across dialogues.

    Valid utterances form prefixes, so a valid query sees all earlier indices.
    Split the linear concat score into two projections. The two bias-free
    relation maps commute with their weighted sums. No per-step GPU readback.
    """
    attention = layer.attention
    linear = attention.score_linear
    query_w, key_w = linear.weight.chunk(2, dim=1)
    query_scores = F.linear(previous, query_w, linear.bias)
    history, scores = [], []
    for i, query in enumerate(previous.unbind(1)):
        if i:
            alpha = (torch.cat(scores, 1) + query_scores[:, i]).softmax(-1)
            own = same[:, i, :i]
            weights = torch.stack((alpha * own, alpha * ~own), dim=1)
            pooled = torch.bmm(weights, torch.stack(history, dim=1))
            message = attention.W_same(pooled[:, 0]) + attention.W_different(pooled[:, 1])
        else:
            message = torch.zeros_like(query)
        state = layer.node_update(query, message).state * mask[:, i, None]
        history.append(state)
        scores.append(F.linear(state, key_w))
    return torch.stack(history, dim=1)


class _MultiDAG(nn.Module):
    """Paper-formula encoder with forward-only text and the R16 past graph."""

    def __init__(self, dims, classes, depth, dropout):
        super().__init__()
        self.audio = nn.Linear(dims["A"], 100)
        self.visual = nn.Linear(dims["V"], 100)
        self.text = nn.Linear(dims["T"], 100)
        self.encoder = nn.LSTM(100, 100, batch_first=True)
        self.graph_layers = nn.ModuleList(MultiDAGLayer(300) for _ in range(depth))
        self.classifier = nn.Sequential(
            nn.Linear(300 * (depth + 1), 300), nn.ReLU(), nn.Linear(300, 300),
            nn.ReLU(), nn.Dropout(dropout), nn.Linear(300, classes),
        )

    def forward(self, features, visible, speakers, mask):
        audio = F.relu(self.audio(features["audio"])) * visible["audio"]
        visual = F.relu(self.visual(features["visual"])) * visible["visual"]
        text, _ = self.encoder(self.text(features["text"]))
        states = [torch.cat((audio, visual, text * visible["text"]), dim=-1)]
        same = speakers[:, :, None] == speakers[:, None, :]
        for layer in self.graph_layers:
            states.append(_dag_state(layer, states[-1], same, mask))
        return self.classifier(torch.cat(states, dim=-1))


class _ContextControl(nn.Module):
    """Batched causal DialogueGCN, also exposing its graph-free controls."""

    def __init__(self, mode, dims, classes, num_speakers, dropout):
        super().__init__()
        width = 128
        self.num_speakers = num_speakers
        self.modality_projections = nn.ModuleDict({
            name: nn.Linear(dims[name[0].upper()], width) for name in ("text", "audio", "visual")
        })
        self.fusion_projection = nn.Linear(3 * width, width)
        self.fusion_norm = nn.LayerNorm(width)
        self.fusion_dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(width, classes)
        if mode != "utterance_mlp":
            self.context_gru = nn.GRU(width, width, batch_first=True)
            self.context_norm = nn.LayerNorm(width)
            self.context_dropout = nn.Dropout(dropout)
        if mode == "dialoguegcn_matched":
            self.edge_attention = CausalEdgeAttention(width)
            self.graph_layers = nn.ModuleList(
                RelationalGraphConv(width, width, num_speakers ** 2, dropout) for _ in range(2)
            )

    def forward(self, features, visible, speakers, mask):
        inputs = [F.gelu(project(features[name])) * visible[name]
                  for name, project in self.modality_projections.items()]
        fused = self.fusion_projection(torch.cat(inputs, dim=-1))
        x = self.fusion_dropout(F.gelu(self.fusion_norm(fused))) * mask[..., None]
        if hasattr(self, "context_gru"):
            x, _ = self.context_gru(x)
            x = self.context_dropout(self.context_norm(x)) * mask[..., None]
        if hasattr(self, "graph_layers"):
            edges, relations, _ = build_causal_dialoguegcn_graph(
                mask, mask.sum(1), speakers, self.num_speakers, window_past=10,
            )
            weights = self.edge_attention(x, edges)
            for layer in self.graph_layers:
                x = layer(x, edges, relations, weights, mask)
        return self.classifier(x)


class _Baseline(nn.Module):
    def __init__(self, mode, meld):
        super().__init__()
        self.mode = mode
        self.dims = DIMS if meld else RAW
        classes, dropout = (7, 0.1) if meld else (6, 0.4)
        if mode == "multidag_matched":
            self.core = _MultiDAG(self.dims, classes, 2 if meld else 4, dropout)
        else:
            self.core = _ContextControl(mode, self.dims, classes, 9 if meld else 2, dropout)

    def _predict(self, text, audio, visual, speakers, mask, *, meld):
        features = {"text": text, "audio": audio, "visual": visual}
        visible = {}
        for name, x in features.items():
            width = self.dims[name[0].upper()]
            if x.device != mask.device or x.dtype != torch.float32 or x.shape != (*mask.shape, width):
                raise TypeError(f"{name} must be float32 [B,T,{width}] on the mask device")
            if not torch.isfinite(x).all() or torch.count_nonzero(x[~mask]):
                raise ValueError(f"{name} must be finite with zero padding")
            present = mask & x.ne(0).any(-1) if meld and name != "text" else mask
            visible[name] = present[..., None]
        logits = self.core(features, visible, speakers, mask)
        return logits.masked_fill(~mask[..., None], 0.0)


def _check_speakers(speakers, mask):
    if speakers.device != mask.device or speakers.dtype != torch.long or speakers.shape != mask.shape:
        raise TypeError("speaker IDs must be int64 [B,T] on the mask device")
    if torch.any(torch.where(mask, speakers < 0, speakers != -1)):
        raise ValueError("expected nonnegative speaker IDs with -1 on padding")


class _Iemocap(_Baseline):
    def forward(self, *, text_features, audio_features, visual_features, speaker_ids_int,
                attention_mask, lengths):
        mask = valid_prefix(attention_mask)
        if (lengths.device != mask.device or lengths.dtype != torch.long
                or not torch.equal(lengths, mask.sum(1))):
            raise ValueError("lengths must be int64 [B] matching the mask")
        _check_speakers(speaker_ids_int, mask)
        # Local roles avoid access to speaker identity across dialogues. The
        # first speaker is role 0. A second identity, if present, is role 1.
        other = mask & speaker_ids_int.ne(speaker_ids_int[:, :1])
        second = speaker_ids_int.gather(1, other.long().argmax(1, keepdim=True))
        if torch.any(other & speaker_ids_int.ne(second)):
            raise ValueError("IEMOCAP expects at most two speakers per dialogue")
        roles = other.long().masked_fill(~mask, -1)
        return self._predict(text_features, audio_features, visual_features, roles, mask, meld=False)


class _Meld(_Baseline):
    def forward(self, text, audio, visual, speakers, mask):
        if mask.dtype != torch.bool:
            raise TypeError("MELD expects bool mask")
        mask = valid_prefix(mask)
        _check_speakers(speakers, mask)
        if torch.any(speakers > 8):
            raise ValueError("MELD expects speaker IDs in 0..8")
        return self._predict(text, audio, visual, speakers, mask, meld=True)


def model_for(mode, *, meld=False, seed=2026):
    """Construct on CPU without advancing the caller's training RNG."""
    if mode not in BASELINES:
        raise ValueError(f"unknown baseline {mode!r}")
    if type(meld) is not bool or type(seed) is not int:
        raise TypeError("expected bool meld and integer seed")
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        return (_Meld if meld else _Iemocap)(mode, meld).float()
