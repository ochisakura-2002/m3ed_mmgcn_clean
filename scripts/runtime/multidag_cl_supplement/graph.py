"""MMGCN-inspired controlled change: supplied features, uni-LSTM and a directed prefix graph."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from models.mmgcn.unified.mm_gcn import GCNIIBackbone
from scripts.runtime.multidag_cl_seed_study.spec import SEEDS
from . import controls

MODES = (*controls.MODES, "mmgcn_prefix")


class PrefixFusion(nn.Module):
    """Nodes ordered by modality, then time. No target receives a future message.

    Intra-stream edges cover the valid prefix, cross-stream edges join equal
    times. Degrees use incoming edges only, so suffixes cannot change them.
    Speaker embeddings index local speakers in order of first appearance.
    """

    def __init__(self, meld):
        super().__init__()
        self.meld = meld
        self.text = nn.Linear(600 if meld else 1024, 100)
        self.sequence = nn.LSTM(100, 100, batch_first=True)
        self.audio = nn.Linear(300 if meld else 1582, 100)
        self.visual = nn.Linear(342, 100)
        self.speaker = nn.Embedding(32, 100)
        self.core = GCNIIBackbone(100, 4, 0.4, 0.5, 0.1)
        self.head = nn.Sequential(nn.Dropout(0.4), nn.Linear(600, 7 if meld else 6))

    @staticmethod
    def adjacency(x, valid):
        n = valid.size(1) // 3
        idx = torch.arange(3 * n, device=x.device)
        time = idx % n
        mod = idx // n
        links = ((time[:, None] >= time) & (mod[:, None] == mod)) | (time[:, None] == time)
        unit = F.normalize(x, dim=-1, eps=1e-8)
        cos = unit @ unit.transpose(1, 2)
        sim = 1 - torch.acos(cos.clamp(-0.99999, 0.99999)) / math.pi
        edge = sim * (links & valid[:, :, None] & valid[:, None, :])
        scale = edge.sum(-1).clamp_min(1e-8).rsqrt()
        return edge * scale[:, :, None] * scale[:, None, :]

    def forward(self, **kwargs):
        suffix = "" if self.meld else "_features"
        text, audio, visual = (kwargs[k + suffix] for k in ("text", "audio", "visual"))
        speakers = kwargs["speakers" if self.meld else "speaker_ids_int"]
        mask = kwargs["mask" if self.meld else "attention_mask"]
        same = (speakers[:, :, None] == speakers[:, None, :]) & mask[:, None, :]
        first = mask & ~same.tril(-1).any(-1)
        number = (same & first[:, None, :]).long().argmax(-1)
        local = (first.long().cumsum(-1) - 1).gather(1, number).masked_fill(~mask, 0)
        t = self.sequence(self.text(text))[0] + self.speaker(local)
        av = [mask & a.ne(0).any(-1) if self.meld else mask for a in (audio, visual)]
        valid = torch.cat([mask, *av], 1)
        x = torch.cat([t, F.relu(self.audio(audio)), F.relu(self.visual(visual))], 1)
        x = x.masked_fill(~valid[..., None], 0.)
        out = self.core(x, self.adjacency(x, valid))
        fused = torch.cat((x, out), -1) * valid[..., None]
        return self.head(torch.cat(fused.chunk(3, 1), -1)) * mask[..., None]


def build(mode, meld, seed):
    if mode != "mmgcn_prefix":
        return controls.build(mode, meld, seed)
    if type(meld) is not bool or type(seed) is not int or seed not in SEEDS:
        raise ValueError("Unregistered graph control")
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        return PrefixFusion(meld).float()
