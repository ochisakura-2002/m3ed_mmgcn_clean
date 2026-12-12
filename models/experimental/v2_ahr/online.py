"""AHR readout on CHAIN04 stream validation, observation and state management."""
from dataclasses import dataclass
from hashlib import sha256
import json

import torch

from models.experimental.multidag_cl_design006_pair_moment import strict_scan
from models.experimental.multidag_cl_design007_ecml import DeploymentOutput, coefficients, readout
from models.multidag_cl.graph_core_variants.common import row_operator
from scripts.runtime.multidag_cl_chain04.integration import PTrack, StreamState, _batch_evidence
from .model import AHRModel


class AHROnline(PTrack):
    """Inherited scan/step check inputs and call only the overrides below."""
    def __init__(self, candidate):
        if not isinstance(candidate, AHRModel):
            raise TypeError("AHR model required")
        super().__init__(candidate.base)
        self.candidate = candidate

    def _eval(self):
        super()._eval()
        if (self.candidate.training or self.candidate.anchor.training
                or self.candidate.anchor.weight.dtype != torch.float32
                or self.candidate.anchor.weight.device != self.weight.device):
            raise ValueError("eval FP32 AHR required")

    def _dense(self, inputs, observe):
        output = self.candidate(**inputs)
        if not observe:
            return output
        valid, _, assigned, visible = self._batch(inputs, observe)
        x = output.layer_states[0]
        initial = x[..., None, :] * assigned[..., None]
        tracks = self._dense_tracks(initial, row_operator(output.adjacency, valid, self_terms=True))
        return output, _batch_evidence(x, tracks, strict_scan(initial, valid),
                                       torch.cat(tuple(coefficients(valid, x.dtype)), -1), valid,
                                       visible, assigned, inputs["speaker_ids_int"], inputs["lengths"])

    def _scan_h0(self, h0, valid, first, assigned, *, observe=False):
        initial = h0[..., None, :] * assigned[..., None]
        history = strict_scan(initial, valid)
        coeff = torch.cat(tuple(coefficients(valid, h0.dtype)), -1)
        tracks = history + coeff[..., None, :, None] * initial.unsqueeze(-2)
        blocks = [readout(layer, tracks[..., i, :], first) * valid[..., None]
                  for i, layer in enumerate(self.model.graph_core.readouts)]
        logits = self.candidate.readout(h0, torch.cat([h0, *blocks], -1), coeff) * valid[..., None]
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite scan result")
        result = DeploymentOutput(logits, logits.softmax(-1), valid)
        return (result, tracks, history, coeff) if observe else result

    def _step_h0(self, state, x, slot, *, observe=False):
        first = x.new_tensor(slot == 0, dtype=torch.bool)
        initial = torch.stack((x * first, x * ~first))
        strict = torch.zeros_like(initial)
        coeff, inv = 1., 1. / (1 + state.count)
        mixed_rows, strict_rows, diagonal, blocks = [], [], [], [x]
        for i, layer in enumerate(self.model.graph_core.readouts):
            strict = inv * (state.sums[i] + strict)
            coeff = inv * coeff + self.model.graph_core.initial_residual
            mixed = strict + coeff * initial
            diagonal.append(coeff)
            mixed_rows.append(mixed)
            blocks.append(readout(layer, mixed, first))
            if observe:
                strict_rows.append(strict)
        c = x.new_tensor(diagonal)
        logits = self.candidate.readout(x, torch.cat(blocks), c)
        sums = state.sums + torch.stack([initial, *mixed_rows[:3]])
        if observe:
            return logits, sums, torch.stack(mixed_rows, 1), torch.stack(strict_rows, 1), c
        return logits, sums

    @torch.inference_mode()
    def details(self, evidence):
        """Optional re-read of an Evidence observation. No state advancement."""
        self._eval()
        x, valid = evidence.h0, evidence.valid
        first = evidence.speaker_slot == 0
        blocks = [readout(layer, evidence.track_states[..., i, :], first)
                  for i, layer in enumerate(self.model.graph_core.readouts)]
        _, details = self.candidate.readout(x, torch.cat([x, *blocks], -1), evidence.current_coeff,
                                            observe=True)
        return {key: value * valid[..., None] for key, value in details.items()}


@dataclass(frozen=True)
class Session:
    stream_id: str
    model_hash: str
    state: StreamState
    owner: tuple

    @classmethod
    def start(cls, adapter, stream_id):
        if not isinstance(stream_id, str) or not stream_id:
            raise ValueError("invalid stream id")
        adapter._eval()
        digest = sha256()
        for name, item in sorted(adapter.candidate.state_dict().items()):
            digest.update(name.encode())
            digest.update(item.detach().cpu().contiguous().numpy().tobytes() if torch.is_tensor(item)
                          else json.dumps(item, sort_keys=True).encode())
        return cls(stream_id, digest.hexdigest(), adapter.initial_state(), cls._versions(adapter))

    @staticmethod
    def _versions(adapter):
        return tuple((id(p), p._version) for p in adapter.candidate.parameters())

    def advance(self, adapter, *, stream_id, model_hash, sequence, **turn):
        if (not self.stream_id or not self.model_hash or stream_id != self.stream_id
                or model_hash != self.model_hash or type(sequence) is not int or sequence != self.state.count
                or self._versions(adapter) != self.owner):
            raise ValueError("wrong stream, deployment or sequence")
        logits, state = adapter.step(self.state, **turn)
        return logits, Session(self.stream_id, self.model_hash, state, self.owner)
