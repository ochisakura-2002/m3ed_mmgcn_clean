"""S00-02 isolated CPU Step. The training tree and all its parameters remain native."""
from functools import partial
from types import SimpleNamespace

import torch

from models.multidag_cl.deep_integrated_003.model import PRODUCT, ResidualEncoder
from scripts.runtime.multidag_cl_chain04.integration import PTrack
from .online import AHROnline


# One fixed reduction schedule per input width. No dependence on values, t or batch length.
BLOCKS = {1582: (384, 384, 384, 215, 215), 342: (342,), 1024: (384, 320, 320)}


def ordered_affine(layer, x):
    """Single FP32 feature vector, one traversal of each input coefficient."""
    if (not torch.is_inference_mode_enabled() or layer.training or x.ndim != 1
            or x.device.type != "cpu" or x.dtype != torch.float32
            or layer.weight.device != x.device or layer.weight.dtype != x.dtype
            or layer.bias.dtype != x.dtype or layer.in_features != x.numel()):
        raise ValueError("ordered affine requires native FP32 CPU Step inference")
    result = layer.bias.clone()
    # Contiguous columns are temporary workspace. No packed weights or sample cache.
    columns = layer.weight.t().contiguous()
    for values, tile in zip(x.split(BLOCKS[x.numel()]), columns.split(BLOCKS[x.numel()])):
        part = torch.zeros_like(result)
        # tolist only conveys an exactly representable FP32 alpha to ATen add_.
        # Products, partial sums and block additions are all evaluated in FP32.
        for alpha, column in zip(values.tolist(), tile.unbind(0)):
            part.add_(column, alpha=alpha)
        result.add_(part)
    return result


def _encoder_view(encoder):
    # Reuse the frozen residual computation with a different first affine only.
    view = SimpleNamespace(input=partial(ordered_affine, encoder.input), input_norm=encoder.input_norm,
                           down=encoder.down, up=encoder.up, output_norm=encoder.output_norm,
                           factor=encoder.factor)
    return partial(ResidualEncoder.forward, view)


class _Turn(PTrack):
    """Brief facade for PTrack.step. No mutation of modules, parameters or global hooks."""
    def __init__(self, owner):
        base = owner.model
        if base.arm != PRODUCT or owner.weight.device.type != "cpu":
            raise ValueError("CPU P-Track only")
        self.model = SimpleNamespace(classifier=base.classifier, interaction=base.interaction,
                                     encoders={k: _encoder_view(e) for k, e in base.encoders.items()})
        self._eval = owner._eval
        self._step_h0 = owner._step_h0


class OrderedCPU(AHROnline):
    """Explicit CPU evaluation path only. Dense and Scan are inherited unchanged."""
    def step(self, state, *, speaker_id, text_features, audio_features, visual_features,
             availability=None, active_modalities=None, observe=False):
        return _Turn(self).step(state, speaker_id=speaker_id, text_features=text_features,
                                audio_features=audio_features, visual_features=visual_features,
                                availability=availability, active_modalities=active_modalities, observe=observe)
