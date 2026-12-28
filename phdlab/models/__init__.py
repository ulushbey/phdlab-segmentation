"""Model factory shared by training, efficiency measurement and tests."""
from __future__ import annotations

import segmentation_models_pytorch as smp

from .frequency import FREQ_KINDS  # noqa: F401
from .phd import PHDSeg

SMP_DECODERS = {"unet": "Unet", "fpn": "FPN", "segformer": "Segformer", "upernet": "UPerNet"}
EXTERNAL_DECODERS = ("emcad", "gcascade")  # official code, cloned separately (see models/external.py)
DECODERS = ("phd",) + tuple(SMP_DECODERS) + EXTERNAL_DECODERS


def build_model(encoder: str, decoder: str, weights="imagenet", freq: str = "none", tau: float = 0.25,
                phd_opts: dict | None = None, img_size: int = 256, deep_supervision: bool = False):
    """encoder: SMP encoder name (resnet50, mit_b2, tu-pvt_v2_b2, tu-convnext_tiny);
    decoder: phd | unet | fpn | segformer | upernet | emcad | gcascade."""
    weights = None if weights in (None, "none", "None") else weights
    if decoder == "phd":
        return PHDSeg(encoder, weights, freq=freq, freq_tau=tau, **(phd_opts or {}))
    if freq not in (None, "none"):
        raise ValueError("frequency modules are only wired into PHDSeg")
    if decoder in EXTERNAL_DECODERS:
        from .external import ExternalDecoderSeg
        return ExternalDecoderSeg(encoder, weights, decoder, img_size=img_size, deep_supervision=deep_supervision)
    if deep_supervision:
        raise ValueError("deep supervision is only wired into the external decoders")
    cls = getattr(smp, SMP_DECODERS[decoder])
    return cls(encoder_name=encoder, encoder_weights=weights, classes=1, activation=None)


def encoder_of(model):
    return model.encoder
