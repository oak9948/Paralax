"""Pick the torch device for this machine: NVIDIA CUDA, Apple Silicon MPS, or CPU.

The pipeline was written for NVIDIA cards and asked ``torch.cuda.is_available()``
directly, so on a Mac every model ran on the CPU. Everything that picks a
device now asks here instead. On a CUDA machine nothing changes: CUDA is
still picked first.

Env knobs:
  FRC_DEVICE      force a device: ``cuda``, ``mps`` or ``cpu`` (default: auto)
  FRC_USE_MPS     ``0`` never picks MPS on auto (default ``1``)
  FRC_YOLO_DEVICE device for the YOLO / RT-DETR detectors (default: same as
                  ``best_device()``; ``cpu`` if an ultralytics op misbehaves on MPS)

On MPS, ``PYTORCH_ENABLE_MPS_FALLBACK=1`` (set by ``scripts/mac/env.sh``) lets
an op MPS doesn't implement run on the CPU instead of raising.
"""
from __future__ import annotations

import os

_VALID = ("cuda", "mps", "cpu")


def _torch():
    try:
        import torch
        return torch
    except Exception:  # pragma: no cover - torch missing
        return None


def mps_available() -> bool:
    torch = _torch()
    if torch is None:
        return False
    try:
        return bool(torch.backends.mps.is_available())
    except Exception:
        return False


def cuda_available() -> bool:
    torch = _torch()
    if torch is None:
        return False
    try:
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def best_device() -> str:
    """``"cuda"``, ``"mps"`` or ``"cpu"``: forced by ``FRC_DEVICE``, else the best available."""
    forced = (os.environ.get("FRC_DEVICE") or "").strip().lower()
    if forced:
        if forced not in _VALID:
            raise ValueError(f"FRC_DEVICE={forced!r}: expected one of {_VALID}")
        if forced == "cuda" and not cuda_available():
            raise RuntimeError("FRC_DEVICE=cuda but CUDA is not available")
        if forced == "mps" and not mps_available():
            raise RuntimeError("FRC_DEVICE=mps but MPS is not available")
        return forced
    if cuda_available():
        return "cuda"
    if os.environ.get("FRC_USE_MPS", "1") not in ("0", "false", "False") and mps_available():
        return "mps"
    return "cpu"


def is_accelerated(device=None) -> bool:
    """True on a GPU (CUDA or MPS)."""
    return str(device if device is not None else best_device()).split(":")[0] in ("cuda", "mps")


def autocast_device_type(device) -> str:
    """The ``torch.autocast`` device_type for a device string: cuda, mps or cpu."""
    kind = str(device).split(":")[0]
    return kind if kind in ("cuda", "mps") else "cpu"


def empty_cache(device=None) -> None:
    """Release cached allocator memory on whichever GPU is in use (no-op on CPU)."""
    torch = _torch()
    if torch is None:
        return
    kind = str(device if device is not None else best_device()).split(":")[0]
    try:
        if kind == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif kind == "mps" and mps_available():
            torch.mps.empty_cache()
    except Exception:
        pass


def yolo_device():
    """The ``device=`` argument for ultralytics: ``0`` on CUDA, ``"mps"`` or ``"cpu"``."""
    forced = (os.environ.get("FRC_YOLO_DEVICE") or "").strip().lower()
    kind = forced or best_device()
    if kind.startswith("cuda"):
        return 0 if kind == "cuda" else kind
    return kind


_ULTRALYTICS_PATCHED = False


def patch_ultralytics_default_device() -> bool:
    """Make every ultralytics predict default to the MPS device on a Mac.

    Ultralytics picks CUDA when it can and otherwise the CPU; it never picks
    MPS by itself. The app calls its YOLO / RT-DETR models in dozens of
    places without a ``device=``, so rather than edit each call this wraps
    ``Model.predict`` to add ``device=`` when the caller left it out. A
    caller that passes ``device=`` keeps it. Does nothing on CUDA or CPU.
    Returns True if the patch is (now) installed."""
    global _ULTRALYTICS_PATCHED
    if _ULTRALYTICS_PATCHED:
        return True
    dev = yolo_device()
    if dev != "mps":
        return False
    try:
        from ultralytics.engine.model import Model
    except Exception:
        return False
    original = Model.predict

    def predict(self, source=None, stream=False, predictor=None, **kwargs):
        kwargs.setdefault("device", dev)
        return original(self, source, stream, predictor, **kwargs)

    predict.__wrapped__ = original  # type: ignore[attr-defined]
    Model.predict = predict
    _ULTRALYTICS_PATCHED = True
    return True
