"""Runtime configuration for the YOLOv8 uncertainty extension."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any


@dataclass(frozen=True)
class UncertaintyConfig:
    """Small config object kept outside Ultralytics' strict cfg parser."""

    aleatoric_enabled: bool = True
    aleatoric_in_assigner: bool = True
    aleatoric_lambda: float = 1.0
    aleatoric_gamma: float = 1.0
    aleatoric_mode: str = "quality"
    append_uncertainty: bool = True
    uncertainty_nms: bool = True
    mc_samples: int = 1
    mc_dropout_p: float = 0.10
    normalize_epistemic: bool = True


_CONFIG = UncertaintyConfig()


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def get_uncertainty_config() -> UncertaintyConfig:
    """Return the active uncertainty config."""

    return _CONFIG


def set_uncertainty_config(**kwargs: Any) -> UncertaintyConfig:
    """Update and return the active uncertainty config."""

    global _CONFIG
    clean = {k: v for k, v in kwargs.items() if v is not None}
    if clean:
        if "mc_samples" in clean:
            clean["mc_samples"] = max(1, int(clean["mc_samples"]))
        if "mc_dropout_p" in clean:
            clean["mc_dropout_p"] = float(clean["mc_dropout_p"])
        if "aleatoric_lambda" in clean:
            clean["aleatoric_lambda"] = float(clean["aleatoric_lambda"])
        if "aleatoric_gamma" in clean:
            clean["aleatoric_gamma"] = float(clean["aleatoric_gamma"])
        if "aleatoric_mode" in clean:
            clean["aleatoric_mode"] = str(clean["aleatoric_mode"])
        if "uncertainty_nms" in clean:
            clean["uncertainty_nms"] = _as_bool(clean["uncertainty_nms"])
        _CONFIG = replace(_CONFIG, **clean)
    return _CONFIG
