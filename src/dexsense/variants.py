"""Named ablation variants for experiment A (see docs/ablation_plan.md). Proprio is in every variant."""

from __future__ import annotations

VARIANTS: dict[str, dict] = {
    "proprio":               {"modalities": ("proprio",)},
    "vision":                {"modalities": ("proprio", "vision")},
    "imu":                   {"modalities": ("proprio", "imu")},
    "tactile":               {"modalities": ("proprio", "tactile")},
    "vision_imu":            {"modalities": ("proprio", "vision", "imu")},
    "vision_tactile":        {"modalities": ("proprio", "vision", "tactile")},
    "tactile_imu":           {"modalities": ("proprio", "tactile", "imu")},
    "all":                   {"modalities": ("proprio", "vision", "imu", "tactile")},
    "privileged":            {"modalities": ("proprio", "privileged")},
    # sub-ablations
    "tactile_normal":        {"modalities": ("proprio", "tactile"), "tactile_channels": 1},
    "all_tactile_normal":    {"modalities": ("proprio", "vision", "imu", "tactile"), "tactile_channels": 1},
    "proprio_no_target":     {"modalities": ("proprio",), "proprio_targets": False},
    "tactile_no_target":     {"modalities": ("proprio", "tactile"), "proprio_targets": False},
    # one model for all subsets
    "all_dropout":           {"modalities": ("proprio", "vision", "imu", "tactile"), "modality_dropout": 0.3},
}

MAIN = ["proprio", "vision", "imu", "tactile", "vision_imu", "vision_tactile", "tactile_imu", "all", "privileged"]


def get(name: str) -> dict:
    v = {"tactile_channels": 3, "proprio_targets": True, "modality_dropout": 0.0, **VARIANTS[name]}
    v["name"] = name
    return v
