"""Named ablation variants for experiment A (see docs/ablation_plan.md). Proprio is in every variant."""

from __future__ import annotations

# tactile encoder settings (kwargs of models.fusion.TactileEnc)
REG = {"kind": "mlp", "hidden": 32, "taxel_drop": 0.2, "finger_drop": 0.1, "token_drop": 0.2}
POOL = {"kind": "pool", "hidden": 32, "taxel_drop": 0.1, "finger_drop": 0.1, "token_drop": 0.1}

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
    # tactile regularization (tactile variants overfit: best epoch 2-6, see Results 1/2)
    "proprio_reg":           {"modalities": ("proprio",), "weight_decay": 1e-2},   # control for tactile_reg
    "tactile_reg":           {"modalities": ("proprio", "tactile"), "tactile": REG, "weight_decay": 1e-2},
    "tactile_pool":          {"modalities": ("proprio", "tactile"), "tactile": POOL, "weight_decay": 1e-2},
    "tactile_imu_reg":       {"modalities": ("proprio", "tactile", "imu"), "tactile": REG, "weight_decay": 1e-2},
    "tactile_imu_pool":      {"modalities": ("proprio", "tactile", "imu"), "tactile": POOL, "weight_decay": 1e-2},
    # wrist force/torque; every variant in this block uses the same weight decay (baseline: proprio_reg)
    "ft_reg":                {"modalities": ("proprio", "ft"), "weight_decay": 1e-2},
    "tactile_ft_reg":        {"modalities": ("proprio", "tactile", "ft"), "tactile": REG, "weight_decay": 1e-2},
    # same without commanded targets: proprio = joint pos/vel + mount pos, no tracking error = no implicit force
    "proprio_nt_reg":        {"modalities": ("proprio",), "proprio_targets": False, "weight_decay": 1e-2},
    "tactile_nt_reg":        {"modalities": ("proprio", "tactile"), "proprio_targets": False, "tactile": REG,
                              "weight_decay": 1e-2},
    "ft_nt_reg":             {"modalities": ("proprio", "ft"), "proprio_targets": False, "weight_decay": 1e-2},
    "tactile_ft_nt_reg":     {"modalities": ("proprio", "tactile", "ft"), "proprio_targets": False, "tactile": REG,
                              "weight_decay": 1e-2},
    # one model for all subsets
    "all_dropout":           {"modalities": ("proprio", "vision", "imu", "tactile"), "modality_dropout": 0.3},
}

MAIN = ["proprio", "vision", "imu", "tactile", "vision_imu", "vision_tactile", "tactile_imu", "all", "privileged"]


def get(name: str) -> dict:
    v = {"tactile_channels": 3, "proprio_targets": True, "modality_dropout": 0.0, "tactile": None,
         "weight_decay": 1e-4, **VARIANTS[name]}
    v["name"] = name
    return v
