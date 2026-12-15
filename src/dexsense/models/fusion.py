"""Late-temporal fusion model: one encoder per modality -> 50 Hz token per modality -> concat -> GRU.

Same architecture for every ablation variant; a variant only changes which encoders exist.
With `modality_dropout > 0` all encoders exist and whole modalities are randomly zeroed per sample
during training (a learned "missing" vector replaces them, plus a presence bit), so one model can be
evaluated on every subset.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

D = 64          # per-modality token size
H = 128         # GRU hidden size


class ProprioEnc(nn.Module):
    def __init__(self, d_in: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, D), nn.GELU(), nn.Linear(D, D))

    def forward(self, x):            # (B, T, d_in)
        return self.net(x)


class TactileEnc(nn.Module):
    """Per-finger encoder over the 4x4 taxel grid, then mix the 4 fingers.

    kind "mlp":  shared per-finger MLP on the flattened grid (default, 16*C inputs per finger).
    kind "pool": PointNet-style - a tiny MLP per taxel (channels + grid coordinates), mean+max pooled
                 per finger; few parameters and invariant to which taxel is touched.
    Regularization (training only): `taxel_drop` zeroes single taxels, `finger_drop` whole fingers
    (one mask per sample, constant over time), `token_drop` is dropout on the output token.
    """

    def __init__(self, channels: int, kind: str = "mlp", hidden: int = 64, taxel_drop: float = 0.0,
                 finger_drop: float = 0.0, token_drop: float = 0.0):
        super().__init__()
        self.kind, self.taxel_drop, self.finger_drop = kind, taxel_drop, finger_drop
        if kind == "mlp":
            self.finger = nn.Sequential(nn.Linear(16 * channels, hidden), nn.GELU(), nn.Linear(hidden, 32))
        elif kind == "pool":
            g = torch.linspace(-1, 1, 4)
            self.register_buffer("coords", torch.stack(torch.meshgrid(g, g, indexing="ij"), -1).view(16, 2))
            self.taxel = nn.Sequential(nn.Linear(channels + 2, hidden), nn.GELU(), nn.Linear(hidden, 16))
            self.finger = nn.Sequential(nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 32))
        else:
            raise ValueError(kind)
        self.finger_emb = nn.Parameter(torch.zeros(4, 32))
        self.mix = nn.Sequential(nn.Linear(4 * 32, D), nn.GELU(), nn.Linear(D, D), nn.Dropout(token_drop))

    def forward(self, x):            # (B, T, 4, 16, C), normalized
        B = x.shape[0]
        if self.training and (self.taxel_drop > 0 or self.finger_drop > 0):
            keep = torch.rand(B, 1, 4, 16, 1, device=x.device) >= self.taxel_drop
            keep &= torch.rand(B, 1, 4, 1, 1, device=x.device) >= self.finger_drop
            x = x * keep
        if self.kind == "mlp":
            f = self.finger(x.flatten(3))                                     # (B, T, 4, 32)
        else:
            c = self.coords.expand(*x.shape[:3], 16, 2)
            t = self.taxel(torch.cat([x, c], -1))                             # (B, T, 4, 16, 16)
            f = self.finger(torch.cat([t.mean(3), t.amax(3)], -1))
        return self.mix((f + self.finger_emb).flatten(2))


class ImuEnc(nn.Module):
    """250 Hz -> 50 Hz with strided 1-D convolutions (keeps vibration content up to the filter)."""

    def __init__(self, d_in: int = 30):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(d_in, D, 9, stride=5, padding=4), nn.GELU(),
                                 nn.Conv1d(D, D, 3, padding=1), nn.GELU(), nn.Conv1d(D, D, 1))

    def forward(self, x):            # (B, T250, 30) -> (B, T250/5, D)
        return self.net(x.transpose(1, 2)).transpose(1, 2)


class VisionEnc(nn.Module):
    """Small CNN per 64x64 frame; `index` (T,) holds the frame shown at every 50 Hz step (hold-last)."""

    def __init__(self, index):
        super().__init__()
        self.register_buffer("index", torch.as_tensor(index, dtype=torch.long))
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 5, 2, 2), nn.GELU(), nn.Conv2d(32, 64, 3, 2, 1), nn.GELU(),
            nn.Conv2d(64, 64, 3, 2, 1), nn.GELU(), nn.Conv2d(64, 128, 3, 2, 1), nn.GELU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, D))

    def forward(self, x):            # (B, F, 3, 64, 64)
        B, Fr = x.shape[:2]
        z = self.cnn(x.flatten(0, 1)).view(B, Fr, D)
        return z[:, self.index]


class FusionModel(nn.Module):
    def __init__(self, modalities: tuple[str, ...], proprio_dim: int = 56, tactile_channels: int = 3,
                 modality_dropout: float = 0.0, tactile: dict | None = None, vision_index=None):
        super().__init__()
        self.mods = tuple(modalities)
        self.p_drop = modality_dropout
        enc = {"proprio": lambda: ProprioEnc(proprio_dim), "privileged": lambda: ProprioEnc(13), "ft": lambda: ProprioEnc(6),
               "tactile": lambda: TactileEnc(tactile_channels, **(tactile or {})), "imu": lambda: ImuEnc(),
               "vision": lambda: VisionEnc(vision_index)}
        self.enc = nn.ModuleDict({m: enc[m]() for m in self.mods})
        self.missing = nn.ParameterDict({m: nn.Parameter(torch.zeros(D)) for m in self.mods})
        n = len(self.mods)
        self.inp = nn.Sequential(nn.LayerNorm(n * (D + 1)), nn.Linear(n * (D + 1), H), nn.GELU())
        self.gru = nn.GRU(H, H, batch_first=True)
        self.head = nn.Sequential(nn.Linear(H, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 1))

    def forward(self, x: dict[str, torch.Tensor], present: dict[str, torch.Tensor] | None = None):
        """`present[m]` (B,) bool: modality available; default all present (dropout applied in training)."""
        toks, T = [], None
        B = next(iter(x.values())).shape[0]
        for m in self.mods:
            z = self.enc[m](x[m])                       # (B, T, D)
            T = z.shape[1] if T is None else T
            z = z[:, :T] if z.shape[1] >= T else F.pad(z, (0, 0, 0, T - z.shape[1]), mode="replicate")
            p = torch.ones(B, dtype=torch.bool, device=z.device) if present is None else present[m]
            if self.training and self.p_drop > 0:
                p = p & (torch.rand(B, device=z.device) > self.p_drop)
            pf = p.float()[:, None, None]
            z = pf * z + (1 - pf) * self.missing[m]
            toks += [z, pf.expand(B, z.shape[1], 1)]
        h, _ = self.gru(self.inp(torch.cat(toks, -1)))
        return self.head(h[:, -1]).squeeze(-1)
