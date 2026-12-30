"""Compact TFLite-Micro-friendly audio student architectures for BioCASE v2.8.0.

All architectures emit ONLY TFLM-native INT8 operators (zero RELU_0_TO_1, zero dynamic ops),
support single-window encoder export [1, C, H, W] -> [1, D], and pair cleanly with gated
attention MIL head [1, N_w, D] -> [1, 3].

Included families:
  - ResidualDSCNN: wider/deeper residual depthwise-separable CNN (zero SE / zero HARD_SWISH).
  - BioCASENet: custom lightweight inverted-residual audio CNN with asymmetric frequency/time
    downsampling designed for BioCASE spectrograms (Quelea/Weaver/Bulbul harmonics).
"""
from __future__ import annotations

from typing import Any


def _require_torch() -> tuple[Any, Any]:
    try:
        import torch
        import torch.nn as nn
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("PyTorch is required to instantiate compact student models.") from exc
    return torch, nn


def build_residual_dscnn_student(
    *,
    in_chans: int = 3,
    num_targets: int = 3,
    base_width: int = 96,
    dropout: float = 0.2,
    attn_hidden: int = 64,
    emb_dim: int = 256,
) -> Any:
    """Residual DS-CNN with gated attention MIL. Strictly uses CONV_2D, DEPTHWISE_CONV_2D, ADD, RELU6, MEAN."""
    torch, nn = _require_torch()

    class _ResDSBlock(nn.Module):
        def __init__(self, c_in: int, c_out: int, stride: tuple[int, int] = (1, 1)) -> None:
            super().__init__()
            self.use_res = (c_in == c_out and stride == (1, 1))
            self.dw = nn.Conv2d(c_in, c_in, 3, stride=stride, padding=1, groups=c_in, bias=False)
            self.bn1 = nn.BatchNorm2d(c_in)
            self.act1 = nn.ReLU6(inplace=False)
            self.pw = nn.Conv2d(c_in, c_out, 1, bias=False)
            self.bn2 = nn.BatchNorm2d(c_out)
            self.act2 = nn.ReLU6(inplace=False)

        def forward(self, x: Any) -> Any:
            y = self.act1(self.bn1(self.dw(x)))
            y = self.bn2(self.pw(y))
            if self.use_res:
                y = y + x
            return self.act2(y)

    class _ResDSCNNMIL(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            w1 = base_width // 2
            w2 = base_width
            w3 = int(base_width * 1.5)
            w4 = base_width * 2
            self.encoder = nn.Sequential(
                nn.Conv2d(in_chans, w1, 3, stride=(2, 2), padding=1, bias=False),
                nn.BatchNorm2d(w1),
                nn.ReLU6(inplace=False),
                _ResDSBlock(w1, w1, stride=(1, 1)),
                _ResDSBlock(w1, w2, stride=(2, 2)),
                _ResDSBlock(w2, w2, stride=(1, 1)),
                _ResDSBlock(w2, w3, stride=(2, 2)),
                _ResDSBlock(w3, w3, stride=(1, 1)),
                _ResDSBlock(w3, w4, stride=(2, 2)),
                _ResDSBlock(w4, w4, stride=(1, 1)),
                nn.Conv2d(w4, emb_dim, 1, bias=False),
                nn.BatchNorm2d(emb_dim),
                nn.ReLU6(inplace=False),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
            )
            self.emb_dim = emb_dim
            self.attn = nn.Sequential(nn.Linear(emb_dim, attn_hidden), nn.Tanh(), nn.Linear(attn_hidden, 1))
            self.drop = nn.Dropout(dropout)
            self.head = nn.Linear(emb_dim, num_targets)

        def forward_windows(self, x: Any) -> Any:
            b, n, c, h, w = x.shape
            return self.encoder(x.reshape(b * n, c, h, w)).reshape(b, n, -1)

        def forward_mil_head(self, emb: Any) -> Any:
            raw_a = self.attn(emb).squeeze(-1)
            w = torch.softmax(raw_a, dim=1)
            pooled = (emb * w.unsqueeze(-1)).sum(dim=1)
            return self.head(self.drop(pooled))

        def forward(self, x: Any, valid_mask: Any = None) -> tuple[Any, Any]:
            emb = self.forward_windows(x)
            raw_a = self.attn(emb).squeeze(-1)
            if valid_mask is not None:
                raw_a = raw_a.masked_fill(~valid_mask.bool(), -1e9)
            w = torch.softmax(raw_a, dim=1)
            pooled = (emb * w.unsqueeze(-1)).sum(dim=1)
            return self.head(self.drop(pooled)), w

    return _ResDSCNNMIL().float()


def build_biocase_net_student(
    *,
    in_chans: int = 3,
    num_targets: int = 3,
    width_mult: float = 1.0,
    dropout: float = 0.2,
    attn_hidden: int = 64,
    emb_dim: int = 320,
) -> Any:
    """Custom BioCASENet: asymmetric freq/time inverted-residual CNN tailored for bird spectrograms.

    Preserves higher frequency resolution in early stages (important for distinguishing narrowband
    Red-billed Quelea vs Village Weaver harmonics) while keeping every op strictly TFLM-native
    (CONV_2D, DEPTHWISE_CONV_2D, ADD, RELU6, MEAN, PAD, RESHAPE — zero HARD_SWISH, zero RELU_0_TO_1).
    """
    torch, nn = _require_torch()

    def _c(ch: int) -> int:
        return max(16, int(round((ch * width_mult) / 8.0)) * 8)

    class _InvResBlock(nn.Module):
        def __init__(self, c_in: int, c_out: int, expand: int, stride: tuple[int, int], k: tuple[int, int] = (3, 3)) -> None:
            super().__init__()
            self.use_res = (c_in == c_out and stride == (1, 1))
            mid = c_in * expand
            pad = (k[0] // 2, k[1] // 2)
            layers = []
            if expand != 1:
                layers.extend([
                    nn.Conv2d(c_in, mid, 1, bias=False),
                    nn.BatchNorm2d(mid),
                    nn.ReLU6(inplace=False),
                ])
            layers.extend([
                nn.Conv2d(mid, mid, k, stride=stride, padding=pad, groups=mid, bias=False),
                nn.BatchNorm2d(mid),
                nn.ReLU6(inplace=False),
                nn.Conv2d(mid, c_out, 1, bias=False),
                nn.BatchNorm2d(c_out),
            ])
            self.block = nn.Sequential(*layers)

        def forward(self, x: Any) -> Any:
            y = self.block(x)
            return x + y if self.use_res else y

    class _BioCASENetMIL(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            c0, c1, c2, c3, c4 = _c(32), _c(48), _c(64), _c(128), _c(192)
            self.encoder = nn.Sequential(
                # Keep full frequency resolution on stem; downsample time first (stride 1x2)
                nn.Conv2d(in_chans, c0, (3, 3), stride=(1, 2), padding=1, bias=False),
                nn.BatchNorm2d(c0),
                nn.ReLU6(inplace=False),
                _InvResBlock(c0, c1, expand=2, stride=(2, 2), k=(3, 3)),
                _InvResBlock(c1, c1, expand=3, stride=(1, 1), k=(3, 3)),
                # Asymmetric spectral-temporal block (5x3 captures harmonic stacks)
                _InvResBlock(c1, c2, expand=3, stride=(2, 2), k=(5, 3)),
                _InvResBlock(c2, c2, expand=3, stride=(1, 1), k=(3, 3)),
                _InvResBlock(c2, c3, expand=4, stride=(2, 2), k=(3, 3)),
                _InvResBlock(c3, c3, expand=4, stride=(1, 1), k=(3, 5)),
                _InvResBlock(c3, c4, expand=4, stride=(2, 2), k=(3, 3)),
                _InvResBlock(c4, c4, expand=3, stride=(1, 1), k=(3, 3)),
                nn.Conv2d(c4, emb_dim, 1, bias=False),
                nn.BatchNorm2d(emb_dim),
                nn.ReLU6(inplace=False),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
            )
            self.emb_dim = emb_dim
            self.attn = nn.Sequential(nn.Linear(emb_dim, attn_hidden), nn.Tanh(), nn.Linear(attn_hidden, 1))
            self.drop = nn.Dropout(dropout)
            self.head = nn.Linear(emb_dim, num_targets)

        def forward_windows(self, x: Any) -> Any:
            b, n, c, h, w = x.shape
            return self.encoder(x.reshape(b * n, c, h, w)).reshape(b, n, -1)

        def forward_mil_head(self, emb: Any) -> Any:
            raw_a = self.attn(emb).squeeze(-1)
            w = torch.softmax(raw_a, dim=1)
            pooled = (emb * w.unsqueeze(-1)).sum(dim=1)
            return self.head(self.drop(pooled))

        def forward(self, x: Any, valid_mask: Any = None) -> tuple[Any, Any]:
            emb = self.forward_windows(x)
            raw_a = self.attn(emb).squeeze(-1)
            if valid_mask is not None:
                raw_a = raw_a.masked_fill(~valid_mask.bool(), -1e9)
            w = torch.softmax(raw_a, dim=1)
            pooled = (emb * w.unsqueeze(-1)).sum(dim=1)
            return self.head(self.drop(pooled)), w

    return _BioCASENetMIL().float()
