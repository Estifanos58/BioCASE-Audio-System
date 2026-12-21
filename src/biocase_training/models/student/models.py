"""Deployment student architecture (configurable DS-CNN) kept separate from research teacher."""

from __future__ import annotations

from typing import Any

from biocase_training.mil.pooling import build_torch_mil_head


def build_dscnn_student(
    n_mels: int = 40,
    num_targets: int = 3,
    width: int = 48,
    num_blocks: int = 3,
    pooling_mode: str = "mean",
    dropout: float = 0.15,
) -> Any:
    """Build a compact depthwise-separable CNN (DS-CNN) deployment student.

    Produces per-window logits [B, N, 3] and bag-pooled logits [B, 3] with independent sigmoid heads.
    Hardware target, sample rate (16 kHz / 32 kHz), and window length remain configurable until
    Phase 9 hardware decision gate is approved.
    """
    import torch
    import torch.nn as nn

    class _DSBlock(nn.Module):
        def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False),
                nn.BatchNorm2d(in_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    class _DSCNNStudent(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            layers: list[nn.Module] = [
                nn.Conv2d(1, width, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(inplace=True),
            ]
            ch = width
            for i in range(max(1, int(num_blocks))):
                out_ch = min(width * 2, ch * 2) if i == 1 else ch
                layers.append(_DSBlock(ch, out_ch, stride=2 if i == 0 else 1))
                ch = out_ch
            self.backbone = nn.Sequential(*layers)
            self.pool_hw = nn.AdaptiveAvgPool2d((1, 1))
            self.emb_dim = ch
            self.mil_head = build_torch_mil_head(
                input_dim=ch,
                num_targets=num_targets,
                mode=pooling_mode,
                hidden_dim=min(64, ch),
                dropout=dropout,
            )

        def forward_windows(
            self,
            specs: torch.Tensor,
            valid_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            # specs: [B, N, n_mels, n_frames] -> embeddings [B, N, C]
            b, n, f, t = specs.shape
            if valid_mask is None:
                h = self.pool_hw(self.backbone(specs.reshape(b * n, 1, f, t))).flatten(1)
                return h.reshape(b, n, self.emb_dim)

            mask = valid_mask.to(device=specs.device, dtype=torch.bool)
            if mask.shape != (b, n):
                raise ValueError(f"Expected valid_mask shape {(b, n)}, got {tuple(mask.shape)}.")
            flat_mask = mask.reshape(b * n)
            if bool(flat_mask.all()):
                h = self.pool_hw(self.backbone(specs.reshape(b * n, 1, f, t))).flatten(1)
                return h.reshape(b, n, self.emb_dim)
            if not bool(flat_mask.any()):
                return specs.new_zeros((b, n, self.emb_dim))

            valid_idx = flat_mask.nonzero(as_tuple=False).squeeze(-1)
            valid_x = specs.reshape(b * n, 1, f, t).index_select(0, valid_idx)
            valid_emb = self.pool_hw(self.backbone(valid_x)).flatten(1)
            out = torch.zeros((b * n, self.emb_dim), dtype=valid_emb.dtype, device=valid_emb.device)
            out = out.index_copy(0, valid_idx, valid_emb)
            return out.reshape(b, n, self.emb_dim)

        def forward_window_logits(
            self,
            specs: torch.Tensor,
            valid_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            # specs: [B, N, n_mels, n_frames] -> per-window logits [B, N, num_targets]
            win_emb = self.forward_windows(specs, valid_mask=valid_mask)
            logits = self.mil_head.classifier(win_emb)
            if valid_mask is not None:
                mask = valid_mask.to(device=logits.device, dtype=torch.bool).unsqueeze(-1)
                logits = torch.where(mask, logits, logits.new_zeros(()))
            return logits

        def forward(
            self,
            specs: torch.Tensor,
            valid_mask: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            emb = self.forward_windows(specs, valid_mask=valid_mask)
            return self.mil_head(emb, valid_mask=valid_mask)

    return _DSCNNStudent()
