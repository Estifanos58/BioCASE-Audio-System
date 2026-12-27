"""Edge-oriented BC-ResNet student architecture (pure PyTorch, TFLite-friendly ops).

Reference concept: Broadcasted Residual Learning for Efficient Keyword Spotting (Kim et al., 2021).
Combines frequency-depthwise 2D convolutions with temporal-1D residual branches broadcast back
over frequency, yielding strong bioacoustic time-frequency modeling at low parameter counts.
"""

from __future__ import annotations

from typing import Any

from biocase_training.mil.pooling import build_torch_mil_head


def build_bcresnet_student(
    in_chans: int = 1,
    num_targets: int = 3,
    tau: int = 4,
    pooling_mode: str = "attention",
    dropout: float = 0.2,
) -> Any:
    """Build a configurable BC-ResNet student operating on [B, N, C, F, T] or [B, N, F, T].

    Returns (bag_logits [B, num_targets], instance_weights [B, N]).
    Also exposes `forward_window_logits()` for aligned per-window knowledge distillation.
    """
    import torch
    import torch.nn as nn

    class _SubSpectralNorm(nn.Module):
        def __init__(self, channels: int, sub_bands: int = 4) -> None:
            super().__init__()
            self.sub_bands = max(1, int(sub_bands))
            self.bn = nn.BatchNorm2d(channels * self.sub_bands)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            b, c, f, t = x.shape
            if self.sub_bands <= 1 or f % self.sub_bands != 0:
                return x
            y = x.reshape(b, c, self.sub_bands, f // self.sub_bands, t)
            y = y.reshape(b, c * self.sub_bands, f // self.sub_bands, t)
            y = self.bn(y)
            return y.reshape(b, c, f, t)

    class _BCResBlock(nn.Module):
        def __init__(
            self,
            in_ch: int,
            out_ch: int,
            stride: tuple[int, int] = (1, 1),
            dilation: tuple[int, int] = (1, 1),
            transition: bool = False,
            sub_bands: int = 4,
        ) -> None:
            super().__init__()
            self.transition = transition
            f_layers: list[nn.Module] = []
            if transition:
                f_layers.extend([
                    nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True),
                ])
            f_layers.extend([
                nn.Conv2d(
                    out_ch,
                    out_ch,
                    kernel_size=(3, 1),
                    stride=stride,
                    padding=(dilation[0], 0),
                    dilation=(dilation[0], 1),
                    groups=out_ch,
                    bias=False,
                ),
                _SubSpectralNorm(out_ch, sub_bands=sub_bands),
            ])
            self.f2 = nn.Sequential(*f_layers)
            self.f1 = nn.Sequential(
                nn.Conv2d(
                    out_ch,
                    out_ch,
                    kernel_size=(1, 3),
                    padding=(0, dilation[1]),
                    dilation=(1, dilation[1]),
                    groups=out_ch,
                    bias=False,
                ),
                nn.BatchNorm2d(out_ch),
                nn.SiLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, kernel_size=1, bias=False),
                nn.Dropout2d(0.1),
            )
            self.act = nn.ReLU(inplace=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            f2_out = self.f2(x)
            # Frequency average pooling -> 1D temporal conv -> broadcast add back to 2D.
            t_in = f2_out.mean(dim=2, keepdim=True)
            f1_out = self.f1(t_in)
            out = f2_out + f1_out
            if not self.transition:
                out = out + x
            return self.act(out)

    class _BCResNetStudent(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            c0 = 16 * tau
            c1 = 8 * tau
            c2 = 12 * tau
            c3 = 16 * tau
            c4 = 20 * tau
            c_head = 32 * tau
            self.stem = nn.Sequential(
                nn.Conv2d(in_chans, c0, kernel_size=(5, 5), stride=(2, 2), padding=(2, 2), bias=False),
                nn.BatchNorm2d(c0),
                nn.ReLU(inplace=True),
            )
            self.stage1 = nn.Sequential(
                _BCResBlock(c0, c1, stride=(1, 1), transition=True),
                _BCResBlock(c1, c1, stride=(1, 1)),
            )
            self.stage2 = nn.Sequential(
                _BCResBlock(c1, c2, stride=(2, 1), dilation=(1, 2), transition=True),
                _BCResBlock(c2, c2, stride=(1, 1), dilation=(1, 2)),
            )
            self.stage3 = nn.Sequential(
                _BCResBlock(c2, c3, stride=(2, 2), dilation=(1, 4), transition=True),
                _BCResBlock(c3, c3, stride=(1, 1), dilation=(1, 4)),
                _BCResBlock(c3, c3, stride=(1, 1), dilation=(1, 4)),
            )
            self.stage4 = nn.Sequential(
                _BCResBlock(c3, c4, stride=(1, 1), dilation=(1, 8), transition=True),
                _BCResBlock(c4, c4, stride=(1, 1), dilation=(1, 8)),
            )
            self.head_conv = nn.Sequential(
                nn.Conv2d(c4, c4, kernel_size=(3, 3), padding=(1, 1), groups=c4, bias=False),
                nn.BatchNorm2d(c4),
                nn.ReLU(inplace=True),
                nn.Conv2d(c4, c_head, kernel_size=1, bias=False),
                nn.BatchNorm2d(c_head),
                nn.ReLU(inplace=True),
            )
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.emb_dim = c_head
            self.mil_head = build_torch_mil_head(
                input_dim=c_head,
                num_targets=num_targets,
                mode=pooling_mode,
                hidden_dim=min(128, c_head),
                dropout=dropout,
            )

        def _normalize_specs(self, specs: torch.Tensor) -> tuple[torch.Tensor, int, int]:
            if specs.ndim == 4:
                b, n, f, t = specs.shape
                return specs.unsqueeze(2), b, n
            if specs.ndim == 5:
                b, n, c, f, t = specs.shape
                return specs, b, n
            raise ValueError(f"Expected 4D [B,N,F,T] or 5D [B,N,C,F,T] tensor, got shape {tuple(specs.shape)}.")

        def forward_windows(self, specs: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
            x, b, n = self._normalize_specs(specs)
            c, f, t = x.shape[2], x.shape[3], x.shape[4]
            flat = x.reshape(b * n, c, f, t)
            if valid_mask is None:
                h = self.stem(flat)
                h = self.stage4(self.stage3(self.stage2(self.stage1(h))))
                emb = self.pool(self.head_conv(h)).flatten(1)
                return emb.reshape(b, n, self.emb_dim)

            mask = valid_mask.to(device=x.device, dtype=torch.bool).reshape(b * n)
            if bool(mask.all()):
                h = self.stem(flat)
                h = self.stage4(self.stage3(self.stage2(self.stage1(h))))
                emb = self.pool(self.head_conv(h)).flatten(1)
                return emb.reshape(b, n, self.emb_dim)
            if not bool(mask.any()):
                return x.new_zeros((b, n, self.emb_dim))
            idx = mask.nonzero(as_tuple=False).squeeze(-1)
            h = self.stem(flat.index_select(0, idx))
            h = self.stage4(self.stage3(self.stage2(self.stage1(h))))
            valid_emb = self.pool(self.head_conv(h)).flatten(1)
            out = torch.zeros((b * n, self.emb_dim), dtype=valid_emb.dtype, device=valid_emb.device)
            out = out.index_copy(0, idx, valid_emb)
            return out.reshape(b, n, self.emb_dim)

        def forward_window_logits(self, specs: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
            win_emb = self.forward_windows(specs, valid_mask=valid_mask)
            logits = self.mil_head.classifier(win_emb)
            if valid_mask is not None:
                mask = valid_mask.to(device=logits.device, dtype=torch.bool).unsqueeze(-1)
                logits = torch.where(mask, logits, logits.new_zeros(()))
            return logits

        def forward(
            self, specs: torch.Tensor, valid_mask: torch.Tensor | None = None
        ) -> tuple[torch.Tensor, torch.Tensor]:
            emb = self.forward_windows(specs, valid_mask=valid_mask)
            return self.mil_head(emb, valid_mask=valid_mask)

    return _BCResNetStudent()
