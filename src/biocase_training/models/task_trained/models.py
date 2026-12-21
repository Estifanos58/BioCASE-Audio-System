"""Track C: Task-trained research audio architectures (CNN / CRNN + MIL head) and linear mean-pool baseline."""

from __future__ import annotations

from typing import Any

from biocase_training.mil.pooling import build_torch_mil_head


def build_task_trained_crnn_mil(
    n_mels: int = 64,
    num_targets: int = 3,
    base_channels: int = 32,
    rnn_hidden: int = 128,
    pooling_mode: str = "mean",
    dropout: float = 0.25,
    top_k: int = 2,
    lse_temperature: float = 1.0,
) -> Any:
    """Build a capable multi-label CRNN + MIL model operating on [B, N_windows, n_mels, n_frames].

    Outputs (bag_logits [B, num_targets], instance_weights [B, N_windows]).
    """
    import torch
    import torch.nn as nn

    class _CRNNMIL(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cnn = nn.Sequential(
                nn.Conv2d(1, base_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(base_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(base_channels, base_channels * 2, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(base_channels * 2),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Conv2d(base_channels * 2, base_channels * 4, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(base_channels * 4),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((1, None)),
            )
            self.rnn = nn.GRU(
                input_size=base_channels * 4,
                hidden_size=rnn_hidden,
                num_layers=1,
                batch_first=True,
                bidirectional=True,
            )
            emb_dim = rnn_hidden * 2
            self.mil_head = build_torch_mil_head(
                input_dim=emb_dim,
                num_targets=num_targets,
                mode=pooling_mode,
                hidden_dim=min(128, emb_dim),
                top_k=top_k,
                lse_temperature=lse_temperature,
                dropout=dropout,
            )

        def forward_windows(
            self,
            specs: torch.Tensor,
            valid_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            # specs: [B, N, n_mels, n_frames] -> embeddings [B, N, 2*rnn_hidden]
            b, n, f, t = specs.shape
            emb_dim = rnn_hidden * 2
            if valid_mask is None:
                x = specs.reshape(b * n, 1, f, t)
                feat = self.cnn(x).squeeze(2).transpose(1, 2)  # [B*N, T', C]
                seq, _ = self.rnn(feat)
                return seq.mean(dim=1).reshape(b, n, emb_dim)

            mask = valid_mask.to(device=specs.device, dtype=torch.bool)
            if mask.shape != (b, n):
                raise ValueError(f"Expected valid_mask shape {(b, n)}, got {tuple(mask.shape)}.")
            flat_mask = mask.reshape(b * n)
            if bool(flat_mask.all()):
                x = specs.reshape(b * n, 1, f, t)
                feat = self.cnn(x).squeeze(2).transpose(1, 2)
                seq, _ = self.rnn(feat)
                return seq.mean(dim=1).reshape(b, n, emb_dim)
            if not bool(flat_mask.any()):
                return specs.new_zeros((b, n, emb_dim))

            valid_idx = flat_mask.nonzero(as_tuple=False).squeeze(-1)
            valid_x = specs.reshape(b * n, 1, f, t).index_select(0, valid_idx)
            feat = self.cnn(valid_x).squeeze(2).transpose(1, 2)  # [M_valid, T', C]
            seq, _ = self.rnn(feat)
            valid_emb = seq.mean(dim=1)
            out = torch.zeros((b * n, emb_dim), dtype=valid_emb.dtype, device=valid_emb.device)
            out = out.index_copy(0, valid_idx, valid_emb)
            return out.reshape(b, n, emb_dim)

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
            win_emb = self.forward_windows(specs, valid_mask=valid_mask)
            return self.mil_head(win_emb, valid_mask=valid_mask)

    return _CRNNMIL()


def build_linear_mean_pool_baseline(input_dim: int, num_targets: int = 3) -> Any:
    """Required non-MIL mean-pooled embedding linear classifier baseline (Section 7.2)."""
    import torch
    import torch.nn as nn

    class _LinearMeanPool(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(input_dim, num_targets)

        def forward(
            self,
            embeddings: torch.Tensor,
            valid_mask: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            b, n, _ = embeddings.shape
            if valid_mask is None:
                valid_mask = torch.ones((b, n), dtype=torch.bool, device=embeddings.device)
            mf = valid_mask.unsqueeze(-1).to(embeddings.dtype)
            denom = mf.sum(dim=1).clamp_min(1.0)
            pooled = (embeddings * mf).sum(dim=1) / denom
            weights = valid_mask.to(embeddings.dtype) / denom.squeeze(-1).unsqueeze(-1)
            return self.fc(pooled), weights

    return _LinearMeanPool()
