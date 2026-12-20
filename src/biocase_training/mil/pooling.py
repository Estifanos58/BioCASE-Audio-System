"""MIL pooling modules (mean, max, top-k mean, log-sum-exp, gated attention) and diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np

VALID_POOLING_MODES = ("mean", "max", "top_k_mean", "log_sum_exp", "attention")


def pool_bag_numpy(
    window_logits: np.ndarray,
    mode: str = "mean",
    top_k: int = 2,
    lse_temperature: float = 1.0,
    attention_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pool [N_windows, C] window logits/features into [C] bag score + [N_windows] instance weights."""
    x = np.asarray(window_logits, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D [N_windows, C] array, got shape {x.shape}.")
    n, _ = x.shape

    if mode == "mean":
        w = np.full(n, 1.0 / n, dtype=np.float64)
        return x.mean(axis=0), w
    if mode == "max":
        idx = np.argmax(x, axis=0)
        w = np.zeros(n, dtype=np.float64)
        for i in idx:
            w[int(i)] += 1.0 / len(idx)
        return x.max(axis=0), w
    if mode == "top_k_mean":
        k = max(1, min(int(top_k), n))
        sorted_idx = np.argsort(x, axis=0)[::-1][:k]
        out = np.take_along_axis(x, sorted_idx, axis=0).mean(axis=0)
        w = np.zeros(n, dtype=np.float64)
        for c in range(x.shape[1]):
            for i in sorted_idx[:, c]:
                w[int(i)] += 1.0 / (k * x.shape[1])
        return out, w
    if mode == "log_sum_exp":
        tau = max(1e-4, float(lse_temperature))
        scaled = x / tau
        m = scaled.max(axis=0, keepdims=True)
        ex = np.exp(scaled - m)
        lse = tau * (m.squeeze(0) + np.log(np.mean(ex, axis=0)))
        w = (ex / np.sum(ex, axis=0, keepdims=True)).mean(axis=1)
        return lse, w
    if mode == "attention":
        if attention_weights is None:
            # Deterministic energy-free uniform fallback when caller supplies no learned gate
            w = np.full(n, 1.0 / n, dtype=np.float64)
        else:
            aw = np.asarray(attention_weights, dtype=np.float64).reshape(-1)
            if aw.shape[0] != n:
                raise ValueError(f"attention_weights length {aw.shape[0]} != N_windows {n}.")
            aw = aw - aw.max()
            ex = np.exp(aw)
            w = ex / np.maximum(ex.sum(), 1e-12)
        return (w[:, None] * x).sum(axis=0), w
    raise ValueError(f"Unsupported pooling mode '{mode}'; allowed={VALID_POOLING_MODES}")


def attention_concentration_entropy(weights: np.ndarray) -> float:
    """Normalized entropy in [0, 1] (0 = single-window spike, 1 = uniform)."""
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if w.size <= 1:
        return 0.0
    w = np.clip(w, 1e-12, 1.0)
    w = w / w.sum()
    ent = -float(np.sum(w * np.log(w)))
    return float(ent / np.log(w.size))


def compute_pooling_diagnostics(
    bag_scores: np.ndarray,
    bag_window_counts: np.ndarray,
    bag_durations_s: np.ndarray,
    attention_weights_list: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Diagnose duration/bag-size sensitivity and attention concentration (Master Plan Section 7.3)."""
    scores = np.asarray(bag_scores, dtype=np.float64)
    counts = np.asarray(bag_window_counts, dtype=np.float64)
    durs = np.asarray(bag_durations_s, dtype=np.float64)
    mean_score = scores.mean(axis=1) if scores.ndim == 2 else scores

    def _safe_corr(a: np.ndarray, b: np.ndarray) -> float | None:
        if a.size < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
            return None
        return round(float(np.corrcoef(a, b)[0, 1]), 4)

    out: dict[str, Any] = {
        "n_bags": int(mean_score.size),
        "score_mean": round(float(mean_score.mean()), 4) if mean_score.size else None,
        "score_std": round(float(mean_score.std()), 4) if mean_score.size else None,
        "corr_score_vs_window_count": _safe_corr(mean_score, counts),
        "corr_score_vs_duration_s": _safe_corr(mean_score, durs),
    }
    if attention_weights_list:
        ents = [attention_concentration_entropy(w) for w in attention_weights_list]
        out["mean_normalized_attention_entropy"] = round(float(np.mean(ents)), 4)
        out["min_normalized_attention_entropy"] = round(float(np.min(ents)), 4)
    return out


def build_torch_mil_head(
    input_dim: int,
    num_targets: int = 3,
    mode: str = "mean",
    hidden_dim: int = 128,
    top_k: int = 2,
    lse_temperature: float = 1.0,
    dropout: float = 0.2,
) -> Any:
    """Build a PyTorch MIL head mapping [B, N_windows, D] -> (bag_logits [B, C], weights [B, N_windows])."""
    import torch
    import torch.nn as nn

    if mode not in VALID_POOLING_MODES:
        raise ValueError(f"Unsupported pooling mode '{mode}'; allowed={VALID_POOLING_MODES}")

    class _MILHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mode = mode
            self.top_k = int(top_k)
            self.lse_temperature = max(1e-4, float(lse_temperature))
            self.drop = nn.Dropout(p=float(dropout))
            self.classifier = nn.Linear(input_dim, num_targets)
            if mode == "attention":
                self.attn_net = nn.Sequential(
                    nn.Linear(input_dim, hidden_dim),
                    nn.Tanh(),
                    nn.Linear(hidden_dim, 1),
                )
            else:
                self.attn_net = None

        def forward(
            self,
            x: torch.Tensor,
            valid_mask: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            # x: [B, N, D]; valid_mask: [B, N] bool (True = real unpadded window)
            b, n, _ = x.shape
            if valid_mask is None:
                valid_mask = torch.ones((b, n), dtype=torch.bool, device=x.device)
            win_logits = self.classifier(self.drop(x))  # [B, N, C]
            mf = valid_mask.unsqueeze(-1).to(win_logits.dtype)  # [B, N, 1]

            if self.mode == "mean":
                denom = mf.sum(dim=1).clamp_min(1.0)
                bag_logits = (win_logits * mf).sum(dim=1) / denom
                weights = (valid_mask.to(win_logits.dtype)) / denom
                return bag_logits, weights

            if self.mode == "max":
                masked = win_logits.masked_fill(~valid_mask.unsqueeze(-1), -1e9)
                bag_logits, idx = masked.max(dim=1)
                weights = torch.zeros((b, n), dtype=win_logits.dtype, device=x.device)
                weights.scatter_add_(1, idx, torch.full_like(idx, 1.0 / win_logits.shape[-1], dtype=win_logits.dtype))
                return bag_logits, weights

            if self.mode == "top_k_mean":
                k = max(1, min(self.top_k, n))
                masked = win_logits.masked_fill(~valid_mask.unsqueeze(-1), -1e9)
                vals, idx = torch.topk(masked, k=k, dim=1)
                valid_topk = (vals > -1e8).to(win_logits.dtype)
                denom = valid_topk.sum(dim=1).clamp_min(1.0)
                bag_logits = (vals * valid_topk).sum(dim=1) / denom
                weights = torch.zeros((b, n), dtype=win_logits.dtype, device=x.device)
                flat_idx = idx.reshape(b, -1)
                weights.scatter_add_(1, flat_idx, torch.full_like(flat_idx, 1.0 / (k * win_logits.shape[-1]), dtype=win_logits.dtype))
                return bag_logits, weights

            if self.mode == "log_sum_exp":
                tau = self.lse_temperature
                scaled = (win_logits / tau).masked_fill(~valid_mask.unsqueeze(-1), -1e9)
                denom = mf.sum(dim=1).clamp_min(1.0)
                bag_logits = tau * (torch.logsumexp(scaled, dim=1) - torch.log(denom))
                weights = torch.softmax(scaled, dim=1).mean(dim=-1)
                return bag_logits, weights

            # Gated attention pooling
            assert self.attn_net is not None
            raw_a = self.attn_net(x).squeeze(-1)  # [B, N]
            raw_a = raw_a.masked_fill(~valid_mask, -1e9)
            weights = torch.softmax(raw_a, dim=1)
            pooled = torch.sum(weights.unsqueeze(-1) * x, dim=1)
            bag_logits = self.classifier(self.drop(pooled))
            return bag_logits, weights

    return _MILHead()
