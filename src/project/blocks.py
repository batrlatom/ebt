from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
from torch import Tensor, nn


def _init_linear_xavier(module: nn.Linear, gain: float = 1.0) -> None:
    nn.init.xavier_normal_(module.weight)
    if gain != 1.0:
        module.weight.data.mul_(gain)
    if module.bias is not None:
        nn.init.constant_(module.bias, 0.0)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x * norm.type_as(x)) * self.weight


def _rotate_half(x: Tensor) -> Tensor:
    x_even = x[..., ::2]
    x_odd = x[..., 1::2]
    rotated = torch.stack((-x_odd, x_even), dim=-1)
    return rotated.flatten(-2)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        positions = torch.arange(max_seq_len).float()
        freqs = torch.einsum("i,j->ij", positions, inv_freq)
        # Match official complex RoPE pairing: each even/odd channel pair shares one frequency.
        emb = torch.repeat_interleave(freqs, repeats=2, dim=-1)
        self.register_buffer("cos_cache", emb.cos(), persistent=False)
        self.register_buffer("sin_cache", emb.sin(), persistent=False)

    def apply(self, x: Tensor, positions: Tensor) -> Tensor:
        # x: (B, H, S, Dh), positions: (S,)
        cos = self.cos_cache.index_select(0, positions).view(1, 1, -1, x.shape[-1]).type_as(x)
        sin = self.sin_cache.index_select(0, positions).view(1, 1, -1, x.shape[-1]).type_as(x)
        return x * cos + _rotate_half(x) * sin


class FeedForward(nn.Module):
    def __init__(self, dim: int, multiplier: float = 1.0) -> None:
        super().__init__()
        hidden = int(dim * multiplier)
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden, bias=False)
        _init_linear_xavier(self.w1)
        _init_linear_xavier(self.w2)
        _init_linear_xavier(self.w3)

    def forward(self, x: Tensor) -> Tensor:
        return self.w2(torch.nn.functional.silu(self.w1(x)) * self.w3(x))


class EBTCausalAttention(nn.Module):
    """Causal EBT attention implementing Eq. (3) from Appendix C.3.

    Observed tokens attend causally to observed tokens.
    Predicted tokens attend to observed tokens plus a per-row self term on a superdiagonal.
    """

    def __init__(self, dim: int, num_heads: int, max_seq_len: int, use_rope: bool = True) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        _init_linear_xavier(self.wq)
        _init_linear_xavier(self.wk)
        _init_linear_xavier(self.wv)
        _init_linear_xavier(self.wo)
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=max_seq_len) if use_rope else None

    def _shape(self, x: Tensor) -> Tensor:
        bsz, seq, _ = x.shape
        return x.view(bsz, seq, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        observed: Tensor,
        predicted: Tensor,
        obs_positions: Optional[Tensor] = None,
        pred_positions: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        bsz, obs_len, _ = observed.shape
        _, pred_len, _ = predicted.shape
        if pred_len > obs_len:
            raise ValueError("predicted sequence cannot be longer than observed sequence")

        x = torch.cat([observed, predicted], dim=1)
        xq = self._shape(self.wq(x))
        xk = self._shape(self.wk(x))
        xv = self._shape(self.wv(x))

        xq_o = xq[:, :, :obs_len, :]
        xk_o = xk[:, :, :obs_len, :]
        xv_o = xv[:, :, :obs_len, :]
        xq_p = xq[:, :, obs_len:, :]
        xk_p = xk[:, :, obs_len:, :]
        xv_p = xv[:, :, obs_len:, :]

        if self.rope is not None:
            if obs_positions is None:
                obs_positions = torch.arange(obs_len, device=observed.device)
            if pred_positions is None:
                pred_positions = torch.arange(pred_len, device=predicted.device)
            xq_o = self.rope.apply(xq_o, obs_positions)
            xk_o = self.rope.apply(xk_o, obs_positions)
            xq_p = self.rope.apply(xq_p, pred_positions)
            xk_p = self.rope.apply(xk_p, pred_positions)

        # Build the same mask structure as official code (o_mask/p_mask slices from one base mask).
        full_mask = torch.full((obs_len + 1, obs_len + 1), float("-inf"), device=observed.device)
        full_mask = torch.triu(full_mask, diagonal=1)
        o_mask = full_mask[:-1, :-1]  # obs_len x obs_len

        # Observed stream attention.
        scores_o = torch.matmul(xq_o, xk_o.transpose(2, 3)) * self.scale
        scores_o = scores_o + o_mask
        scores_o = torch.softmax(scores_o.float(), dim=-1).type_as(xq_o)
        output_o = torch.matmul(scores_o, xv_o)

        # Predicted stream attention with superdiagonal self-term insertion.
        scores_p = torch.matmul(xq_p, xk_o.transpose(2, 3)) * self.scale  # B,H,P,O
        append_col = torch.zeros((*scores_p.shape[:-1], 1), device=scores_p.device, dtype=scores_p.dtype)
        scores_p = torch.cat((scores_p, append_col), dim=-1)  # B,H,P,O+1

        offset = obs_len - pred_len
        superdiag_offset = offset + 1
        rows = torch.arange(pred_len, device=scores_p.device)
        cols = rows + superdiag_offset

        insertion_superdiag = (xq_p * xk_p).sum(dim=3) * self.scale  # B,H,P
        zero_superdiag = torch.zeros_like(insertion_superdiag)

        diag_remove_mask = torch.ones_like(scores_p)
        diag_remove_mask[:, :, rows, cols] = zero_superdiag
        scores_p = scores_p * diag_remove_mask

        diag_add_mask = torch.zeros_like(scores_p)
        diag_add_mask[:, :, rows, cols] = insertion_superdiag
        scores_p = scores_p + diag_add_mask

        p_mask = full_mask[superdiag_offset:, :]  # P x (O+1)
        scores_p = scores_p + p_mask
        scores_p = torch.softmax(scores_p.float(), dim=-1).type_as(xq_p)

        scores_p_superdiag = scores_p.diagonal(offset=superdiag_offset, dim1=2, dim2=3).clone()  # B,H,P
        scores_p = scores_p * diag_remove_mask
        scores_p = scores_p[:, :, :, :-1]  # remove appended right-most column

        output_p = torch.matmul(scores_p, xv_o)
        next_pred_self = xv_p * scores_p_superdiag.unsqueeze(dim=-1)
        output_p = output_p + next_pred_self

        output_o = output_o.transpose(1, 2).contiguous().view(bsz, obs_len, self.dim)
        output_p = output_p.transpose(1, 2).contiguous().view(bsz, pred_len, self.dim)

        output = torch.cat((output_o, output_p), dim=1)
        output = self.wo(output)
        return output[:, :obs_len], output[:, obs_len:]


class EBTBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, ffn_multiplier: float, norm_eps: float, max_seq_len: int, use_rope: bool) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(dim, eps=norm_eps)
        self.ffn_norm = RMSNorm(dim, eps=norm_eps)
        self.attn = EBTCausalAttention(dim=dim, num_heads=num_heads, max_seq_len=max_seq_len, use_rope=use_rope)
        self.ffn = FeedForward(dim=dim, multiplier=ffn_multiplier)

    def forward(
        self,
        observed: Tensor,
        predicted: Tensor,
        obs_positions: Optional[Tensor] = None,
        pred_positions: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        delta_obs, delta_pred = self.attn(
            self.attn_norm(observed),
            self.attn_norm(predicted),
            obs_positions=obs_positions,
            pred_positions=pred_positions,
        )
        observed = observed + delta_obs
        predicted = predicted + delta_pred
        observed = observed + self.ffn(self.ffn_norm(observed))
        predicted = predicted + self.ffn(self.ffn_norm(predicted))
        return observed, predicted


class EBTBackbone(nn.Module):
    def __init__(
        self,
        dim: int,
        num_layers: int,
        num_heads: int,
        ffn_multiplier: float,
        norm_eps: float,
        max_seq_len: int,
        use_rope: bool,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                EBTBlock(
                    dim=dim,
                    num_heads=num_heads,
                    ffn_multiplier=ffn_multiplier,
                    norm_eps=norm_eps,
                    max_seq_len=max_seq_len,
                    use_rope=use_rope,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = RMSNorm(dim, eps=norm_eps)

    def forward(
        self,
        observed: Tensor,
        predicted: Tensor,
        obs_positions: Optional[Tensor] = None,
        pred_positions: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        for block in self.blocks:
            observed, predicted = block(
                observed,
                predicted,
                obs_positions=obs_positions,
                pred_positions=pred_positions,
            )
        return self.norm(observed), self.norm(predicted)
