"""Causal grouped-query attention with rotary positions and an explicit cache."""
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class KVCache:
    key: Tensor
    value: Tensor

    @property
    def length(self) -> int:
        return self.key.size(-2)


class CausalAttention(nn.Module):
    def __init__(self, dim: int, heads: int, kv_heads: int | None = None) -> None:
        super().__init__()
        kv_heads = heads if kv_heads is None else kv_heads
        if min(dim, heads, kv_heads) < 1 or dim % (2 * heads) or heads % kv_heads:
            raise ValueError("Use even head dimensions and a divisor of heads for kv_heads")
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = dim // heads
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, kv_heads * self.head_dim, bias=False)
        self.v = nn.Linear(dim, kv_heads * self.head_dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

    def _split_heads(self, x: Tensor, heads: int) -> Tensor:
        batch, steps, _ = x.shape
        return x.reshape(batch, steps, heads, self.head_dim).transpose(1, 2)

    def _rotate(self, x: Tensor, positions: Tensor) -> Tensor:
        index = torch.arange(0, self.head_dim, 2, device=x.device, dtype=torch.float32)
        angles = positions.float()[:, None] * (10_000 ** (-index / self.head_dim))
        cosine = angles.cos().to(x.dtype)
        sine = angles.sin().to(x.dtype)
        even, odd = x.unflatten(-1, (-1, 2)).unbind(-1)
        return torch.stack((even * cosine - odd * sine, even * sine + odd * cosine), -1).flatten(-2)

    def forward(self, x: Tensor, cache: KVCache | None = None) -> tuple[Tensor, KVCache]:
        if x.ndim != 3 or x.size(1) == 0 or x.size(2) != self.q.in_features:
            raise ValueError("Expected a non-empty tensor of shape [batch, sequence, dim]")
        _, steps, _ = x.shape
        k = self._split_heads(self.k(x), self.kv_heads)
        v = self._split_heads(self.v(x), self.kv_heads)
        offset = 0
        if cache is not None:
            expected = (x.size(0), self.kv_heads)
            if any(t.ndim != 4 or t.shape[:2] != expected or t.size(-1) != self.head_dim
                   or t.device != k.device or t.dtype != k.dtype for t in (cache.key, cache.value)):
                raise ValueError("Cache shape, device or dtype is incompatible")
            if cache.key.shape != cache.value.shape:
                raise ValueError("Cached keys and values must have the same shape")
            offset = cache.length
        positions = torch.arange(offset, offset + steps, device=x.device)
        q = self._rotate(self._split_heads(self.q(x), self.heads), positions)
        k = self._rotate(k, positions)
        if cache is not None:
            k = torch.cat((cache.key, k), dim=-2)
            v = torch.cat((cache.value, v), dim=-2)
        repeat = self.heads // self.kv_heads
        allowed = torch.arange(k.size(-2), device=x.device) <= positions[:, None]
        output = F.scaled_dot_product_attention(
            q, k.repeat_interleave(repeat, dim=1), v.repeat_interleave(repeat, dim=1),
            attn_mask=allowed,
        )
        output = output.transpose(1, 2).reshape(x.size(0), steps, -1)
        return self.out(output), KVCache(k, v)
