"""Low-rank adaptation of an existing linear layer."""
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        if not 1 <= rank <= min(base.in_features, base.out_features):
            raise ValueError("Rank must be between one and the smaller linear dimension")
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("Alpha must be finite and positive")
        self.weight = nn.Parameter(base.weight.detach().clone(), requires_grad=False)
        self.bias = None if base.bias is None else nn.Parameter(
            base.bias.detach().clone(), requires_grad=False
        )
        self.down = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.up = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        self.scale = alpha / rank
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, self.weight, self.bias) + self.scale * F.linear(
            F.linear(x, self.down), self.up
        )

    @torch.no_grad()
    def merged(self) -> nn.Linear:
        """Return an independent inference layer with the adapter applied."""
        output, inputs = self.weight.shape
        layer = nn.Linear(inputs, output, self.bias is not None,
                          device=self.weight.device, dtype=self.weight.dtype)
        layer.weight.copy_(self.weight + self.scale * self.up @ self.down)
        if self.bias is not None:
            layer.bias.copy_(self.bias)
        return layer.requires_grad_(False)
