"""Self-attention written out in full."""
import math

import torch
from torch import nn


def attention(query: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, mask: torch.Tensor | None = None):
    """Scaled dot-product attention.

    Each query is compared with every key (a dot product), the scores are turned into weights that
    sum to one (a softmax), and the output is the weighted average of the values.

    query (..., q, d), keys (..., k, d), values (..., k, v). ``mask`` is True where a query may NOT
    look. Returns the output (..., q, v) and the weights (..., q, k).
    """
    scores = query @ keys.transpose(-2, -1) / math.sqrt(query.shape[-1])
    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    return weights @ values, weights


class SelfAttention(nn.Module):
    """Several attention "heads" side by side, each looking at the sequence in its own way."""

    def __init__(self, width: int, heads: int = 4):
        super().__init__()
        assert width % heads == 0
        self.heads = heads
        self.to_qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.last_weights = None                       # kept after each call so that it can be plotted

    def forward(self, x: torch.Tensor, causal: bool) -> torch.Tensor:
        batch, length, width = x.shape
        # (batch, length, width) -> three tensors of shape (batch, heads, length, width / heads)
        q, k, v = (part.view(batch, length, self.heads, -1).transpose(1, 2) for part in self.to_qkv(x).chunk(3, dim=-1))
        mask = torch.triu(torch.ones(length, length, dtype=torch.bool, device=x.device), diagonal=1) if causal else None
        out, weights = attention(q, k, v, mask)
        self.last_weights = weights.detach()
        return self.out(out.transpose(1, 2).reshape(batch, length, width))


class TransformerBlock(nn.Module):
    """Attention, then a small network applied at every position; each with a shortcut around it.

    Two switches strip the block down for module M6 of "Sequence backbones after attention":
    ``attention_only=True`` drops the small network, ``norm=False`` drops the two
    layer norms. The defaults give the usual block, with the same parameters in the same order.
    """

    def __init__(self, width: int, heads: int = 4, attention_only: bool = False, norm: bool = True):
        super().__init__()
        self.norm1, self.norm2 = (nn.LayerNorm(width), nn.LayerNorm(width)) if norm else (nn.Identity(), nn.Identity())
        self.attention = SelfAttention(width, heads)
        self.mlp = None if attention_only else nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x: torch.Tensor, causal: bool) -> torch.Tensor:
        x = x + self.attention(self.norm1(x), causal)
        if self.mlp is None:
            return x
        return x + self.mlp(self.norm2(x))
