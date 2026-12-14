"""Prefix sums modulo 2: a problem whose difficulty can be set exactly.

Input: a string of bits. Output, at every position: 1 if the number of ones up to and including
that position is odd, else 0. For 1 0 1 1 the answer is 1 1 0 1.

The last answer depends on every bit, so longer strings are strictly harder. (After Schwarzschild et al., 2021.)
"""
import torch


def batch(n: int, length: int, generator: torch.Generator | None = None):
    bits = torch.randint(0, 2, (n, length), generator=generator)
    return bits, bits.cumsum(dim=1) % 2
