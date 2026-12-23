"""A small time-conditioned U-Net for 28x28 images. The same network serves every method."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def time_embedding(t, dim):
    """Sinusoidal features of t in [0, 1]."""
    freq = torch.exp(-math.log(10000) * torch.arange(dim // 2, device=t.device) / (dim // 2))
    a = 1000 * t[:, None] * freq[None]
    return torch.cat([a.sin(), a.cos()], 1)


class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, c_t):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, c_in), nn.Conv2d(c_in, c_out, 3, padding=1)
        self.n2, self.c2 = nn.GroupNorm(8, c_out), nn.Conv2d(c_out, c_out, 3, padding=1)
        self.t = nn.Linear(c_t, 2 * c_out)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
        nn.init.zeros_(self.c2.weight)
        nn.init.zeros_(self.c2.bias)

    def forward(self, x, t):
        h = self.c1(F.silu(self.n1(x)))
        scale, shift = self.t(t)[:, :, None, None].chunk(2, 1)
        return self.skip(x) + self.c2(F.silu(self.n2(h) * (1 + scale) + shift))


class Attention(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.n, self.qkv, self.out, self.heads = nn.GroupNorm(8, c), nn.Conv2d(c, 3 * c, 1), nn.Conv2d(c, c, 1), heads
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(self.n(x)).reshape(b, 3, self.heads, c // self.heads, h * w).transpose(-1, -2).unbind(1)
        y = F.scaled_dot_product_attention(q, k, v)
        return x + self.out(y.transpose(-1, -2).reshape(b, c, h, w))


class UNet(nn.Module):
    """28 -> 14 -> 7 with one residual block per level on the way down, two on the way up."""

    def __init__(self, base=32, mult=(1, 2, 4)):
        super().__init__()
        ct = 4 * base
        self.base = base
        self.time = nn.Sequential(nn.Linear(base, ct), nn.SiLU(), nn.Linear(ct, ct), nn.SiLU())
        ch = [base * m for m in mult]
        self.stem = nn.Conv2d(1, base, 3, padding=1)
        self.d1, self.down1 = ResBlock(base, ch[0], ct), nn.Conv2d(ch[0], ch[0], 3, 2, 1)
        self.d2, self.down2 = ResBlock(ch[0], ch[1], ct), nn.Conv2d(ch[1], ch[1], 3, 2, 1)
        self.d3 = ResBlock(ch[1], ch[2], ct)
        self.mid = ResBlock(ch[2], ch[2], ct)
        self.attn = Attention(ch[2])
        self.u3 = ResBlock(2 * ch[2], ch[2], ct)
        self.up2, self.u2 = nn.Conv2d(ch[2], ch[1], 3, padding=1), ResBlock(2 * ch[1], ch[1], ct)
        self.up1, self.u1 = nn.Conv2d(ch[1], ch[0], 3, padding=1), ResBlock(2 * ch[0], ch[0], ct)
        self.u0 = ResBlock(ch[0] + base, base, ct)
        self.head = nn.Sequential(nn.GroupNorm(8, base), nn.SiLU(), nn.Conv2d(base, 1, 3, padding=1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, t):
        e = self.time(time_embedding(t, self.base))
        h0 = self.stem(x)
        h1 = self.d1(h0, e)
        h2 = self.d2(self.down1(h1), e)
        h3 = self.d3(self.down2(h2), e)
        h = self.attn(self.mid(h3, e))
        h = self.u3(torch.cat([h, h3], 1), e)
        h = self.u2(torch.cat([self.up2(F.interpolate(h, scale_factor=2.0)), h2], 1), e)
        h = self.u1(torch.cat([self.up1(F.interpolate(h, scale_factor=2.0)), h1], 1), e)
        return self.head(self.u0(torch.cat([h, h0], 1), e))
