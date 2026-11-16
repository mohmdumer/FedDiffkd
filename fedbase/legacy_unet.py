"""
The original CIFAR-10 DDPM of the paper (E2/E3, `ddpm_final.pt`), rebuilt from its checkpoint so it can be
used without the original ddim_sampler.py.

Layout read from the state dict: base 64 channels, multipliers (1, 2, 4, 4), 3 residual blocks per level,
self-attention after every block at 16x16 and 8x8, a res-attn-res middle, one skip connection per level,
sinusoidal time embedding (64) -> MLP (256) plus a class embedding. The details the weights cannot show
(normalization groups, attention heads, embedding layout) were fixed by matching the training loss the
checkpoint recorded; see LEGACY_OPTS and is_legacy_checkpoint().
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# Confirmed against the original ddim_sampler.py (evalauet-ddpm-quality.ipynb) and by the checkpoint's own
# training loss: noise-prediction MSE 0.0268 on real CIFAR-10 vs. 0.0263 logged in the last epoch.
LEGACY_OPTS = dict(groups=8, heads=1, emb_act=True, sin_first=False, freq_den='half')


def is_legacy_checkpoint(ck):
    return isinstance(ck, dict) and 'model_state' in ck and 'time_mlp.0.weight' in ck['model_state']


def timestep_embedding(t, dim, sin_first=True, freq_den='half'):
    half = dim // 2
    den = half if freq_den == 'half' else half - 1
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / den)
    a = t.float()[:, None] * freqs[None]
    return torch.cat([a.sin(), a.cos()] if sin_first else [a.cos(), a.sin()], 1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, emb, groups, emb_act):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(groups, cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.norm2, self.conv2 = nn.GroupNorm(groups, cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.emb_proj = nn.Linear(emb, cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else None
        self.emb_act = emb_act

    def forward(self, x, e):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb_proj(F.silu(e) if self.emb_act else e)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + (self.skip(x) if self.skip is not None else x)


class Attn(nn.Module):
    def __init__(self, c, groups, heads):
        super().__init__()
        self.norm, self.qkv, self.proj = nn.GroupNorm(groups, c), nn.Conv2d(c, 3 * c, 1), nn.Conv2d(c, c, 1)
        self.heads = heads

    def forward(self, x, e=None):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(B, 3, self.heads, C // self.heads, H * W).unbind(1)
        a = F.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2))
        return x + self.proj(a.transpose(-1, -2).reshape(B, C, H, W))


class Down(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Up(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode='nearest'))


class LegacyUNet(nn.Module):
    def __init__(self, num_classes=10, ch=64, mult=(1, 2, 4, 4), n_res=3, attn_levels=(1, 2), groups=32,
                 heads=1, emb_act=True, sin_first=True, freq_den='half'):
        super().__init__()
        E = ch * 4
        self.ch, self.sin_first, self.freq_den = ch, sin_first, freq_den
        self.time_mlp = nn.Sequential(nn.Linear(ch, E), nn.SiLU(), nn.Linear(E, E))
        self.class_emb = nn.Embedding(num_classes, E)
        self.input_conv = nn.Conv2d(3, ch, 3, padding=1)
        chans = [ch * m for m in mult]
        self.down_blocks, self.down_samples = nn.ModuleList(), nn.ModuleList()
        cin = ch
        for i, c in enumerate(chans):
            blocks = []
            for _ in range(n_res):
                blocks.append(ResBlock(cin, c, E, groups, emb_act))
                cin = c
                if i in attn_levels:
                    blocks.append(Attn(c, groups, heads))
            self.down_blocks.append(nn.ModuleList(blocks))
            if i < len(chans) - 1:
                self.down_samples.append(Down(c))
        self.mid_block1 = ResBlock(cin, cin, E, groups, emb_act)
        self.mid_attn = Attn(cin, groups, heads)
        self.mid_block2 = ResBlock(cin, cin, E, groups, emb_act)
        self.up_blocks, self.up_samples = nn.ModuleList(), nn.ModuleList()
        for j, i in enumerate(reversed(range(len(chans)))):
            c = chans[i]
            blocks = []
            for r in range(n_res):
                blocks.append(ResBlock(cin + (chans[i] if r == 0 else 0), c, E, groups, emb_act))
                cin = c
                if i in attn_levels:
                    blocks.append(Attn(c, groups, heads))
            self.up_blocks.append(nn.ModuleList(blocks))
            if i > 0:
                self.up_samples.append(Up(c))
        self.out_norm, self.out_conv = nn.GroupNorm(groups, ch), nn.Conv2d(ch, 3, 3, padding=1)

    def forward(self, x, t, y):
        if t.dim() == 0:
            t = t.expand(len(x))
        e = self.time_mlp(timestep_embedding(t, self.ch, self.sin_first, self.freq_den)) + self.class_emb(y)
        h = self.input_conv(x)
        skips = []
        for i, blocks in enumerate(self.down_blocks):
            for b in blocks:
                h = b(h, e)
            skips.append(h)
            if i < len(self.down_samples):
                h = self.down_samples[i](h)
        h = self.mid_block2(self.mid_attn(self.mid_block1(h, e)), e)
        for j, blocks in enumerate(self.up_blocks):
            h = torch.cat([h, skips.pop()], 1)
            for b in blocks:
                h = b(h, e)
            if j < len(self.up_samples):
                h = self.up_samples[j](h)
        return self.out_conv(F.silu(self.out_norm(h)))


def load_legacy(ck, device, **opts):
    """(model, config) from a loaded legacy checkpoint dict."""
    cfg = ck['config']
    m = LegacyUNet(cfg['num_classes'], cfg['unet_base_channels'], tuple(cfg['unet_channel_mult']),
                   cfg['unet_num_res_blocks'], **{**LEGACY_OPTS, **opts})
    m.load_state_dict(ck['model_state'])
    return m.to(device).eval(), cfg
