# -*- coding: utf-8 -*-
"""SemComp redesign variants B/C/D (A reuses SemanticCompensationV2).

All variants are *additive* semantic injection, so that compensation can act where
P2 activations are weak (the multiplicative V1 could not create responses for
missed small objects). Channel/spatial gates are rank-1 by default (V1 semantics),
except B which uses k independent gate pairs.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _up(x, size):
    return x if x.shape[-2:] == size else F.interpolate(x, size=size, mode="nearest")


class SemanticCompensationRankK(nn.Module):
    """Variant B: k independent dual gates, additive compensation.
    inputs: [p3_fused, p4_fused, low]  (low is the FDTGFuse output, c_p2 channels)
    out = low + lambda * (1/k) * sum_j ch_g_j(p4) * sp_g_j(p3)
    lambda is zero-initialised (identity start)."""

    def __init__(self, c_p3: int, c_p4: int, c_p2: int, bottleneck: int = 16, k: int = 4):
        super().__init__()
        bottleneck = max(bottleneck, 8)
        self.k = k
        self.channel_gates = nn.ModuleList([
            nn.Sequential(nn.AdaptiveAvgPool2d(1),
                          nn.Conv2d(c_p4, bottleneck, 1, bias=False), nn.SiLU(),
                          nn.Conv2d(bottleneck, c_p2, 1), nn.Sigmoid())
            for _ in range(k)])
        self.spatial_gates = nn.ModuleList([
            nn.Sequential(nn.Conv2d(c_p3, c_p2, 1, bias=False), nn.SiLU(),
                          nn.Conv2d(c_p2, 1, 3, padding=1), nn.Sigmoid())
            for _ in range(k)])
        self.res_weight = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        p3, p4, low = x
        p3 = _up(p3, low.shape[-2:])
        comp = sum(cg(p4) * sg(p3) for cg, sg in
                   zip(self.channel_gates, self.spatial_gates)) / self.k
        return low + self.res_weight * comp


class SemanticCompensationP5(nn.Module):
    """Variant C: channel gate from P5 *backbone* (stronger class evidence) instead
    of P4_fused, avoiding duplication of the neck-mixed semantics.
    inputs: [p3_fused, p5_backbone, low]."""

    def __init__(self, c_p3: int, c_p5: int, c_p2: int, bottleneck: int = 16):
        super().__init__()
        bottleneck = max(bottleneck, 8)
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c_p5, bottleneck, 1, bias=False), nn.SiLU(),
            nn.Conv2d(bottleneck, c_p2, 1), nn.Sigmoid())
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(c_p3, c_p2, 1, bias=False), nn.SiLU(),
            nn.Conv2d(c_p2, 1, 3, padding=1), nn.Sigmoid())
        self.res_weight = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        p3, p5, low = x
        p3 = _up(p3, low.shape[-2:])
        comp = self.channel_gate(p5) * self.spatial_gate(p3)
        return low + self.res_weight * comp


class FDTGFuseSC(nn.Module):
    """Variant D: SemComp applied to the *structure* component inside FDTGFuse.
    Structure (low-frequency background) is retained only where the semantic gate
    fires; texture injection is unchanged. inputs: [high, low, p3_fused, p4_fused].
    Mirrors FDTGFuse (avg_residual / sigmoid_residual) and adds a zero-init
    structure residual lambda * (S * comp)."""

    def __init__(self, c_high: int, c_low: int, c2: int,
                 texture_mode: str = 'avg_residual', fusion_mode: str = 'sigmoid_residual',
                 eta: float = 1.5, relu_gate: bool = False, g_max_divisor: int = 10,
                 c_p3: int = 64, c_p4: int = 128):
        super().__init__()
        assert texture_mode == 'avg_residual', 'SC variant implements avg_residual only'
        self.c2 = c2
        self.eta = eta
        self.relu_gate = relu_gate
        self.gate_mode = fusion_mode
        self.high_refine = nn.Sequential(
            nn.Conv2d(c_high, c2, 1, bias=False), nn.BatchNorm2d(c2), nn.SiLU(),
            nn.Conv2d(c2, c2, 3, padding=1, bias=False), nn.BatchNorm2d(c2))
        self.low_align = nn.Conv2d(c_low, c2, 1, bias=False)
        self.texture_adapter = nn.Conv2d(c2, c2, 3, padding=1, bias=False)
        g_channels = max(c2 // g_max_divisor, 8)
        self.gate_conv = nn.Sequential(
            nn.Conv2d(c2 * 2, g_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(g_channels), nn.SiLU(),
            nn.Conv2d(g_channels, 1, 1, bias=True))
        self.mix = nn.Sequential(
            nn.Conv2d(c2, c2, 3, padding=1, bias=False), nn.BatchNorm2d(c2))
        b = 8
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(c_p4, b, 1, bias=False), nn.SiLU(),
            nn.Conv2d(b, c2, 1), nn.Sigmoid())
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(c_p3, c2, 1, bias=False), nn.SiLU(),
            nn.Conv2d(c2, 1, 3, padding=1), nn.Sigmoid())
        self.comp_weight = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        high, low, p3_f, p4_f = x
        high = self.high_refine(high)
        low = self.low_align(low)
        if high.shape[-2:] != low.shape[-2:]:
            high = F.interpolate(high, size=low.shape[-2:], mode='nearest')
        low_struct = F.avg_pool2d(low, 3, 1, 1, count_include_pad=True)
        low_texture = low - low_struct
        low_texture = self.texture_adapter(low_texture)
        joint = torch.cat([high, low_texture], 1)
        gate_t = self.gate_conv(joint)
        gate_t = F.relu(gate_t) if self.relu_gate else torch.sigmoid(gate_t)
        p3_up = _up(p3_f, low.shape[-2:])
        comp = self.channel_gate(p4_f) * self.spatial_gate(p3_up)
        fused = high + self.eta * gate_t * low_texture + self.comp_weight * low_struct * comp
        return self.mix(fused)
