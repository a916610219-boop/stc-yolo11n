# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Block modules."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.utils.torch_utils import fuse_conv_and_bn

from .conv import Conv, DWConv, GhostConv, LightConv, RepConv, autopad
from .transformer import TransformerBlock

__all__ = (
    "C1",
    "C2",
    "C2PSA",
    "C3",
    "C3TR",
    "CIB",
    "DFL",
    "ELAN1",
    "PSA",
    "SPP",
    "SPPELAN",
    "SPPF",
    "AConv",
    "ADown",
    "Attention",
    "BNContrastiveHead",
    "Bottleneck",
    "BottleneckCSP",
    "C2f",
    "C2fAttn",
    "C2fCIB",
    "C2fPSA",
    "C3Ghost",
    "C3k2",
    "C3x",
    "CBFuse",
    "CBLinear",
    "ContrastiveHead",
    "GhostBottleneck",
    "HGBlock",
    "HGStem",
    "ImagePoolingAttn",
    "OCOPRM",
    "OPRM",
    "Proto",
    "RepC3",
    "RepNCSPELAN4",
    "RepVGGDW",
    "ResNetLayer",
    "SCDown",
    "SPDDownsample",
    "SPDDownsampleV2",
    "CSRELite",
    "C3k2DIMB",
    "DynamicIncMixerBlock",
    "DynamicInceptionMixer",
    "ConvolutionalGLU",
    "DynamicInceptionDWConv2d",
    "LayerScale",
    "DropPath",
    "EnergyAttention",
    "FDTGFuse",
    "SemanticCompensation",
    "SemanticCompensationV2",
    "SemanticCompensationV3",
    "TGFuse",
    "TextureAdapter",
    "TorchVision",
    "UpRefine",
)


class DFL(nn.Module):
    """Integral module of Distribution Focal Loss (DFL).

    Proposed in Generalized Focal Loss https://ieeexplore.ieee.org/document/9792391
    """

    def __init__(self, c1: int = 16):
        """Initialize a convolutional layer with a given number of input channels.

        Args:
            c1 (int): Number of input channels.
        """
        super().__init__()
        self.conv = nn.Conv2d(c1, 1, 1, bias=False).requires_grad_(False)
        x = torch.arange(c1, dtype=torch.float)
        self.conv.weight.data[:] = nn.Parameter(x.view(1, c1, 1, 1))
        self.c1 = c1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the DFL module to input tensor and return transformed output."""
        b, _, a = x.shape  # batch, channels, anchors
        return self.conv(x.view(b, 4, self.c1, a).transpose(2, 1).softmax(1)).view(b, 4, a)
        # return self.conv(x.view(b, self.c1, 4, a).softmax(1)).view(b, 4, a)


class Proto(nn.Module):
    """Ultralytics YOLO models mask Proto module for segmentation models."""

    def __init__(self, c1: int, c_: int = 256, c2: int = 32):
        """Initialize the Ultralytics YOLO models mask Proto module with specified number of protos and masks.

        Args:
            c1 (int): Input channels.
            c_ (int): Intermediate channels.
            c2 (int): Output channels (number of protos).
        """
        super().__init__()
        self.cv1 = Conv(c1, c_, k=3)
        self.upsample = nn.ConvTranspose2d(c_, c_, 2, 2, 0, bias=True)  # nn.Upsample(scale_factor=2, mode='nearest')
        self.cv2 = Conv(c_, c_, k=3)
        self.cv3 = Conv(c_, c2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Perform a forward pass through layers using an upsampled input image."""
        return self.cv3(self.cv2(self.upsample(self.cv1(x))))


class HGStem(nn.Module):
    """StemBlock of PPHGNetV2 with 5 convolutions and one maxpool2d.

    https://github.com/PaddlePaddle/PaddleDetection/blob/develop/ppdet/modeling/backbones/hgnet_v2.py
    """

    def __init__(self, c1: int, cm: int, c2: int):
        """Initialize the StemBlock of PPHGNetV2.

        Args:
            c1 (int): Input channels.
            cm (int): Middle channels.
            c2 (int): Output channels.
        """
        super().__init__()
        self.stem1 = Conv(c1, cm, 3, 2, act=nn.ReLU())
        self.stem2a = Conv(cm, cm // 2, 2, 1, 0, act=nn.ReLU())
        self.stem2b = Conv(cm // 2, cm, 2, 1, 0, act=nn.ReLU())
        self.stem3 = Conv(cm * 2, cm, 3, 2, act=nn.ReLU())
        self.stem4 = Conv(cm, c2, 1, 1, act=nn.ReLU())
        self.pool = nn.MaxPool2d(kernel_size=2, stride=1, padding=0, ceil_mode=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of a PPHGNetV2 backbone layer."""
        x = self.stem1(x)
        x = F.pad(x, [0, 1, 0, 1])
        x2 = self.stem2a(x)
        x2 = F.pad(x2, [0, 1, 0, 1])
        x2 = self.stem2b(x2)
        x1 = self.pool(x)
        x = torch.cat([x1, x2], dim=1)
        x = self.stem3(x)
        x = self.stem4(x)
        return x


class HGBlock(nn.Module):
    """HG_Block of PPHGNetV2 with 2 convolutions and LightConv.

    https://github.com/PaddlePaddle/PaddleDetection/blob/develop/ppdet/modeling/backbones/hgnet_v2.py
    """

    def __init__(
        self,
        c1: int,
        cm: int,
        c2: int,
        k: int = 3,
        n: int = 6,
        lightconv: bool = False,
        shortcut: bool = False,
        act: nn.Module = nn.ReLU(),
    ):
        """Initialize HGBlock with specified parameters.

        Args:
            c1 (int): Input channels.
            cm (int): Middle channels.
            c2 (int): Output channels.
            k (int): Kernel size.
            n (int): Number of LightConv or Conv blocks.
            lightconv (bool): Whether to use LightConv.
            shortcut (bool): Whether to use shortcut connection.
            act (nn.Module): Activation function.
        """
        super().__init__()
        block = LightConv if lightconv else Conv
        self.m = nn.ModuleList(block(c1 if i == 0 else cm, cm, k=k, act=act) for i in range(n))
        self.sc = Conv(c1 + n * cm, c2 // 2, 1, 1, act=act)  # squeeze conv
        self.ec = Conv(c2 // 2, c2, 1, 1, act=act)  # excitation conv
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of a PPHGNetV2 backbone layer."""
        y = [x]
        y.extend(m(y[-1]) for m in self.m)
        y = self.ec(self.sc(torch.cat(y, 1)))
        return y + x if self.add else y


class SPP(nn.Module):
    """Spatial Pyramid Pooling (SPP) layer https://arxiv.org/abs/1406.4729."""

    def __init__(self, c1: int, c2: int, k: tuple[int, ...] = (5, 9, 13)):
        """Initialize the SPP layer with input/output channels and pooling kernel sizes.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            k (tuple): Kernel sizes for max pooling.
        """
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * (len(k) + 1), c2, 1, 1)
        self.m = nn.ModuleList([nn.MaxPool2d(kernel_size=x, stride=1, padding=x // 2) for x in k])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the SPP layer, performing spatial pyramid pooling."""
        x = self.cv1(x)
        return self.cv2(torch.cat([x] + [m(x) for m in self.m], 1))


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast (SPPF) layer for YOLOv5 by Glenn Jocher."""

    def __init__(self, c1: int, c2: int, k: int = 5, n: int = 3, shortcut: bool = False):
        """Initialize the SPPF layer with given input/output channels and kernel size.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            k (int): Kernel size.
            n (int): Number of pooling iterations.
            shortcut (bool): Whether to use shortcut connection.

        Notes:
            This module is equivalent to SPP(k=(5, 9, 13)).
        """
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1, act=False)
        self.cv2 = Conv(c_ * (n + 1), c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.n = n
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply sequential pooling operations to input and return concatenated feature maps."""
        y = [self.cv1(x)]
        y.extend(self.m(y[-1]) for _ in range(getattr(self, "n", 3)))
        y = self.cv2(torch.cat(y, 1))
        return y + x if getattr(self, "add", False) else y


class OPRM(nn.Module):
    """Orthogonal Positional Residual Module optimized for small-object detection."""

    # 【猛药 1：缩小感受野】 将默认参数 k: int = 7 改为 k: int = 3
    def __init__(self, c1: int, c2: int, k: int = 3, positional_ratio: float = 0.5, router_reduction: int = 4):
        """Initialize OPRM.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            k (int): Kernel size for horizontal and vertical depthwise branches. (Changed to 3 for SOD)
            positional_ratio (float): Fraction of output channels routed to the positional branch.
            router_reduction (int): Reduction factor for the lightweight routing MLP.
        """
        super().__init__()
        if c2 < 2:
            raise ValueError("OPRM requires c2 >= 2 so identity and positional branches both exist.")

        self.c2 = c2
        self.k = k
        self.pre = Conv(c1, c2, 1, 1) if c1 != c2 else nn.Identity()
        self.shortcut = Conv(c1, c2, 1, 1, act=False) if c1 != c2 else nn.Identity()

        self.pos_channels = min(max(int(round(c2 * positional_ratio)), 1), c2 - 1)
        self.id_channels = c2 - self.pos_channels

        self.horizontal = Conv(
            self.pos_channels, self.pos_channels, k=(1, k), g=self.pos_channels, act=False
        )
        self.vertical = Conv(
            self.pos_channels, self.pos_channels, k=(k, 1), g=self.pos_channels, act=False
        )
        self.local = Conv(self.pos_channels, self.pos_channels, k=3, g=self.pos_channels, act=False)

        router_channels = max(self.pos_channels // max(router_reduction, 1), 8)
        self.router = nn.Sequential(
            nn.Conv2d(self.pos_channels * 3, router_channels, 1, bias=False),
            nn.SiLU(),
            nn.Conv2d(router_channels, self.pos_channels * 3, 1, bias=True),
        )
        self.fuse = Conv(c2, c2, 1, 1, act=False)

        # ==========================================
        # 【猛药 2：零初始化 (Zero-Initialization)】
        # 强制将最后的融合层权重清零，确保 Epoch 0 时是完美的恒等映射。
        # Ultralytics 的 Conv 模块内部包含 self.conv 和 self.bn
        # 我们针对 BN 层（如果存在）或 Conv 层进行零初始化
        # ==========================================
        if hasattr(self.fuse, 'bn'):
            nn.init.zeros_(self.fuse.bn.weight)
            nn.init.zeros_(self.fuse.bn.bias)
        elif hasattr(self.fuse, 'conv'):
            nn.init.zeros_(self.fuse.conv.weight)

    def _route(self, h_feat: torch.Tensor, v_feat: torch.Tensor, l_feat: torch.Tensor) -> torch.Tensor:
        """Generate competition weights from directional sum/difference descriptors."""
        width_response = h_feat.mean(dim=2, keepdim=True).mean(dim=3, keepdim=True)
        height_response = v_feat.mean(dim=3, keepdim=True).mean(dim=2, keepdim=True)
        local_response = l_feat.mean(dim=(2, 3), keepdim=True)

        sum_response = width_response + height_response
        diff_response = width_response - height_response
        descriptor = torch.cat((sum_response, diff_response, local_response), dim=1)

        route = self.router(descriptor)
        b = route.shape[0]

        # ==========================================
        # 【猛药 3：解绑特征互斥】
        # 将 .softmax(dim=1) 替换为 .sigmoid()
        # 允许三个方向的特征同时被激活，防止在 P2 这种极其嘈杂的层中发生“权重跑死”
        # ==========================================
        return route.view(b, 3, self.pos_channels, 1, 1).sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Enhance positional sensitivity with direction-routed residual aggregation."""
        y = self.pre(x)
        identity, positional = torch.split(y, (self.id_channels, self.pos_channels), dim=1)

        h_feat = self.horizontal(positional)
        v_feat = self.vertical(positional)
        l_feat = self.local(positional)
        route = self._route(h_feat, v_feat, l_feat)

        positional = route[:, 0] * h_feat + route[:, 1] * v_feat + route[:, 2] * l_feat

        # 这里你原来的代码用的就是 Concat，非常好，直接保留
        residual = self.fuse(torch.cat((identity, positional), dim=1))

        # 此时残差由于零初始化，初始值为 0，完美保持预训练权重不被破坏
        return self.shortcut(x) + residual


class OCOPRM(nn.Module):
    """Orthogonal-Channel OPRM with branch decorrelation for enhanced small-object detection."""

    def __init__(
        self, 
        c1: int, 
        c2: int, 
        k: int = 3,
        positional_ratio: float = 0.25,
        router_reduction: int = 4,
        router: str = 'sigmoid',
        orth_mode: str = 'hv',
        orth_dim: int = 8,
        residual_scale_init: float = 0.0
    ):
        """Initialize OCOPRM with orthogonal channel decomposition.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            k (int): Kernel size for horizontal and vertical depthwise branches.
            positional_ratio (float): Fraction of output channels routed to the positional branch.
            router_reduction (int): Reduction factor for the lightweight routing MLP.
            router (str): Router type ('sigmoid' or 'softmax').
            orth_mode (str): Orthogonal mode ('none', 'hv', or 'all').
            orth_dim (int): Dimension for decorrelation computation.
            residual_scale_init (float): Initial value for residual scale parameter.
        """
        super().__init__()
        
        if c2 < 2:
            raise ValueError("OCOPRM requires c2 >= 2 so identity and positional branches both exist.")
        
        self.c2 = c2
        self.k = k
        self.pre = Conv(c1, c2, 1, 1) if c1 != c2 else nn.Identity()
        self.shortcut = Conv(c1, c2, 1, 1, act=False) if c1 != c2 else nn.Identity()
        
        self.pos_channels = min(max(int(round(c2 * positional_ratio)), 1), c2 - 1)
        self.id_channels = c2 - self.pos_channels
        
        # Three-branch depthwise convolutions
        self.horizontal = Conv(
            self.pos_channels, self.pos_channels, k=(1, k), g=self.pos_channels, act=False
        )
        self.vertical = Conv(
            self.pos_channels, self.pos_channels, k=(k, 1), g=self.pos_channels, act=False
        )
        self.local = Conv(self.pos_channels, self.pos_channels, k=3, g=self.pos_channels, act=False)
        
        # Joint spatial routing
        self.router_type = router
        if router != 'none':
            router_in_ch = self.id_channels + 3 * self.pos_channels
            router_ch = max(router_in_ch // max(router_reduction, 1), 8)
            self.router = nn.Sequential(
                Conv(router_in_ch, router_ch, 1, 1),
                Conv(router_ch, router_ch, 3, 1),
                nn.Conv2d(router_ch, 3, 1, bias=True),
            )
        else:
            self.router = None
        
        # Fusion layer (normal initialization)
        self.fuse = Conv(c2, c2, 1, 1, act=False)
        
        # Residual scale parameter (gamma)
        self.residual_scale = nn.Parameter(
            torch.tensor(residual_scale_init), requires_grad=True
        )
        
        # Configuration parameters
        self.orth_mode = orth_mode
        self.orth_dim = orth_dim
        
        # Auxiliary cache for training
        self.aux_cache = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with joint spatial routing."""
        # Clear cache at the beginning
        self.aux_cache = {}
        
        y = self.pre(x)
        identity, positional = torch.split(y, (self.id_channels, self.pos_channels), dim=1)
        
        # Three-branch convolutions
        h_feat = self.horizontal(positional)
        v_feat = self.vertical(positional)
        l_feat = self.local(positional)
        
        # Joint spatial routing
        if self.router is not None:
            concat_feat = torch.cat([identity, h_feat, v_feat, l_feat], dim=1)
            route_map = self.router(concat_feat)  # [B, 3, H, W]
            
            if self.router_type == 'sigmoid':
                route_weight = torch.sigmoid(route_map)
                # Fixed division by 3 for scale stability
                positional = (
                    route_weight[:, 0:1] * h_feat +
                    route_weight[:, 1:2] * v_feat +
                    route_weight[:, 2:3] * l_feat
                ) / 3.0
            elif self.router_type == 'softmax':
                route_weight = route_map.softmax(dim=1)
                positional = (
                    route_weight[:, 0:1] * h_feat +
                    route_weight[:, 1:2] * v_feat +
                    route_weight[:, 2:3] * l_feat
                )
            else:
                positional = h_feat + v_feat + l_feat
        else:
            positional = h_feat + v_feat + l_feat
        
        # Fusion output
        residual = self.fuse(torch.cat((identity, positional), dim=1))
        residual = residual * self.residual_scale
        output = self.shortcut(x) + residual
        
        # Compute decorrelation loss during training
        if self.training and self.orth_mode != 'none':
            orth_loss, branch_sim = self._compute_decorrelation_loss(h_feat, v_feat, l_feat)
            self.aux_cache['orth_loss'] = orth_loss
            self.aux_cache['branch_similarity'] = branch_sim
        
        return output

    def _compute_decorrelation_loss(self, h, v, l):
        """Compute branch response decorrelation loss in FP32."""
        B, C, H, W = h.shape
        
        # Force FP32 computation
        h = h.float()
        v = v.float()
        l = l.float()
        
        # Adaptive pooling to reduce spatial dimensions
        pool_size = min(self.orth_dim, H, W)
        h_pool = F.adaptive_avg_pool2d(h, pool_size)
        v_pool = F.adaptive_avg_pool2d(v, pool_size)
        l_pool = F.adaptive_avg_pool2d(l, pool_size)
        
        # Flatten
        h_flat = h_pool.view(B, -1)
        v_flat = v_pool.view(B, -1)
        l_flat = l_pool.view(B, -1)
        
        # Centering
        h_flat = h_flat - h_flat.mean(dim=1, keepdim=True)
        v_flat = v_flat - v_flat.mean(dim=1, keepdim=True)
        l_flat = l_flat - l_flat.mean(dim=1, keepdim=True)
        
        # L2 normalization with eps
        h_flat = F.normalize(h_flat, p=2, dim=1, eps=1e-8)
        v_flat = F.normalize(v_flat, p=2, dim=1, eps=1e-8)
        l_flat = F.normalize(l_flat, p=2, dim=1, eps=1e-8)
        
        # Compute pairwise cosine similarity squared
        sim_hv = (h_flat * v_flat).sum(dim=1).pow(2).mean()
        sim_hl = (h_flat * l_flat).sum(dim=1).pow(2).mean()
        sim_vl = (v_flat * l_flat).sum(dim=1).pow(2).mean()
        
        # Select loss based on orth_mode
        if self.orth_mode == 'hv':
            orth_loss = sim_hv
        elif self.orth_mode == 'all':
            orth_loss = (sim_hv + sim_hl + sim_vl) / 3.0
        else:
            orth_loss = h.sum() * 0.0
        
        # Statistics for logging
        branch_sim = {
            'sim_hv': sim_hv.detach(),
            'sim_hl': sim_hl.detach(),
            'sim_vl': sim_vl.detach()
        }
        
        return orth_loss, branch_sim

    def clear_aux_cache(self):
        """Clear auxiliary cache."""
        self.aux_cache = {}

    def pop_aux_cache(self):
        """Pop and return auxiliary cache."""
        cache = self.aux_cache.copy()
        self.aux_cache = {}
        return cache


class OCOPRMv2(nn.Module):
    """Orthogonal-Channel OPRM v2: channel-wise directional routing, residual-safe.

    Differences vs :class:`OCOPRM` (each fixes a measured defect):

    * Router is **channel-wise from global GAP descriptors** of h/v/l only.
      v1 routes per-pixel from a full-resolution 3x3 conv that also consumes the
      identity bypass; measured on trained checkpoints, 35% of v1's routing weights
      collapsed below 0.05, i.e. the positional branch was switched off.
    * Router output bias is initialised to ``router_init_bias`` (sigmoid ~ 0.88)
      so routing starts "nearly fully open" and cannot collapse silently.
    * The hard-coded ``/ 3.0`` divisor is replaced by a learnable scalar ``alpha``
      (init 1.0). Under L2 weight decay the fixed divisor biased the optimiser
      against the weaker positional path (measured fuse compensation only 0.41-1.08).
    * The residual scale lives in ``fuse.bn.weight`` (per-channel, and excluded from
      weight decay by Ultralytics' parameter grouping) instead of a single scalar in
      the decay group, and is zero-initialised so the module starts as exact identity.
    * Route logic is factored into :meth:`_route` so it can be unit-tested/overridden.
    """

    N_BRANCH = 3  # constant number of directional branches

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 3,
        positional_ratio: float = 0.25,
        router_reduction: int = 4,
        router_init_bias: float = 2.0,
        alpha_init: float = 1.0,
        orth_mode: str = 'none',
        orth_dim: int = 8,
    ):
        """Initialize OCOPRMv2.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            k (int): Kernel size of the horizontal/vertical strip branches.
            positional_ratio (float): Fraction of channels going to the positional branch.
            router_reduction (int): Reduction factor of the routing MLP.
            router_init_bias (float): Initial bias of the routing head (near-open init).
            alpha_init (float): Initial value of the learnable branch-combination scale.
            orth_mode (str): Branch decorrelation mode ('none', 'hv' or 'all').
            orth_dim (int): Pooling size used by the decorrelation loss.
        """
        super().__init__()

        assert orth_mode in ('none', 'hv', 'all'), f"invalid orth_mode: {orth_mode}"
        assert 0.0 < positional_ratio < 1.0, f"invalid positional_ratio: {positional_ratio}"
        if c2 < 2:
            raise ValueError("OCOPRMv2 requires c2 >= 2 so identity and positional branches both exist.")

        self.c2 = c2
        self.k = k
        self.orth_mode = orth_mode
        self.orth_dim = orth_dim
        self.aux_cache = {}

        self.pre = Conv(c1, c2, 1, 1) if c1 != c2 else nn.Identity()
        self.shortcut = Conv(c1, c2, 1, 1, act=False) if c1 != c2 else nn.Identity()

        self.pos_channels = min(max(int(round(c2 * positional_ratio)), 1), c2 - 1)
        self.id_channels = c2 - self.pos_channels
        pc = self.pos_channels

        # Directional strip branches (depthwise, linear)
        self.horizontal = Conv(pc, pc, k=(1, k), g=pc, act=False)
        self.vertical = Conv(pc, pc, k=(k, 1), g=pc, act=False)
        self.local = Conv(pc, pc, k=3, g=pc, act=False)

        # Channel-wise routing from global descriptors of h/v/l only
        router_in = self.N_BRANCH * pc
        router_ch = max(router_in // max(router_reduction, 1), 8)
        self.router = nn.Sequential(
            nn.Linear(router_in, router_ch, bias=False),
            nn.SiLU(),
            nn.Linear(router_ch, router_in, bias=True),
        )
        nn.init.zeros_(self.router[-1].weight)
        nn.init.constant_(self.router[-1].bias, router_init_bias)

        # Learnable branch-combination scale (replaces the fixed / 3.0)
        self.alpha = nn.Parameter(torch.tensor(alpha_init), requires_grad=True)

        # Fusion layer; zero-init BN keeps the module an exact identity at step 0
        self.fuse = Conv(c2, c2, 1, 1, act=False)
        with torch.no_grad():
            nn.init.zeros_(self.fuse.bn.weight)
            nn.init.zeros_(self.fuse.bn.bias)

    def _route(self, h: torch.Tensor, v: torch.Tensor, l: torch.Tensor) -> torch.Tensor:
        """Channel-wise routing weights of shape [B, N_BRANCH, pos_channels, 1, 1]."""
        batch, pc = h.shape[0], h.shape[1]
        descriptor = torch.cat((h.mean(dim=(2, 3)), v.mean(dim=(2, 3)), l.mean(dim=(2, 3))), dim=1)
        route = self.router(descriptor).sigmoid()
        return route.view(batch, self.N_BRANCH, pc, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with channel-wise directional routing."""
        self.aux_cache = {}

        y = self.pre(x)
        identity, positional = torch.split(y, (self.id_channels, self.pos_channels), dim=1)

        h_feat = self.horizontal(positional)
        v_feat = self.vertical(positional)
        l_feat = self.local(positional)

        route = self._route(h_feat, v_feat, l_feat)
        positional = self.alpha * (route[:, 0] * h_feat + route[:, 1] * v_feat + route[:, 2] * l_feat)

        residual = self.fuse(torch.cat((identity, positional), dim=1))
        output = self.shortcut(x) + residual

        if self.training and self.orth_mode != 'none':
            orth_loss, branch_sim = self._compute_decorrelation_loss(h_feat, v_feat, l_feat)
            self.aux_cache['orth_loss'] = orth_loss
            self.aux_cache['branch_similarity'] = branch_sim

        return output

    def _compute_decorrelation_loss(self, h: torch.Tensor, v: torch.Tensor, l: torch.Tensor):
        """Compute branch response decorrelation loss in FP32 (only what is needed)."""
        batch = h.shape[0]
        pool = min(self.orth_dim, h.shape[2], h.shape[3])

        def _flat(t):
            t = F.adaptive_avg_pool2d(t.float(), pool).reshape(batch, -1)
            t = t - t.mean(dim=1, keepdim=True)
            return F.normalize(t, p=2, dim=1, eps=1e-8)

        hf, vf, lf = _flat(h), _flat(v), _flat(l)
        sim_hv = (hf * vf).sum(dim=1).pow(2).mean()

        if self.orth_mode == 'hv':
            return sim_hv, {'sim_hv': sim_hv.detach()}

        sim_hl = (hf * lf).sum(dim=1).pow(2).mean()
        sim_vl = (vf * lf).sum(dim=1).pow(2).mean()
        return (sim_hv + sim_hl + sim_vl) / 3.0, {
            'sim_hv': sim_hv.detach(),
            'sim_hl': sim_hl.detach(),
            'sim_vl': sim_vl.detach(),
        }

    def clear_aux_cache(self):
        """Clear auxiliary cache."""
        self.aux_cache = {}

    def pop_aux_cache(self):
        """Pop and return auxiliary cache."""
        cache = self.aux_cache.copy()
        self.aux_cache = {}
        return cache


class TextureAdapter(nn.Module):
    """Low-level texture preservation using Edge Residual (Unsharp Masking)."""

    def __init__(self, c1: int, c2: int):
        """Initialize the texture adapter."""
        super().__init__()
        self.align = Conv(c1, c2, 1, 1, act=False)
        self.avg_pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        self.tex_conv = Conv(c2, c2, 3, 1, act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Preserve local textures and edges while adapting channel dimensions."""
        x_aligned = self.align(x)
        # 【核心理论落地】：计算局部平均，并构造高频边缘残差
        x_avg = self.avg_pool(x_aligned)
        edge_residual = x_aligned - x_avg
        return self.tex_conv(edge_residual)


class UpRefine(nn.Module):
    """Lightweight semantic refinement without spatial upsampling."""

    def __init__(self, c1: int, c2: int):
        """Initialize the semantic refine block (Upsampling is handled by YAML)."""
        super().__init__()
        # 🚨 绝对干净，没有 Upsample
        self.cv1 = Conv(c1, c2, 1, 1)
        self.cv2 = Conv(c2, c2, 3, 1, act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Refine high-level semantic features before fusion."""
        return self.cv2(self.cv1(x))


class TGFuse(nn.Module):
    """Texture-Guided Fusion with Dynamic Shape Failsafe."""

    def __init__(
        self,
        c_high: int,
        c_low: int,
        c2: int,
        gate_reduction: int = 4,
        use_texture_adapter: bool = True,
        use_gate: bool = True,
    ):
        """Initialize TGFuse."""
        super().__init__()
        self.high_refine = UpRefine(c_high, c2)
        self.low_adapter = TextureAdapter(c_low, c2) if use_texture_adapter else Conv(c_low, c2, 1, 1, act=False)
        self.use_gate = use_gate

        gate_channels = max(c2 // max(gate_reduction, 1), 8)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c2 * 2, gate_channels, 1, bias=False),
            nn.SiLU(),
            nn.Conv2d(gate_channels, c2 * 2, 1, bias=True),
        )
        self.mix = Conv(c2, c2, 3, 1, act=False)

    def forward(self, x: list[torch.Tensor] | tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """Fuse high-level semantics and low-level textures with explicit selective gating."""
        high, low = x

        # 【第一道保险】：进入精炼前，如果 high 的尺寸不对，强行对齐到 low
        if high.shape[2:] != low.shape[2:]:
            high = F.interpolate(high, size=low.shape[2:], mode="nearest")

        high = self.high_refine(high)
        low = self.low_adapter(low)

        # 【第二道保险】：拼接前，如果尺寸被意外改变，再次强行对齐！
        if high.shape[2:] != low.shape[2:]:
            high = F.interpolate(high, size=low.shape[2:], mode="nearest")

        if self.use_gate:
            joint = torch.cat((high, low), dim=1) # 有了保险，这里绝对不会再报错
            gate = self.gate(joint).view(joint.shape[0], 2, -1, 1, 1).softmax(dim=1)
            fused = high * gate[:, 0] + low * gate[:, 1]
        else:
            fused = high + low

        return self.mix(fused)


class FDTGFuse(nn.Module):
    """Frequency-Decoupled Texture-Guided Fusion for enhanced small-object detection."""

    def __init__(
        self,
        c_high: int,
        c_low: int,
        c2: int,
        texture_mode: str = 'avg_residual',
        fusion_mode: str = 'sigmoid_residual',
        gaussian_sigma: float = 1.5,
        tcacs_source: bool = False,
        nc: int = 80,
        gate_reduction: int = 4,
        avg_pool_count_include_pad: bool = True,
    ):
        """Initialize FDTGFuse with frequency decomposition.

        Args:
            c_high (int): High-level feature channels.
            c_low (int): Low-level feature channels.
            c2 (int): Output channels.
            texture_mode (str): Texture extraction mode ('avg_residual', 'gaussian_residual').
            fusion_mode (str): Fusion mode ('sigmoid_residual', 'residual_no_gate',
                'dual_residual', 'structure_only'). 'dual_residual' 与
                'structure_only' 需要 texture_mode='avg_residual'。
            gaussian_sigma (float): Gaussian kernel sigma for gaussian_residual mode.
            tcacs_source (bool): Whether this module is the TCACS source.
            nc (int): Number of classes for prototype initialization.
            gate_reduction (int): Reduction factor for gate channels.
            avg_pool_count_include_pad (bool): Legacy average-pool behaviour.
                ``True`` (default) keeps the original normalisation that counts the
                zero padding, which under-estimates the smoothed structure ``S`` in
                the outermost pixel ring (down to 4/9 at the corners) and therefore
                inflates the texture ``T = low - S`` near image borders. ``False``
                switches to unbiased border normalisation. Only affects
                ``texture_mode='avg_residual'``. Default is ``True`` so that all
                existing configs / checkpoints stay bit-for-bit reproducible.
        """
        super().__init__()
        
        # TCACS enabled flag (set externally)
        self._tcacs_enabled = False
        self.tcacs_source = tcacs_source
        
        # High-level feature refinement
        self.high_refine = nn.Sequential(
            Conv(c_high, c2, 1, 1),
            Conv(c2, c2, 3, 1, act=False)
        )
        
        # Low-level feature alignment (map to c2 channels)
        self.low_align = Conv(c_low, c2, 1, 1, act=False) if c_low != c2 else nn.Identity()
        
        # --- Defensive validation (batch-1 audit): fail loudly on config typos ---
        # Without these, an unknown enum silently leaves `texture` / `fused` unbound
        # in forward() and surfaces as a cryptic UnboundLocalError at runtime.
        assert texture_mode in ('avg_residual', 'direct', 'gaussian_residual'), (
            f"FDTGFuse: unknown texture_mode={texture_mode!r}; "
            f"expected one of ('avg_residual', 'direct', 'gaussian_residual')")
        assert fusion_mode in ('sigmoid_residual', 'residual_no_gate',
                               'dual_residual', 'structure_only'), (
            f"FDTGFuse: unknown fusion_mode={fusion_mode!r}; expected one of "
            f"('sigmoid_residual', 'residual_no_gate', 'dual_residual', 'structure_only')")
        assert gate_reduction >= 1, (
            f"FDTGFuse: gate_reduction must be >= 1, got {gate_reduction}")

        self.texture_mode = texture_mode
        self.fusion_mode = fusion_mode
        
        # Frequency decomposition
        if texture_mode == 'avg_residual':
            self.texture_adapter = Conv(c2, c2, 3, 1, act=False)
            # Gated border fix: count_include_pad=True (default) reproduces the legacy
            # behaviour; False gives an unbiased local mean so that S is not
            # under-estimated in the outermost ring.
            self.avg_pool = nn.AvgPool2d(
                kernel_size=3, stride=1, padding=1,
                count_include_pad=avg_pool_count_include_pad)
            self.avg_pool_count_include_pad = avg_pool_count_include_pad
            # low_struct_adapter 只在真正需要注入结构分量 S 的 fusion_mode 下创建，
            # 见下方 fusion_mode == 'dual_residual' / 'structure_only' 分支。
            # 原实现在此无条件创建，而主模型 fusion_mode='sigmoid_residual'
            # 从不读取它 → 2 层 1x1 Conv（5,312 参数）恒为死代码（已实测确认）。

        elif texture_mode == 'direct':
            # No frequency decomposition — texture comes directly from aligned low-level features.
            # Ablation: removes the avg-pool residual decomposition while keeping the same adapter count.
            self.texture_adapter = Conv(c2, c2, 3, 1, act=False)

        elif texture_mode == 'gaussian_residual':
            # 与 avg_residual 一致：low_struct_adapter 只在需要注入 S 的 fusion_mode 下创建
            self.texture_adapter = Conv(c2, c2, 3, 1, act=False)
            # Gaussian kernel (centered coordinates)
            kernel_size = 3
            coords = torch.arange(kernel_size).float() - (kernel_size - 1) / 2.0
            gaussian_1d = torch.exp(-coords**2 / (2 * gaussian_sigma**2))
            gaussian_2d = gaussian_1d[:, None] * gaussian_1d[None, :]
            gaussian_2d = gaussian_2d / gaussian_2d.sum()
            # Expand to [C2, 1, k, k] for depthwise convolution
            gaussian_kernel = gaussian_2d.view(1, 1, kernel_size, kernel_size).repeat(c2, 1, 1, 1)
            self.register_buffer('gaussian_kernel', gaussian_kernel)
        
        # Gate fusion
        gate_ch = max(c2 // gate_reduction, 8)
        
        if fusion_mode == 'sigmoid_residual':
            # Spatial gate for texture injection
            self.gate_conv = nn.Sequential(
                Conv(c2 * 2, gate_ch, 3, 1),
                nn.Conv2d(gate_ch, 1, 1, bias=True)
            )
            self.eta_t = nn.Parameter(torch.tensor(1.0), requires_grad=True)

        elif fusion_mode == 'residual_no_gate':
            # No gate — direct residual injection with learnable scale.
            # Keeps eta_t for consistent injection magnitude, but no gate_conv.
            self.eta_t = nn.Parameter(torch.tensor(1.0), requires_grad=True)

        elif fusion_mode == 'dual_residual':
            # 需要注入结构分量 S，故在此创建 low_struct_adapter
            assert texture_mode == 'avg_residual', (
                "fusion_mode='dual_residual' requires texture_mode='avg_residual'")
            self.low_struct_adapter = Conv(c2, c2, 1, 1, act=False)
            # Dual gates for texture and structure
            self.gate_texture = nn.Sequential(
                Conv(c2 * 2, gate_ch, 3, 1),
                nn.Conv2d(gate_ch, 1, 1, bias=True)
            )
            self.gate_struct = nn.Sequential(
                Conv(c2 * 2, gate_ch, 3, 1),
                nn.Conv2d(gate_ch, 1, 1, bias=True)
            )
            self.alpha_t = nn.Parameter(torch.tensor(0.5), requires_grad=True)
            self.alpha_s = nn.Parameter(torch.tensor(0.5), requires_grad=True)

        elif fusion_mode == 'structure_only':
            # Ablation: inject only smoothed structure S (avg-pool output), no residual texture T.
            # Requires texture_mode='avg_residual' so low_struct / low_struct_adapter exist.
            assert texture_mode == 'avg_residual', (
                "fusion_mode='structure_only' requires texture_mode='avg_residual'")
            self.low_struct_adapter = Conv(c2, c2, 1, 1, act=False)
            self.eta_t = nn.Parameter(torch.tensor(1.0), requires_grad=True)
        
        # Final mix layer
        self.mix = Conv(c2, c2, 3, 1, act=False)
        
        # Training-only projection head decouples contrastive supervision from detection features.
        if tcacs_source:
            projection_dim = min(64, c2)
            self.tcacs_projector = nn.Sequential(
                nn.Conv2d(c2, projection_dim, 1, bias=False),
                nn.BatchNorm2d(projection_dim),
                nn.SiLU(),
                nn.Conv2d(projection_dim, projection_dim, 1, bias=False),
            )
            self.register_buffer('prototypes', torch.zeros(nc, projection_dim))
            self.register_buffer('prototype_valid', torch.zeros(nc, dtype=torch.bool))
            self.prototype_momentum = 0.99
        
        # Auxiliary cache
        self.aux_cache = {}

    def forward(self, x):
        """Forward pass with frequency decomposition."""
        # Clear cache at the beginning
        self.aux_cache = {}
        
        # --- Defensive validation (batch-1 audit) ---
        # A bare tensor would unpack along dim 0 and silently mis-bind when batch == 2.
        assert isinstance(x, (list, tuple)) and len(x) == 2, (
            f"FDTGFuse expects a 2-element sequence [high, low], "
            f"got {type(x).__name__}"
            + (f" of length {len(x)}" if isinstance(x, (list, tuple)) else ""))
        high, low = x
        
        # Spatial alignment
        if high.shape[2:] != low.shape[2:]:
            high = F.interpolate(high, size=low.shape[2:], mode='nearest')
        
        # High-level feature refinement
        high_aligned = self.high_refine(high)
        
        # Low-level feature alignment
        low_aligned = self.low_align(low)
        
        # Frequency decomposition
        if self.texture_mode == 'avg_residual':
            # Frequency decomposition: 只保留结构 S 与纹理 T 的【相减关系】。
            # 注意：avg_pool 后的 low_struct 仅供 texture 的差值计算使用；
            # 主模型 fusion_mode='sigmoid_residual' 下 low_struct 不再被读取，
            # 故此处不再接 low_struct_adapter（原为死代码，已删）。
            low_struct = self.avg_pool(low_aligned)
            texture = low_aligned - low_struct
            texture = self.texture_adapter(texture)

        elif self.texture_mode == 'direct':
            # No frequency decomposition — use aligned low-level features directly as "texture" input.
            # Used for ablation to isolate the semantic gate from frequency decomposition.
            texture = self.texture_adapter(low_aligned)

        elif self.texture_mode == 'gaussian_residual':
            low_struct = F.conv2d(
                low_aligned,
                self.gaussian_kernel,
                padding=1,
                groups=low_aligned.shape[1]
            )
            texture = low_aligned - low_struct
            texture = self.texture_adapter(texture)
        
        # Gate fusion
        if self.fusion_mode == 'sigmoid_residual':
            joint = torch.cat([high_aligned, texture], dim=1)
            gate_t = torch.sigmoid(self.gate_conv(joint))
            fused = high_aligned + self.eta_t * gate_t * texture

        elif self.fusion_mode == 'residual_no_gate':
            # No semantic gate — add texture directly with learnable scale.
            # Ablation: removes the semantic gating mechanism while keeping frequency decomposition.
            fused = high_aligned + self.eta_t * texture

        elif self.fusion_mode == 'dual_residual':
            joint_t = torch.cat([high_aligned, texture], dim=1)
            gate_t = torch.sigmoid(self.gate_texture(joint_t))
            
            joint_s = torch.cat([high_aligned, low_struct], dim=1)
            gate_s = torch.sigmoid(self.gate_struct(joint_s))
            
            fused = high_aligned + self.alpha_t * gate_t * texture + self.alpha_s * gate_s * low_struct

        elif self.fusion_mode == 'structure_only':
            # Inject only the smoothed structural component S (post avg-pool, adapted), drop texture T.
            fused = high_aligned + self.eta_t * self.low_struct_adapter(low_struct)
        
        # Final mix
        output = self.mix(fused)
        
        # Cache TCACS tensors (only when training, tcacs_source, and tcacs_enabled)
        if self.training and self.tcacs_source and self._tcacs_enabled:
            texture_map = texture.abs().mean(dim=1, keepdim=True)
            
            if self.fusion_mode in ['sigmoid_residual', 'dual_residual']:
                texture_gate = gate_t
            else:
                texture_gate = torch.ones_like(texture_map)
            
            self.aux_cache['fused_feature'] = self.tcacs_projector(output)
            self.aux_cache['texture_map'] = texture_map
            self.aux_cache['texture_gate'] = texture_gate
            # Cache prototypes for TCACS loss computation
            self.aux_cache['prototypes'] = self.prototypes
            self.aux_cache['prototype_valid'] = self.prototype_valid
        
        return output

    def set_tcacs_enabled(self, enabled: bool):
        """Set TCACS enabled flag."""
        self._tcacs_enabled = enabled

    def clear_aux_cache(self):
        """Clear auxiliary cache."""
        self.aux_cache = {}

    def pop_aux_cache(self):
        """Pop and return auxiliary cache."""
        cache = self.aux_cache.copy()
        self.aux_cache = {}
        return cache


class STDFuseV2(nn.Module):
    """Structure-Texture Decoupled Fusion v2 — dual-path injection with asymmetric gating.

    Difference vs :class:`FDTGFuse` (the single architectural change of this variant):

    ``FDTGFuse`` decomposes the low-level feature into a smoothed structure component
    ``S`` and a texture residual ``T = low - S``, but then **discards S** and injects only
    ``T``. Its name ("Structure-Texture Decoupled Fusion") therefore over-promises. This
    module injects **both** components with **asymmetric gating**:

    ==================  =========================  ================================
    component           statistics                 gate that matches it
    ==================  =========================  ================================
    ``T`` (texture)     high-frequency, local       **spatial** gate  -> "where"
    ``S`` (structure)   low-frequency, global       **channel** gate  -> "which pattern"
    ==================  =========================  ================================

    Rationale: a gate should match the statistics of the signal it modulates. Gating the
    locally-correlated ``T`` channel-wise averages away the "where" information; gating the
    globally-correlated ``S`` spatially averages away the "which pattern" information.

    ``eta_t`` / ``gate_conv`` intentionally keep the **same sub-module names as FDTGFuse**
    so that the existing fair-initialisation pipeline (which matches state-dict keys by
    name) can be reused unchanged; the two arms then share an identical init procedure.
    ``alpha_s`` starts at ``0``, making the module numerically identical to
    ``FDTGFuse(texture_mode='avg_residual', fusion_mode='sigmoid_residual')`` at step 0 —
    verified bit-exact (max|delta| = 0). A non-zero learned ``alpha_s`` after training is
    therefore direct evidence that the network chose to use the structure branch.

    Args:
        c_high (int): channels of the high-level feature.
        c_low (int): channels of the low-level feature.
        c2 (int): output channels.
        gate_reduction (int): reduction factor of the gates.
        alpha_t_init (float): initial texture injection scale (stored as ``eta_t``).
        alpha_s_init (float): initial structure injection scale (0 => FDTGFuse-equal).
    """

    def __init__(self, c_high: int, c_low: int, c2: int, gate_reduction: int = 4,
                 alpha_t_init: float = 1.0, alpha_s_init: float = 0.0):
        super().__init__()
        assert gate_reduction >= 1, f"gate_reduction must be >= 1, got {gate_reduction}"

        # --- shared pre-processing (identical to FDTGFuse) ---
        self.high_refine = nn.Sequential(
            Conv(c_high, c2, 1, 1),
            Conv(c2, c2, 3, 1, act=False),
        )
        self.low_align = Conv(c_low, c2, 1, 1, act=False) if c_low != c2 else nn.Identity()

        # --- structure / texture decomposition (identical to FDTGFuse's avg_residual) ---
        # count_include_pad stays True to keep this variant single-variable against FDTGFuse.
        self.avg_pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        self.texture_adapter = Conv(c2, c2, 3, 1, act=False)
        self.struct_adapter = Conv(c2, c2, 1, 1, act=False)   # NEW: adapts S before injection

        gate_ch = max(c2 // gate_reduction, 8)

        # texture gate: SPATIAL -> [B, 1, H, W]   (name kept as FDTGFuse's `gate_conv`)
        self.gate_conv = nn.Sequential(
            Conv(c2 * 2, gate_ch, 3, 1),
            nn.Conv2d(gate_ch, 1, 1, bias=True),
        )
        # structure gate: CHANNEL -> [B, c2, 1, 1]   (NEW)
        self.gate_struct = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c2 * 2, gate_ch, 1, bias=False),
            nn.SiLU(),
            nn.Conv2d(gate_ch, c2, 1, bias=True),
        )

        # texture scale keeps FDTGFuse's name `eta_t`; structure scale is NEW
        self.eta_t = nn.Parameter(torch.tensor(float(alpha_t_init)), requires_grad=True)
        self.alpha_s = nn.Parameter(torch.tensor(float(alpha_s_init)), requires_grad=True)

        self.mix = Conv(c2, c2, 3, 1, act=False)
        self.aux_cache = {}

    def forward(self, x):
        """Fuse high-level and decoupled low-level features with asymmetric gates."""
        assert isinstance(x, (list, tuple)) and len(x) == 2, (
            f"STDFuseV2 expects a 2-element sequence [high, low], got {type(x).__name__}"
            + (f" of length {len(x)}" if isinstance(x, (list, tuple)) else ""))
        high, low = x

        if high.shape[2:] != low.shape[2:]:
            high = F.interpolate(high, size=low.shape[2:], mode='nearest')

        high_aligned = self.high_refine(high)
        low_aligned = self.low_align(low)

        # ---- decouple S (structure) / T (texture); T is defined by the difference ----
        low_struct = self.avg_pool(low_aligned)
        texture = self.texture_adapter(low_aligned - low_struct)
        structure = self.struct_adapter(low_struct)

        # ---- asymmetric gating: T spatial ("where"), S channel ("which pattern") ----
        gate_t = torch.sigmoid(self.gate_conv(torch.cat([high_aligned, texture], dim=1)))     # [B,1,H,W]
        gate_s = torch.sigmoid(self.gate_struct(torch.cat([high_aligned, structure], dim=1)))  # [B,c2,1,1]

        # ---- dual-path injection (with eta_t/alpha_s the module is FDTGFuse at alpha_s=0) ----
        fused = high_aligned + self.eta_t * gate_t * texture + self.alpha_s * gate_s * structure
        return self.mix(fused)

    def clear_aux_cache(self):
        """Clear auxiliary cache."""
        self.aux_cache = {}

    def pop_aux_cache(self):
        """Pop and return auxiliary cache."""
        cache = self.aux_cache.copy()
        self.aux_cache = {}
        return cache


class SemanticCompensation(nn.Module):
    """Cross-scale semantic compensation for P2 feature enhancement.

    Injects high-level semantic context from P3/P4 into P2 features
    before FDTGFuse fusion. Uses dual gating:
    - Channel gate: P4 global semantic -> P2 channel modulation (GAP + FC + Sigmoid)
    - Spatial gate: P3 aligned features -> P2 spatial attention (Conv + Sigmoid)
    The two gates are multiplied for fine-grained semantic guidance.

    All operations are 2D convolutions, fully compatible with RKNN NPU deployment.

    Args:
        c_p3 (int): Channels of P3 fused feature (semantic source, spatial).
        c_p4 (int): Channels of P4 fused feature (semantic source, channel).
        c_p2 (int): Channels of P2 backbone feature (target to refine).
        bottleneck (int): Bottleneck channels for channel gate. Default 16.
    """

    def __init__(self, c_p3: int, c_p4: int, c_p2: int, bottleneck: int = 16, gate_mode: str = 'dual'):
        super().__init__()
        # --- Defensive validation (batch-1 audit) ---
        # A typo (e.g. 'dula') used to leave BOTH gates as None, silently degrading the
        # module to a single learnable scalar (1 parameter) with no error raised.
        assert gate_mode in ('dual', 'channel', 'spatial'), (
            f"SemanticCompensation: unknown gate_mode={gate_mode!r}; "
            f"expected one of ('dual', 'channel', 'spatial')")

        bottleneck = max(bottleneck, 8)
        self.gate_mode = gate_mode

        # Channel-level gate: P4 global semantic context -> P2 channel modulation
        # [B, C_p4, H, W] -> GAP -> [B, C_p4, 1, 1] -> FC -> [B, C_p2, 1, 1]
        if gate_mode in ('dual', 'channel'):
            self.channel_gate = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(c_p4, bottleneck, 1, bias=False),
                nn.SiLU(),
                nn.Conv2d(bottleneck, c_p2, 1, bias=True),
                nn.Sigmoid(),
            )
        else:
            self.channel_gate = None

        # Spatial-level gate: P3 aligned features -> P2 spatial attention
        # P3 is upsampled to P2 resolution, then conv produces [B, 1, H, W]
        if gate_mode in ('dual', 'spatial'):
            self.spatial_gate = nn.Sequential(
                nn.Conv2d(c_p3, c_p2, 1, bias=False),
                nn.SiLU(),
                nn.Conv2d(c_p2, 1, 3, padding=1, bias=True),
                nn.Sigmoid(),
            )
        else:
            self.spatial_gate = None

        # Learnable residual weight (init=0, identity start for stable training)
        self.res_weight = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        """Refine P2 features with cross-scale semantic compensation.

        Args:
            x: list of [p3_fused, p4_fused, p2_raw] from parse_model multi-input.
              - p3_fused: [B, C_p3, H3, W3] - P3 features (partial semantic, spatial).
              - p4_fused: [B, C_p4, H4, W4] - P4 features (strong semantic).
              - p2_raw: [B, C_p2, H2, W2] - Raw P2 backbone features (spatial detail).

        Returns:
            Refined P2: [B, C_p2, H2, W2].
        """
        p3_fused, p4_fused, p2_raw = x

        # Channel gate: [B, C_p2, 1, 1] - which channels to enhance
        if self.channel_gate is not None:
            ch_g = self.channel_gate(p4_fused)
        else:
            ch_g = 1.0

        # Spatial gate: [B, 1, H2, W2] - where to enhance
        if self.spatial_gate is not None:
            # Upsample P3 to P2 resolution if needed
            if p3_fused.shape[-2:] != p2_raw.shape[-2:]:
                p3_up = F.interpolate(p3_fused, size=p2_raw.shape[-2:], mode='nearest')
            else:
                p3_up = p3_fused
            sp_g = self.spatial_gate(p3_up)
        else:
            sp_g = 1.0

        # Dual gating: channel × spatial -> fine-grained semantic compensation
        compensation = ch_g * sp_g  # [B, C_p2, H2, W2]
        p2_refined = p2_raw * (1.0 + self.res_weight * compensation)
        return p2_refined


class SemanticCompensationV2(nn.Module):
    """V2 of SemanticCompensation: additive semantic injection + bidirectional gating.

    Fixes three limitations of V1 (SemanticCompensation):
      1. V1 was purely multiplicative (p2_raw * (1 + w * comp)) and never injected
         the actual semantic *content* of P3/P4 into P2. V2 adds an additive
         `sem_inject` branch that projects P3 semantics onto P2 (true compensation).
      2. V1 gates were sigmoid (0~1), so they could only amplify. V2 uses tanh
         gates with `gate = 1 + ch_g * sp_g in [0, 2]`, enabling both suppression
         and amplification of each (channel, spatial) location.
      3. V1 shared a single scalar `res_weight` across all channels. V2 uses a
         per-channel `sem_weight` vector (init 0 -> identity start), letting each
         channel learn how much semantic content to inject.

    Args:
        c_p3 (int): Channels of P3 fused feature (semantic source, spatial).
        c_p4 (int): Channels of P4 fused feature (semantic source, channel).
        c_p2 (int): Channels of P2 backbone feature (target to refine).
        bottleneck (int): Bottleneck channels for gates and injector. Default 16.
    """

    def __init__(self, c_p3: int, c_p4: int, c_p2: int, bottleneck: int = 16):
        super().__init__()
        bottleneck = max(bottleneck, 8)

        # Channel gate: P4 global semantic -> per-channel modulation (tanh, bidirectional)
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c_p4, bottleneck, 1, bias=False),
            nn.SiLU(),
            nn.Conv2d(bottleneck, c_p2, 1, bias=True),
            nn.Tanh(),
        )

        # Spatial gate: P3 aligned features -> spatial modulation (tanh, bidirectional)
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(c_p3, c_p2, 1, bias=False),
            nn.SiLU(),
            nn.Conv2d(c_p2, 1, 3, padding=1, bias=True),
            nn.Tanh(),
        )

        # Semantic injector: P3 -> P2 additive compensation (bottleneck-compressed)
        self.sem_inject = nn.Sequential(
            nn.Conv2d(c_p3, bottleneck, 1, bias=False),
            nn.SiLU(),
            nn.Conv2d(bottleneck, c_p2, 1, bias=True),
        )

        # Per-channel injection weight, init 0 -> identity start (p2_refined == p2_raw)
        self.sem_weight = nn.Parameter(torch.zeros(c_p2, 1, 1))

    def forward(self, x):
        """Refine P2 with cross-scale semantic compensation.

        Args:
            x: list of [p3_fused, p4_fused, p2_raw].
              - p3_fused: [B, C_p3, H3, W3] - P3 features (spatial semantic source).
              - p4_fused: [B, C_p4, H4, W4] - P4 features (strong global semantic).
              - p2_raw: [B, C_p2, H2, W2] - Raw P2 backbone features (spatial detail).

        Returns:
            Refined P2: [B, C_p2, H2, W2].
        """
        p3_fused, p4_fused, p2_raw = x

        if p3_fused.shape[-2:] != p2_raw.shape[-2:]:
            p3_up = F.interpolate(p3_fused, size=p2_raw.shape[-2:], mode='nearest')
        else:
            p3_up = p3_fused

        # Channel gate: [B, C_p2, 1, 1], tanh in [-1, 1]
        ch_g = self.channel_gate(p4_fused)
        # Spatial gate: [B, 1, H2, W2], tanh in [-1, 1]
        sp_g = self.spatial_gate(p3_up)
        # Bidirectional combined gate: [B, C_p2, H2, W2] in [0, 2]
        gate = 1.0 + ch_g * sp_g

        # Additive semantic content injection: [B, C_p2, H2, W2]
        sem = self.sem_inject(p3_up)

        p2_refined = p2_raw * gate + self.sem_weight * sem
        return p2_refined



class SemanticCompensationV3(nn.Module):
    """Lightweight cross-scale coupled semantic compensation (V3).

    Difference from V1 (`SemanticCompensation`): in V1 the channel guidance (from P4)
    and the spatial guidance (from P3) are produced *independently* and only meet at
    the final product `ch_g * sp_g`. V3 introduces **semantic coupling**: the very
    same P4 global semantic embedding that produces the channel guidance is also
    injected into the spatial branch as a conditioning signal, so that "which
    channels" and "which locations" are decided under one shared global semantic
    context.

    V3 is also markedly lighter than V1: the spatial branch first compresses P3 down
    to a small bottleneck (default 8) instead of projecting it to c_p2, and its 3x3
    refinement is depth-wise.

        P4 -> GAP -> proj --> [B, b, 1, 1] --+--> channel_gate --> [B, c_p2, 1, 1]
                                             |                          (x)
                                             +--> conditioning --> [B, b, 1, 1]   |
        P3 -> upsample -> compress --> [B, b, H2, W2]                            |
                                         + conditioning -> DW 3x3 -> 1x1 -> Sigmoid
                                         --> spatial_gate --> [B, 1, H2, W2]

        compensation = channel_gate * spatial_gate        # [B, c_p2, H2, W2]
        p2_refined   = p2_raw * (1 + res_weight * compensation)

    Identity initialization: `res_weight` is a zero-initialized scalar, hence at
    startup `p2_refined == p2_raw` exactly (no additive semantic injection).

    No attention / transformer / SE / CBAM / ECA / dynamic conv is used; only plain
    2D convolutions, pooling and elementwise ops (RKNN-friendly).

    Args:
        c_p3 (int): Channels of P3 fused feature (semantic source, spatial).
        c_p4 (int): Channels of P4 fused feature (semantic source, global).
        c_p2 (int): Channels of P2 backbone feature (target to refine).
        bottleneck (int): Shared compact width for the coupling. Default 8.
    """

    def __init__(self, c_p3: int, c_p4: int, c_p2: int, bottleneck: int = 8):
        super().__init__()
        bottleneck = max(int(bottleneck), 8)

        # P4 global semantic embedding: [B, c_p4, H, W] -> [B, bottleneck, 1, 1]
        self.semantic_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c_p4, bottleneck, 1, bias=False),
            nn.SiLU(),
        )

        # P4 global semantics -> P2 channel guidance
        self.channel_gate = nn.Sequential(
            nn.Conv2d(bottleneck, c_p2, 1, bias=True),
            nn.Sigmoid(),
        )

        # P3 -> compact spatial representation (compress to bottleneck first)
        self.spatial_proj = nn.Conv2d(c_p3, bottleneck, 1, bias=False)

        # P4 global semantics -> spatial conditioning (this is the coupling)
        self.semantic_spatial_proj = nn.Conv2d(bottleneck, bottleneck, 1, bias=False)

        # Lightweight depth-wise spatial refinement
        self.spatial_refine = nn.Conv2d(bottleneck, bottleneck, 3, padding=1, groups=bottleneck, bias=False)

        # -> single-channel spatial guidance
        self.spatial_out = nn.Sequential(
            nn.Conv2d(bottleneck, 1, 1, bias=True),
            nn.Sigmoid(),
        )

        # Exact identity initialization (res_weight == 0 -> p2_refined == p2_raw)
        self.res_weight = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        """Refine P2 with coupled cross-scale semantic compensation.

        Args:
            x: list of [p3_fused, p4_fused, p2_raw] from parse_model multi-input.
              - p3_fused: [B, c_p3, H3, W3] - P3 features (partial semantic, spatial).
              - p4_fused: [B, c_p4, H4, W4] - P4 features (strong global semantic).
              - p2_raw: [B, c_p2, H2, W2] - Raw P2 backbone features (spatial detail).

        Returns:
            Refined P2: [B, c_p2, H2, W2] (identical shape to p2_raw).
        """
        p3_fused, p4_fused, p2_raw = x

        # Global semantic descriptor: [B, bottleneck, 1, 1]
        sem_global = self.semantic_proj(p4_fused)

        # Channel guidance: [B, c_p2, 1, 1]
        ch_g = self.channel_gate(sem_global)

        # Align P3 to P2 resolution
        if p3_fused.shape[-2:] != p2_raw.shape[-2:]:
            p3_up = F.interpolate(p3_fused, size=p2_raw.shape[-2:], mode='nearest')
        else:
            p3_up = p3_fused

        # P3 compact spatial representation: [B, bottleneck, H2, W2]
        p3_sem = self.spatial_proj(p3_up)

        # P4 global semantics as spatial condition: [B, bottleneck, 1, 1] (broadcast)
        global_cond = self.semantic_spatial_proj(sem_global)

        # Cross-scale semantic coupling + lightweight refinement
        spatial_feat = self.spatial_refine(p3_sem + global_cond)

        # Spatial guidance: [B, 1, H2, W2]
        sp_g = self.spatial_out(spatial_feat)

        # Joint guidance: [B, c_p2, H2, W2]
        compensation = ch_g * sp_g

        # Residual semantic modulation (identity start)
        return p2_raw * (1.0 + self.res_weight * compensation)


class P2Adapter(nn.Module):
    """Lightweight direct feature-modulation adapter (supplementary ablation exp2).

    Replaces SemanticCompensation's cross-scale guided gating with an equal-scale
    direct modulation: a 1x1 point-wise projection -> 3x3 depth-wise conv -> 1x1
    point-wise projection, plus a zero-initialized residual scale. This lets the
    network modulate P2 features on its own, without P3/P4 guidance signals,
    keeping a comparable parameter budget to the channel+spatial gates it replaces.
    """
    def __init__(self, c: int, bottleneck: int = 16):
        super().__init__()
        bottleneck = max(int(bottleneck), 8)
        self.pw = Conv(c, bottleneck, 1, 1)                       # 1x1 point-wise
        self.dw = Conv(bottleneck, bottleneck, 3, 1, g=bottleneck, act=False)  # 3x3 depth-wise
        self.pw2 = Conv(bottleneck, c, 1, 1, act=False)           # 1x1 point-wise
        self.res_weight = nn.Parameter(torch.zeros(1))            # zero-init for stable start

    def forward(self, x):
        return x * (1.0 + self.res_weight * self.pw2(self.dw(self.pw(x))))

class SPDDownsample(nn.Module):
    """Space-to-Depth downsampling with lightweight channel compression (STC-YOLO).

    Information-preserving downsampling for the P2 -> P3 transition. A plain
    stride-2 convolution subsamples the feature map and therefore discards 3/4 of
    the spatial positions; here the input is first rearranged into 2x2 sub-grids by
    Space-to-Depth (pixel unshuffle, scale=2) so that every input pixel is kept, and
    the 4x-expanded channels are then compressed back to the required width by a
    point-wise convolution.

        input : [B, C1,   H,   W  ]
        S2D   : [B, 4*C1, H/2, W/2]
        output: [B, C2,   H/2, W/2]

    Args:
        c1 (int): Input channels.
        c2 (int): Output channels.
    """

    def __init__(self, c1: int, c2: int):
        """Initialize the Space-to-Depth stage and the 1x1 channel-compression conv."""
        super().__init__()
        self.c2 = c2
        self.pw = Conv(4 * c1, c2, k=1, s=1)  # 1x1 Conv + BN + SiLU

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply Space-to-Depth then channel compression.

        Args:
            x (torch.Tensor): Input tensor of shape [B, C1, H, W].

        Returns:
            (torch.Tensor): Output tensor of shape [B, C2, H/2, W/2].
        """
        # Space-to-Depth (scale=2): [B, C1, H, W] -> [B, 4*C1, H/2, W/2]
        x = torch.cat(
            (x[:, :, 0::2, 0::2], x[:, :, 0::2, 1::2], x[:, :, 1::2, 0::2], x[:, :, 1::2, 1::2]),
            dim=1,
        )
        return self.pw(x)


class SPDDownsampleV2(nn.Module):
    """Space-to-Depth downsampling with spatial aggregation (V2).

    Fixes the failure mode of V1 (`SPDDownsample`): V1's Space-to-Depth is a pure
    zero-parameter rearrangement and is followed only by a 1x1 point-wise conv, so
    **no cross-position interaction happens anywhere in the downsample** - the
    aliasing inherent to stride-2 subsampling is passed on unattenuated to P3 and
    every later layer. A 3x3 stride-2 convolution, by contrast, acts as a learnable
    anti-aliasing low-pass filter before decimation.

    V2 keeps the information-preserving S2D rearrangement and then restores spatial
    aggregation with a depth-wise 3x3, followed by a 1x1 compression:

        input : [B, C1,   H,   W  ]
        S2D   : [B, 4*C1, H/2, W/2]
        DW3x3 : [B, 4*C1, H/2, W/2]   (per-channel aggregation, groups = 4*C1)
        PW1x1 : [B, C2,   H/2, W/2]

    Still lighter than a plain 3x3 stride-2 conv (params ~18.7K vs 37.0K at C1=C2=64),
    but no longer degenerate.

    Args:
        c1 (int): Input channels.
        c2 (int): Output channels.
    """

    def __init__(self, c1: int, c2: int):
        """Initialize the Space-to-Depth stage, depth-wise aggregation and 1x1 compression."""
        super().__init__()
        self.c2 = c2
        self.dw = Conv(4 * c1, 4 * c1, k=3, s=1, g=4 * c1)  # depth-wise 3x3 + BN + SiLU
        self.pw = Conv(4 * c1, c2, k=1, s=1)                 # 1x1 + BN + SiLU

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply Space-to-Depth, depth-wise aggregation, then channel compression.

        Args:
            x (torch.Tensor): Input tensor of shape [B, C1, H, W].

        Returns:
            (torch.Tensor): Output tensor of shape [B, C2, H/2, W/2].
        """
        # Space-to-Depth (scale=2): [B, C1, H, W] -> [B, 4*C1, H/2, W/2]
        x = torch.cat(
            (x[:, :, 0::2, 0::2], x[:, :, 0::2, 1::2], x[:, :, 1::2, 0::2], x[:, :, 1::2, 1::2]),
            dim=1,
        )
        return self.pw(self.dw(x))


class C1(nn.Module):
    """CSP Bottleneck with 1 convolution."""

    def __init__(self, c1: int, c2: int, n: int = 1):
        """Initialize the CSP Bottleneck with 1 convolution.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of convolutions.
        """
        super().__init__()
        self.cv1 = Conv(c1, c2, 1, 1)
        self.m = nn.Sequential(*(Conv(c2, c2, 3) for _ in range(n)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply convolution and residual connection to input tensor."""
        y = self.cv1(x)
        return self.m(y) + y


class C2(nn.Module):
    """CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5):
        """Initialize a CSP Bottleneck with 2 convolutions.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c2, 1)  # optional act=FReLU(c2)
        # self.attention = ChannelAttention(2 * self.c)  # or SpatialAttention()
        self.m = nn.Sequential(*(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the CSP bottleneck with 2 convolutions."""
        a, b = self.cv1(x).chunk(2, 1)
        return self.cv2(torch.cat((self.m(a), b), 1))


class C2f(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, g: int = 1, e: float = 0.5):
        """Initialize a CSP bottleneck with 2 convolutions.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass using split() instead of chunk()."""
        y = self.cv1(x).split((self.c, self.c), 1)
        y = [y[0], y[1]]
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class C3(nn.Module):
    """CSP Bottleneck with 3 convolutions."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5):
        """Initialize the CSP Bottleneck with 3 convolutions.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, k=((1, 1), (3, 3)), e=1.0) for _ in range(n)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the CSP bottleneck with 3 convolutions."""
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class C3x(C3):
    """C3 module with cross-convolutions."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5):
        """Initialize C3 module with cross-convolutions.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__(c1, c2, n, shortcut, g, e)
        self.c_ = int(c2 * e)
        self.m = nn.Sequential(*(Bottleneck(self.c_, self.c_, shortcut, g, k=((1, 3), (3, 1)), e=1) for _ in range(n)))


class RepC3(nn.Module):
    """Rep C3."""

    def __init__(self, c1: int, c2: int, n: int = 3, e: float = 1.0):
        """Initialize RepC3 module with RepConv blocks.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of RepConv blocks.
            e (float): Expansion ratio.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.m = nn.Sequential(*[RepConv(c_, c_) for _ in range(n)])
        self.cv3 = Conv(c_, c2, 1, 1) if c_ != c2 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of RepC3 module."""
        return self.cv3(self.m(self.cv1(x)) + self.cv2(x))


class C3TR(C3):
    """C3 module with TransformerBlock()."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5):
        """Initialize C3 module with TransformerBlock.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Transformer blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        self.m = TransformerBlock(c_, c_, 4, n)


class C3Ghost(C3):
    """C3 module with GhostBottleneck()."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5):
        """Initialize C3 module with GhostBottleneck.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Ghost bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)  # hidden channels
        self.m = nn.Sequential(*(GhostBottleneck(c_, c_) for _ in range(n)))


class GhostBottleneck(nn.Module):
    """Ghost Bottleneck https://github.com/huawei-noah/Efficient-AI-Backbones."""

    def __init__(self, c1: int, c2: int, k: int = 3, s: int = 1):
        """Initialize Ghost Bottleneck module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            k (int): Kernel size.
            s (int): Stride.
        """
        super().__init__()
        c_ = c2 // 2
        self.conv = nn.Sequential(
            GhostConv(c1, c_, 1, 1),  # pw
            DWConv(c_, c_, k, s, act=False) if s == 2 else nn.Identity(),  # dw
            GhostConv(c_, c2, 1, 1, act=False),  # pw-linear
        )
        self.shortcut = (
            nn.Sequential(DWConv(c1, c1, k, s, act=False), Conv(c1, c2, 1, 1, act=False)) if s == 2 else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply skip connection and addition to input tensor."""
        return self.conv(x) + self.shortcut(x)


class Bottleneck(nn.Module):
    """Standard bottleneck."""

    def __init__(
        self, c1: int, c2: int, shortcut: bool = True, g: int = 1, k: tuple[int, int] = (3, 3), e: float = 0.5
    ):
        """Initialize a standard bottleneck module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            shortcut (bool): Whether to use shortcut connection.
            g (int): Groups for convolutions.
            k (tuple): Kernel sizes for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply bottleneck with optional shortcut connection."""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class BottleneckCSP(nn.Module):
    """CSP Bottleneck https://github.com/WongKinYiu/CrossStagePartialNetworks."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5):
        """Initialize CSP Bottleneck.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = nn.Conv2d(c1, c_, 1, 1, bias=False)
        self.cv3 = nn.Conv2d(c_, c_, 1, 1, bias=False)
        self.cv4 = Conv(2 * c_, c2, 1, 1)
        self.bn = nn.BatchNorm2d(2 * c_)  # applied to cat(cv2, cv3)
        self.act = nn.SiLU()
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply CSP bottleneck with 4 convolutions."""
        y1 = self.cv3(self.m(self.cv1(x)))
        y2 = self.cv2(x)
        return self.cv4(self.act(self.bn(torch.cat((y1, y2), 1))))


class ResNetBlock(nn.Module):
    """ResNet block with standard convolution layers."""

    def __init__(self, c1: int, c2: int, s: int = 1, e: int = 4):
        """Initialize ResNet block.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            s (int): Stride.
            e (int): Expansion ratio.
        """
        super().__init__()
        c3 = e * c2
        self.cv1 = Conv(c1, c2, k=1, s=1, act=True)
        self.cv2 = Conv(c2, c2, k=3, s=s, p=1, act=True)
        self.cv3 = Conv(c2, c3, k=1, act=False)
        self.shortcut = nn.Sequential(Conv(c1, c3, k=1, s=s, act=False)) if s != 1 or c1 != c3 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the ResNet block."""
        return F.relu(self.cv3(self.cv2(self.cv1(x))) + self.shortcut(x))


class ResNetLayer(nn.Module):
    """ResNet layer with multiple ResNet blocks."""

    def __init__(self, c1: int, c2: int, s: int = 1, is_first: bool = False, n: int = 1, e: int = 4):
        """Initialize ResNet layer.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            s (int): Stride.
            is_first (bool): Whether this is the first layer.
            n (int): Number of ResNet blocks.
            e (int): Expansion ratio.
        """
        super().__init__()
        self.is_first = is_first

        if self.is_first:
            self.layer = nn.Sequential(
                Conv(c1, c2, k=7, s=2, p=3, act=True), nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
            )
        else:
            blocks = [ResNetBlock(c1, c2, s, e=e)]
            blocks.extend([ResNetBlock(e * c2, c2, 1, e=e) for _ in range(n - 1)])
            self.layer = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the ResNet layer."""
        return self.layer(x)


class MaxSigmoidAttnBlock(nn.Module):
    """Max Sigmoid attention block."""

    def __init__(self, c1: int, c2: int, nh: int = 1, ec: int = 128, gc: int = 512, scale: bool = False):
        """Initialize MaxSigmoidAttnBlock.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            nh (int): Number of heads.
            ec (int): Embedding channels.
            gc (int): Guide channels.
            scale (bool): Whether to use learnable scale parameter.
        """
        super().__init__()
        self.nh = nh
        self.hc = c2 // nh
        self.ec = Conv(c1, ec, k=1, act=False) if c1 != ec else None
        self.gl = nn.Linear(gc, ec)
        self.bias = nn.Parameter(torch.zeros(nh))
        self.proj_conv = Conv(c1, c2, k=3, s=1, act=False)
        self.scale = nn.Parameter(torch.ones(1, nh, 1, 1)) if scale else 1.0

    def forward(self, x: torch.Tensor, guide: torch.Tensor) -> torch.Tensor:
        """Forward pass of MaxSigmoidAttnBlock.

        Args:
            x (torch.Tensor): Input tensor.
            guide (torch.Tensor): Guide tensor.

        Returns:
            (torch.Tensor): Output tensor after attention.
        """
        bs, _, h, w = x.shape

        guide = self.gl(guide)
        guide = guide.view(bs, guide.shape[1], self.nh, self.hc)
        embed = self.ec(x) if self.ec is not None else x
        embed = embed.view(bs, self.nh, self.hc, h, w)

        aw = torch.einsum("bmchw,bnmc->bmhwn", embed, guide)
        aw = aw.max(dim=-1)[0]
        aw = aw / (self.hc**0.5)
        aw = aw + self.bias[None, :, None, None]
        aw = aw.sigmoid() * self.scale

        x = self.proj_conv(x)
        x = x.view(bs, self.nh, -1, h, w)
        x = x * aw.unsqueeze(2)
        return x.view(bs, -1, h, w)


class C2fAttn(nn.Module):
    """C2f module with an additional attn module."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        ec: int = 128,
        nh: int = 1,
        gc: int = 512,
        shortcut: bool = False,
        g: int = 1,
        e: float = 0.5,
    ):
        """Initialize C2f module with attention mechanism.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Bottleneck blocks.
            ec (int): Embedding channels for attention.
            nh (int): Number of heads for attention.
            gc (int): Guide channels for attention.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((3 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))
        self.attn = MaxSigmoidAttnBlock(self.c, self.c, gc=gc, ec=ec, nh=nh)

    def forward(self, x: torch.Tensor, guide: torch.Tensor) -> torch.Tensor:
        """Forward pass through C2f layer with attention.

        Args:
            x (torch.Tensor): Input tensor.
            guide (torch.Tensor): Guide tensor for attention.

        Returns:
            (torch.Tensor): Output tensor after processing.
        """
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        y.append(self.attn(y[-1], guide))
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x: torch.Tensor, guide: torch.Tensor) -> torch.Tensor:
        """Forward pass using split() instead of chunk().

        Args:
            x (torch.Tensor): Input tensor.
            guide (torch.Tensor): Guide tensor for attention.

        Returns:
            (torch.Tensor): Output tensor after processing.
        """
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        y.append(self.attn(y[-1], guide))
        return self.cv2(torch.cat(y, 1))


class ImagePoolingAttn(nn.Module):
    """ImagePoolingAttn: Enhance the text embeddings with image-aware information."""

    def __init__(
        self, ec: int = 256, ch: tuple[int, ...] = (), ct: int = 512, nh: int = 8, k: int = 3, scale: bool = False
    ):
        """Initialize ImagePoolingAttn module.

        Args:
            ec (int): Embedding channels.
            ch (tuple): Channel dimensions for feature maps.
            ct (int): Channel dimension for text embeddings.
            nh (int): Number of attention heads.
            k (int): Kernel size for pooling.
            scale (bool): Whether to use learnable scale parameter.
        """
        super().__init__()

        nf = len(ch)
        self.query = nn.Sequential(nn.LayerNorm(ct), nn.Linear(ct, ec))
        self.key = nn.Sequential(nn.LayerNorm(ec), nn.Linear(ec, ec))
        self.value = nn.Sequential(nn.LayerNorm(ec), nn.Linear(ec, ec))
        self.proj = nn.Linear(ec, ct)
        self.scale = nn.Parameter(torch.tensor([0.0]), requires_grad=True) if scale else 1.0
        self.projections = nn.ModuleList([nn.Conv2d(in_channels, ec, kernel_size=1) for in_channels in ch])
        self.im_pools = nn.ModuleList([nn.AdaptiveMaxPool2d((k, k)) for _ in range(nf)])
        self.ec = ec
        self.nh = nh
        self.nf = nf
        self.hc = ec // nh
        self.k = k

    def forward(self, x: list[torch.Tensor], text: torch.Tensor) -> torch.Tensor:
        """Forward pass of ImagePoolingAttn.

        Args:
            x (list[torch.Tensor]): List of input feature maps.
            text (torch.Tensor): Text embeddings.

        Returns:
            (torch.Tensor): Enhanced text embeddings.
        """
        bs = x[0].shape[0]
        assert len(x) == self.nf
        num_patches = self.k**2
        x = [pool(proj(x)).view(bs, -1, num_patches) for (x, proj, pool) in zip(x, self.projections, self.im_pools)]
        x = torch.cat(x, dim=-1).transpose(1, 2)
        q = self.query(text)
        k = self.key(x)
        v = self.value(x)

        # q = q.reshape(1, text.shape[1], self.nh, self.hc).repeat(bs, 1, 1, 1)
        q = q.reshape(bs, -1, self.nh, self.hc)
        k = k.reshape(bs, -1, self.nh, self.hc)
        v = v.reshape(bs, -1, self.nh, self.hc)

        aw = torch.einsum("bnmc,bkmc->bmnk", q, k)
        aw = aw / (self.hc**0.5)
        aw = F.softmax(aw, dim=-1)

        x = torch.einsum("bmnk,bkmc->bnmc", aw, v)
        x = self.proj(x.reshape(bs, -1, self.ec))
        return x * self.scale + text


class ContrastiveHead(nn.Module):
    """Implements contrastive learning head for region-text similarity in vision-language models."""

    def __init__(self):
        """Initialize ContrastiveHead with region-text similarity parameters."""
        super().__init__()
        # NOTE: use -10.0 to keep the init cls loss consistency with other losses
        self.bias = nn.Parameter(torch.tensor([-10.0]))
        self.logit_scale = nn.Parameter(torch.ones([]) * torch.tensor(1 / 0.07).log())

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Forward function of contrastive learning.

        Args:
            x (torch.Tensor): Image features.
            w (torch.Tensor): Text features.

        Returns:
            (torch.Tensor): Similarity scores.
        """
        x = F.normalize(x, dim=1, p=2)
        w = F.normalize(w, dim=-1, p=2)
        x = torch.einsum("bchw,bkc->bkhw", x, w)
        return x * self.logit_scale.exp() + self.bias


class BNContrastiveHead(nn.Module):
    """Batch Norm Contrastive Head using batch norm instead of l2-normalization.

    Args:
        embed_dims (int): Embed dimensions of text and image features.
    """

    def __init__(self, embed_dims: int):
        """Initialize BNContrastiveHead.

        Args:
            embed_dims (int): Embedding dimensions for features.
        """
        super().__init__()
        self.norm = nn.BatchNorm2d(embed_dims)
        # NOTE: use -10.0 to keep the init cls loss consistency with other losses
        self.bias = nn.Parameter(torch.tensor([-10.0]))
        # use -1.0 is more stable
        self.logit_scale = nn.Parameter(-1.0 * torch.ones([]))

    def fuse(self):
        """Fuse the batch normalization layer in the BNContrastiveHead module."""
        del self.norm
        del self.bias
        del self.logit_scale
        self.forward = self.forward_fuse

    @staticmethod
    def forward_fuse(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Passes image features through unchanged after fusing."""
        return x

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Forward function of contrastive learning with batch normalization.

        Args:
            x (torch.Tensor): Image features.
            w (torch.Tensor): Text features.

        Returns:
            (torch.Tensor): Similarity scores.
        """
        x = self.norm(x)
        w = F.normalize(w, dim=-1, p=2)

        x = torch.einsum("bchw,bkc->bkhw", x, w)
        return x * self.logit_scale.exp() + self.bias


class RepBottleneck(Bottleneck):
    """Rep bottleneck."""

    def __init__(
        self, c1: int, c2: int, shortcut: bool = True, g: int = 1, k: tuple[int, int] = (3, 3), e: float = 0.5
    ):
        """Initialize RepBottleneck.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            shortcut (bool): Whether to use shortcut connection.
            g (int): Groups for convolutions.
            k (tuple): Kernel sizes for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__(c1, c2, shortcut, g, k, e)
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = RepConv(c1, c_, k[0], 1)


class RepCSP(C3):
    """Repeatable Cross Stage Partial Network (RepCSP) module for efficient feature extraction."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5):
        """Initialize RepCSP layer.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of RepBottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)  # hidden channels
        self.m = nn.Sequential(*(RepBottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)))


class RepNCSPELAN4(nn.Module):
    """CSP-ELAN."""

    def __init__(self, c1: int, c2: int, c3: int, c4: int, n: int = 1):
        """Initialize CSP-ELAN layer.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            c3 (int): Intermediate channels.
            c4 (int): Intermediate channels for RepCSP.
            n (int): Number of RepCSP blocks.
        """
        super().__init__()
        self.c = c3 // 2
        self.cv1 = Conv(c1, c3, 1, 1)
        self.cv2 = nn.Sequential(RepCSP(c3 // 2, c4, n), Conv(c4, c4, 3, 1))
        self.cv3 = nn.Sequential(RepCSP(c4, c4, n), Conv(c4, c4, 3, 1))
        self.cv4 = Conv(c3 + (2 * c4), c2, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through RepNCSPELAN4 layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend((m(y[-1])) for m in [self.cv2, self.cv3])
        return self.cv4(torch.cat(y, 1))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in [self.cv2, self.cv3])
        return self.cv4(torch.cat(y, 1))


class ELAN1(RepNCSPELAN4):
    """ELAN1 module with 4 convolutions."""

    def __init__(self, c1: int, c2: int, c3: int, c4: int):
        """Initialize ELAN1 layer.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            c3 (int): Intermediate channels.
            c4 (int): Intermediate channels for convolutions.
        """
        super().__init__(c1, c2, c3, c4)
        self.c = c3 // 2
        self.cv1 = Conv(c1, c3, 1, 1)
        self.cv2 = Conv(c3 // 2, c4, 3, 1)
        self.cv3 = Conv(c4, c4, 3, 1)
        self.cv4 = Conv(c3 + (2 * c4), c2, 1, 1)


class AConv(nn.Module):
    """AConv."""

    def __init__(self, c1: int, c2: int):
        """Initialize AConv module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
        """
        super().__init__()
        self.cv1 = Conv(c1, c2, 3, 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through AConv layer."""
        x = torch.nn.functional.avg_pool2d(x, 2, 1, 0, False, True)
        return self.cv1(x)


class ADown(nn.Module):
    """ADown."""

    def __init__(self, c1: int, c2: int):
        """Initialize ADown module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
        """
        super().__init__()
        self.c = c2 // 2
        self.cv1 = Conv(c1 // 2, self.c, 3, 2, 1)
        self.cv2 = Conv(c1 // 2, self.c, 1, 1, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through ADown layer."""
        x = torch.nn.functional.avg_pool2d(x, 2, 1, 0, False, True)
        x1, x2 = x.chunk(2, 1)
        x1 = self.cv1(x1)
        x2 = torch.nn.functional.max_pool2d(x2, 3, 2, 1)
        x2 = self.cv2(x2)
        return torch.cat((x1, x2), 1)


class SPPELAN(nn.Module):
    """SPP-ELAN."""

    def __init__(self, c1: int, c2: int, c3: int, k: int = 5):
        """Initialize SPP-ELAN block.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            c3 (int): Intermediate channels.
            k (int): Kernel size for max pooling.
        """
        super().__init__()
        self.c = c3
        self.cv1 = Conv(c1, c3, 1, 1)
        self.cv2 = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.cv3 = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.cv4 = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.cv5 = Conv(4 * c3, c2, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through SPPELAN layer."""
        y = [self.cv1(x)]
        y.extend(m(y[-1]) for m in [self.cv2, self.cv3, self.cv4])
        return self.cv5(torch.cat(y, 1))


class CBLinear(nn.Module):
    """CBLinear."""

    def __init__(self, c1: int, c2s: list[int], k: int = 1, s: int = 1, p: int | None = None, g: int = 1):
        """Initialize CBLinear module.

        Args:
            c1 (int): Input channels.
            c2s (list[int]): List of output channel sizes.
            k (int): Kernel size.
            s (int): Stride.
            p (int | None): Padding.
            g (int): Groups.
        """
        super().__init__()
        self.c2s = c2s
        self.conv = nn.Conv2d(c1, sum(c2s), k, s, autopad(k, p), groups=g, bias=True)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Forward pass through CBLinear layer."""
        return self.conv(x).split(self.c2s, dim=1)


class CBFuse(nn.Module):
    """CBFuse."""

    def __init__(self, idx: list[int]):
        """Initialize CBFuse module.

        Args:
            idx (list[int]): Indices for feature selection.
        """
        super().__init__()
        self.idx = idx

    def forward(self, xs: list[torch.Tensor]) -> torch.Tensor:
        """Forward pass through CBFuse layer.

        Args:
            xs (list[torch.Tensor]): List of input tensors.

        Returns:
            (torch.Tensor): Fused output tensor.
        """
        target_size = xs[-1].shape[2:]
        res = [F.interpolate(x[self.idx[i]], size=target_size, mode="nearest") for i, x in enumerate(xs[:-1])]
        return torch.sum(torch.stack(res + xs[-1:]), dim=0)


class C3f(nn.Module):
    """Faster Implementation of CSP Bottleneck with 3 convolutions."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, g: int = 1, e: float = 0.5):
        """Initialize CSP bottleneck layer with three convolutions.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv((2 + n) * c_, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck(c_, c_, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through C3f layer."""
        y = [self.cv2(x), self.cv1(x)]
        y.extend(m(y[-1]) for m in self.m)
        return self.cv3(torch.cat(y, 1))


class C3k2(C2f):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
    ):
        """Initialize C3k2 module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of blocks.
            c3k (bool): Whether to use C3k blocks.
            e (float): Expansion ratio.
            attn (bool): Whether to use attention blocks.
            g (int): Groups for convolutions.
            shortcut (bool): Whether to use shortcut connections.
        """
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            nn.Sequential(
                Bottleneck(self.c, self.c, shortcut, g),
                PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1)),
            )
            if attn
            else C3k(self.c, self.c, 2, shortcut, g)
            if c3k
            else Bottleneck(self.c, self.c, shortcut, g)
            for _ in range(n)
        )


class C3k(C3):
    """C3k is a CSP bottleneck module with customizable kernel sizes for feature extraction in neural networks."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True, g: int = 1, e: float = 0.5, k: int = 3):
        """Initialize C3k module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of Bottleneck blocks.
            shortcut (bool): Whether to use shortcut connections.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
            k (int): Kernel size.
        """
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)  # hidden channels
        # self.m = nn.Sequential(*(RepBottleneck(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n)))
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n)))


class RepVGGDW(torch.nn.Module):
    """RepVGGDW is a class that represents a depth-wise convolutional block in RepVGG architecture."""

    def __init__(self, ed: int) -> None:
        """Initialize RepVGGDW module.

        Args:
            ed (int): Input and output channels.
        """
        super().__init__()
        self.conv = Conv(ed, ed, 7, 1, 3, g=ed, act=False)
        self.conv1 = Conv(ed, ed, 3, 1, 1, g=ed, act=False)
        self.dim = ed
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Perform a forward pass of the RepVGGDW block.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after applying the depth-wise convolution.
        """
        return self.act(self.conv(x) + self.conv1(x))

    def forward_fuse(self, x: torch.Tensor) -> torch.Tensor:
        """Perform a forward pass of the fused RepVGGDW block.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after applying the depth-wise convolution.
        """
        return self.act(self.conv(x))

    @torch.no_grad()
    def fuse(self):
        """Fuse the convolutional layers in the RepVGGDW block.

        This method fuses the convolutional layers and updates the weights and biases accordingly.
        """
        if not hasattr(self, "conv1"):
            return  # already fused
        conv = fuse_conv_and_bn(self.conv.conv, self.conv.bn)
        conv1 = fuse_conv_and_bn(self.conv1.conv, self.conv1.bn)

        conv_w = conv.weight
        conv_b = conv.bias
        conv1_w = conv1.weight
        conv1_b = conv1.bias

        conv1_w = torch.nn.functional.pad(conv1_w, [2, 2, 2, 2])

        final_conv_w = conv_w + conv1_w
        final_conv_b = conv_b + conv1_b

        conv.weight.data.copy_(final_conv_w)
        conv.bias.data.copy_(final_conv_b)

        self.conv = conv
        del self.conv1


class CIB(nn.Module):
    """Compact Inverted Block (CIB) module.

    Args:
        c1 (int): Number of input channels.
        c2 (int): Number of output channels.
        shortcut (bool, optional): Whether to add a shortcut connection. Defaults to True.
        e (float, optional): Scaling factor for the hidden channels. Defaults to 0.5.
        lk (bool, optional): Whether to use RepVGGDW for the third convolutional layer. Defaults to False.
    """

    def __init__(self, c1: int, c2: int, shortcut: bool = True, e: float = 0.5, lk: bool = False):
        """Initialize the CIB module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            shortcut (bool): Whether to use shortcut connection.
            e (float): Expansion ratio.
            lk (bool): Whether to use RepVGGDW.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = nn.Sequential(
            Conv(c1, c1, 3, g=c1),
            Conv(c1, 2 * c_, 1),
            RepVGGDW(2 * c_) if lk else Conv(2 * c_, 2 * c_, 3, g=2 * c_),
            Conv(2 * c_, c2, 1),
            Conv(c2, c2, 3, g=c2),
        )

        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the CIB module.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return x + self.cv1(x) if self.add else self.cv1(x)


class C2fCIB(C2f):
    """C2fCIB class represents a convolutional block with C2f and CIB modules.

    Args:
        c1 (int): Number of input channels.
        c2 (int): Number of output channels.
        n (int, optional): Number of CIB modules to stack. Defaults to 1.
        shortcut (bool, optional): Whether to use shortcut connection. Defaults to False.
        lk (bool, optional): Whether to use large kernel. Defaults to False.
        g (int, optional): Number of groups for grouped convolution. Defaults to 1.
        e (float, optional): Expansion ratio for CIB modules. Defaults to 0.5.
    """

    def __init__(
        self, c1: int, c2: int, n: int = 1, shortcut: bool = False, lk: bool = False, g: int = 1, e: float = 0.5
    ):
        """Initialize C2fCIB module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of CIB modules.
            shortcut (bool): Whether to use shortcut connection.
            lk (bool): Whether to use large kernel.
            g (int): Groups for convolutions.
            e (float): Expansion ratio.
        """
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(CIB(self.c, self.c, shortcut, e=1.0, lk=lk) for _ in range(n))


class Attention(nn.Module):
    """Attention module that performs self-attention on the input tensor.

    Args:
        dim (int): The input tensor dimension.
        num_heads (int): The number of attention heads.
        attn_ratio (float): The ratio of the attention key dimension to the head dimension.

    Attributes:
        num_heads (int): The number of attention heads.
        head_dim (int): The dimension of each attention head.
        key_dim (int): The dimension of the attention key.
        scale (float): The scaling factor for the attention scores.
        qkv (Conv): Convolutional layer for computing the query, key, and value.
        proj (Conv): Convolutional layer for projecting the attended values.
        pe (Conv): Convolutional layer for positional encoding.
    """

    def __init__(self, dim: int, num_heads: int = 8, attn_ratio: float = 0.5):
        """Initialize multi-head attention module.

        Args:
            dim (int): Input dimension.
            num_heads (int): Number of attention heads.
            attn_ratio (float): Attention ratio for key dimension.
        """
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.key_dim = int(self.head_dim * attn_ratio)
        self.scale = self.key_dim**-0.5
        nh_kd = self.key_dim * num_heads
        h = dim + nh_kd * 2
        self.qkv = Conv(dim, h, 1, act=False)
        self.proj = Conv(dim, dim, 1, act=False)
        self.pe = Conv(dim, dim, 3, 1, g=dim, act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass of the Attention module.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            (torch.Tensor): The output tensor after self-attention.
        """
        B, C, H, W = x.shape
        N = H * W
        qkv = self.qkv(x)
        q, k, v = qkv.view(B, self.num_heads, self.key_dim * 2 + self.head_dim, N).split(
            [self.key_dim, self.key_dim, self.head_dim], dim=2
        )

        attn = (q.transpose(-2, -1) @ k) * self.scale
        attn = attn.softmax(dim=-1)
        x = (v @ attn.transpose(-2, -1)).view(B, C, H, W) + self.pe(v.reshape(B, C, H, W))
        x = self.proj(x)
        return x


class PSABlock(nn.Module):
    """PSABlock class implementing a Position-Sensitive Attention block for neural networks.

    This class encapsulates the functionality for applying multi-head attention and feed-forward neural network layers
    with optional shortcut connections.

    Attributes:
        attn (Attention): Multi-head attention module.
        ffn (nn.Sequential): Feed-forward neural network module.
        add (bool): Flag indicating whether to add shortcut connections.

    Methods:
        forward: Performs a forward pass through the PSABlock, applying attention and feed-forward layers.

    Examples:
        Create a PSABlock and perform a forward pass
        >>> psablock = PSABlock(c=128, attn_ratio=0.5, num_heads=4, shortcut=True)
        >>> input_tensor = torch.randn(1, 128, 32, 32)
        >>> output_tensor = psablock(input_tensor)
    """

    def __init__(self, c: int, attn_ratio: float = 0.5, num_heads: int = 4, shortcut: bool = True) -> None:
        """Initialize the PSABlock.

        Args:
            c (int): Input and output channels.
            attn_ratio (float): Attention ratio for key dimension.
            num_heads (int): Number of attention heads.
            shortcut (bool): Whether to use shortcut connections.
        """
        super().__init__()

        self.attn = Attention(c, attn_ratio=attn_ratio, num_heads=num_heads)
        self.ffn = nn.Sequential(Conv(c, c * 2, 1), Conv(c * 2, c, 1, act=False))
        self.add = shortcut

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Execute a forward pass through PSABlock.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after attention and feed-forward processing.
        """
        x = x + self.attn(x) if self.add else self.attn(x)
        x = x + self.ffn(x) if self.add else self.ffn(x)
        return x


class PSA(nn.Module):
    """PSA class for implementing Position-Sensitive Attention in neural networks.

    This class encapsulates the functionality for applying position-sensitive attention and feed-forward networks to
    input tensors, enhancing feature extraction and processing capabilities.

    Attributes:
        c (int): Number of hidden channels after applying the initial convolution.
        cv1 (Conv): 1x1 convolution layer to reduce the number of input channels to 2*c.
        cv2 (Conv): 1x1 convolution layer to reduce the number of output channels to c1.
        attn (Attention): Attention module for position-sensitive attention.
        ffn (nn.Sequential): Feed-forward network for further processing.

    Methods:
        forward: Applies position-sensitive attention and feed-forward network to the input tensor.

    Examples:
        Create a PSA module and apply it to an input tensor
        >>> psa = PSA(c1=128, c2=128, e=0.5)
        >>> input_tensor = torch.randn(1, 128, 64, 64)
        >>> output_tensor = psa.forward(input_tensor)
    """

    def __init__(self, c1: int, c2: int, e: float = 0.5):
        """Initialize PSA module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            e (float): Expansion ratio.
        """
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)

        self.attn = Attention(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1))
        self.ffn = nn.Sequential(Conv(self.c, self.c * 2, 1), Conv(self.c * 2, self.c, 1, act=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Execute forward pass in PSA module.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after attention and feed-forward processing.
        """
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = b + self.attn(b)
        b = b + self.ffn(b)
        return self.cv2(torch.cat((a, b), 1))


class C2PSA(nn.Module):
    """C2PSA module with attention mechanism for enhanced feature extraction and processing.

    This module implements a convolutional block with attention mechanisms to enhance feature extraction and processing
    capabilities. It includes a series of PSABlock modules for self-attention and feed-forward operations.

    Attributes:
        c (int): Number of hidden channels.
        cv1 (Conv): 1x1 convolution layer to reduce the number of input channels to 2*c.
        cv2 (Conv): 1x1 convolution layer to reduce the number of output channels to c1.
        m (nn.Sequential): Sequential container of PSABlock modules for attention and feed-forward operations.

    Methods:
        forward: Performs a forward pass through the C2PSA module, applying attention and feed-forward operations.

    Examples:
        >>> c2psa = C2PSA(c1=256, c2=256, n=3, e=0.5)
        >>> input_tensor = torch.randn(1, 256, 64, 64)
        >>> output_tensor = c2psa(input_tensor)

    Notes:
        This module essentially is the same as PSA module, but refactored to allow stacking more PSABlock modules.
    """

    def __init__(self, c1: int, c2: int, n: int = 1, e: float = 0.5):
        """Initialize C2PSA module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of PSABlock modules.
            e (float): Expansion ratio.
        """
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)

        self.m = nn.Sequential(*(PSABlock(self.c, attn_ratio=0.5, num_heads=self.c // 64) for _ in range(n)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process the input tensor through a series of PSA blocks.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after processing.
        """
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = self.m(b)
        return self.cv2(torch.cat((a, b), 1))


class C2fPSA(C2f):
    """C2fPSA module with enhanced feature extraction using PSA blocks.

    This class extends the C2f module by incorporating PSA blocks for improved attention mechanisms and feature
    extraction.

    Attributes:
        c (int): Number of hidden channels.
        cv1 (Conv): 1x1 convolution layer to reduce the number of input channels to 2*c.
        cv2 (Conv): 1x1 convolution layer to reduce the number of output channels to c2.
        m (nn.ModuleList): List of PSABlock modules for feature extraction.

    Methods:
        forward: Performs a forward pass through the C2fPSA module.
        forward_split: Performs a forward pass using split() instead of chunk().

    Examples:
        >>> import torch
        >>> from ultralytics.nn.modules.block import C2fPSA
        >>> model = C2fPSA(c1=64, c2=64, n=3, e=0.5)
        >>> x = torch.randn(1, 64, 128, 128)
        >>> output = model(x)
        >>> print(output.shape)
    """

    def __init__(self, c1: int, c2: int, n: int = 1, e: float = 0.5):
        """Initialize C2fPSA module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            n (int): Number of PSABlock modules.
            e (float): Expansion ratio.
        """
        assert c1 == c2
        super().__init__(c1, c2, n=n, e=e)
        self.m = nn.ModuleList(PSABlock(self.c, attn_ratio=0.5, num_heads=max(self.c // 64, 1)) for _ in range(n))


class SCDown(nn.Module):
    """SCDown module for downsampling with separable convolutions.

    This module performs downsampling using a combination of pointwise and depthwise convolutions, which helps in
    efficiently reducing the spatial dimensions of the input tensor while maintaining the channel information.

    Attributes:
        cv1 (Conv): Pointwise convolution layer that reduces the number of channels.
        cv2 (Conv): Depthwise convolution layer that performs spatial downsampling.

    Methods:
        forward: Applies the SCDown module to the input tensor.

    Examples:
        >>> import torch
        >>> from ultralytics.nn.modules.block import SCDown
        >>> model = SCDown(c1=64, c2=128, k=3, s=2)
        >>> x = torch.randn(1, 64, 128, 128)
        >>> y = model(x)
        >>> print(y.shape)
        torch.Size([1, 128, 64, 64])
    """

    def __init__(self, c1: int, c2: int, k: int, s: int):
        """Initialize SCDown module.

        Args:
            c1 (int): Input channels.
            c2 (int): Output channels.
            k (int): Kernel size.
            s (int): Stride.
        """
        super().__init__()
        self.cv1 = Conv(c1, c2, 1, 1)
        self.cv2 = Conv(c2, c2, k=k, s=s, g=c2, act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply convolution and downsampling to the input tensor.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Downsampled output tensor.
        """
        return self.cv2(self.cv1(x))


class TorchVision(nn.Module):
    """TorchVision module to allow loading any torchvision model.

    This class provides a way to load a model from the torchvision library, optionally load pre-trained weights, and
    customize the model by truncating or unwrapping layers.

    Args:
        model (str): Name of the torchvision model to load.
        weights (str, optional): Pre-trained weights to load. Default is "DEFAULT".
        unwrap (bool, optional): Unwraps the model to a sequential containing all but the last `truncate` layers.
        truncate (int, optional): Number of layers to truncate from the end if `unwrap` is True. Default is 2.
        split (bool, optional): Returns output from intermediate child modules as list. Default is False.

    Attributes:
        m (nn.Module): The loaded torchvision model, possibly truncated and unwrapped.
    """

    def __init__(
        self, model: str, weights: str = "DEFAULT", unwrap: bool = True, truncate: int = 2, split: bool = False
    ):
        """Load the model and weights from torchvision.

        Args:
            model (str): Name of the torchvision model to load.
            weights (str): Pre-trained weights to load.
            unwrap (bool): Whether to unwrap the model.
            truncate (int): Number of layers to truncate.
            split (bool): Whether to split the output.
        """
        import torchvision  # scope for faster 'import ultralytics'

        super().__init__()
        if hasattr(torchvision.models, "get_model"):
            self.m = torchvision.models.get_model(model, weights=weights)
        else:
            self.m = torchvision.models.__dict__[model](pretrained=bool(weights))
        if unwrap:
            layers = list(self.m.children())
            if isinstance(layers[0], nn.Sequential):  # Second-level for some models like EfficientNet, Swin
                layers = [*list(layers[0].children()), *layers[1:]]
            self.m = nn.Sequential(*(layers[:-truncate] if truncate else layers))
            self.split = split
        else:
            self.split = False
            self.m.head = self.m.heads = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the model.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor | list[torch.Tensor]): Output tensor or list of tensors.
        """
        if self.split:
            y = [x]
            y.extend(m(y[-1]) for m in self.m)
        else:
            y = self.m(x)
        return y


class AAttn(nn.Module):
    """Area-attention module for YOLO models, providing efficient attention mechanisms.

    This module implements an area-based attention mechanism that processes input features in a spatially-aware manner,
    making it particularly effective for object detection tasks.

    Attributes:
        area (int): Number of areas the feature map is divided into.
        num_heads (int): Number of heads into which the attention mechanism is divided.
        head_dim (int): Dimension of each attention head.
        qkv (Conv): Convolution layer for computing query, key and value tensors.
        proj (Conv): Projection convolution layer.
        pe (Conv): Position encoding convolution layer.

    Methods:
        forward: Applies area-attention to input tensor.

    Examples:
        >>> attn = AAttn(dim=256, num_heads=8, area=4)
        >>> x = torch.randn(1, 256, 32, 32)
        >>> output = attn(x)
        >>> print(output.shape)
        torch.Size([1, 256, 32, 32])
    """

    def __init__(self, dim: int, num_heads: int, area: int = 1):
        """Initialize an Area-attention module for YOLO models.

        Args:
            dim (int): Number of hidden channels.
            num_heads (int): Number of heads into which the attention mechanism is divided.
            area (int): Number of areas the feature map is divided into.
        """
        super().__init__()
        self.area = area

        self.num_heads = num_heads
        self.head_dim = head_dim = dim // num_heads
        all_head_dim = head_dim * self.num_heads

        self.qkv = Conv(dim, all_head_dim * 3, 1, act=False)
        self.proj = Conv(all_head_dim, dim, 1, act=False)
        self.pe = Conv(all_head_dim, dim, 7, 1, 3, g=dim, act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Process the input tensor through the area-attention.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after area-attention.
        """
        B, C, H, W = x.shape
        N = H * W

        qkv = self.qkv(x).flatten(2).transpose(1, 2)
        if self.area > 1:
            qkv = qkv.reshape(B * self.area, N // self.area, C * 3)
            B, N, _ = qkv.shape
        q, k, v = (
            qkv.view(B, N, self.num_heads, self.head_dim * 3)
            .permute(0, 2, 3, 1)
            .split([self.head_dim, self.head_dim, self.head_dim], dim=2)
        )
        attn = (q.transpose(-2, -1) @ k) * (self.head_dim**-0.5)
        attn = attn.softmax(dim=-1)
        x = v @ attn.transpose(-2, -1)
        x = x.permute(0, 3, 1, 2)
        v = v.permute(0, 3, 1, 2)

        if self.area > 1:
            x = x.reshape(B // self.area, N * self.area, C)
            v = v.reshape(B // self.area, N * self.area, C)
            B, N, _ = x.shape

        x = x.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()
        v = v.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()

        x = x + self.pe(v)
        return self.proj(x)


class ABlock(nn.Module):
    """Area-attention block module for efficient feature extraction in YOLO models.

    This module implements an area-attention mechanism combined with a feed-forward network for processing feature maps.
    It uses a novel area-based attention approach that is more efficient than traditional self-attention while
    maintaining effectiveness.

    Attributes:
        attn (AAttn): Area-attention module for processing spatial features.
        mlp (nn.Sequential): Multi-layer perceptron for feature transformation.

    Methods:
        _init_weights: Initializes module weights using truncated normal distribution.
        forward: Applies area-attention and feed-forward processing to input tensor.

    Examples:
        >>> block = ABlock(dim=256, num_heads=8, mlp_ratio=1.2, area=1)
        >>> x = torch.randn(1, 256, 32, 32)
        >>> output = block(x)
        >>> print(output.shape)
        torch.Size([1, 256, 32, 32])
    """

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 1.2, area: int = 1):
        """Initialize an Area-attention block module.

        Args:
            dim (int): Number of input channels.
            num_heads (int): Number of heads into which the attention mechanism is divided.
            mlp_ratio (float): Expansion ratio for MLP hidden dimension.
            area (int): Number of areas the feature map is divided into.
        """
        super().__init__()

        self.attn = AAttn(dim, num_heads=num_heads, area=area)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(Conv(dim, mlp_hidden_dim, 1), Conv(mlp_hidden_dim, dim, 1, act=False))

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module):
        """Initialize weights using a truncated normal distribution.

        Args:
            m (nn.Module): Module to initialize.
        """
        if isinstance(m, nn.Conv2d):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through ABlock.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after area-attention and feed-forward processing.
        """
        x = x + self.attn(x)
        return x + self.mlp(x)


class A2C2f(nn.Module):
    """Area-Attention C2f module for enhanced feature extraction with area-based attention mechanisms.

    This module extends the C2f architecture by incorporating area-attention and ABlock layers for improved feature
    processing. It supports both area-attention and standard convolution modes.

    Attributes:
        cv1 (Conv): Initial 1x1 convolution layer that reduces input channels to hidden channels.
        cv2 (Conv): Final 1x1 convolution layer that processes concatenated features.
        gamma (nn.Parameter | None): Learnable parameter for residual scaling when using area attention.
        m (nn.ModuleList): List of either ABlock or C3k modules for feature processing.

    Methods:
        forward: Processes input through area-attention or standard convolution pathway.

    Examples:
        >>> m = A2C2f(512, 512, n=1, a2=True, area=1)
        >>> x = torch.randn(1, 512, 32, 32)
        >>> output = m(x)
        >>> print(output.shape)
        torch.Size([1, 512, 32, 32])
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        a2: bool = True,
        area: int = 1,
        residual: bool = False,
        mlp_ratio: float = 2.0,
        e: float = 0.5,
        g: int = 1,
        shortcut: bool = True,
    ):
        """Initialize Area-Attention C2f module.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output channels.
            n (int): Number of ABlock or C3k modules to stack.
            a2 (bool): Whether to use area attention blocks. If False, uses C3k blocks instead.
            area (int): Number of areas the feature map is divided into.
            residual (bool): Whether to use residual connections with learnable gamma parameter.
            mlp_ratio (float): Expansion ratio for MLP hidden dimension.
            e (float): Channel expansion ratio for hidden channels.
            g (int): Number of groups for grouped convolutions.
            shortcut (bool): Whether to use shortcut connections in C3k blocks.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        assert c_ % 32 == 0, "Dimension of ABlock must be a multiple of 32."

        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv((1 + n) * c_, c2, 1)

        self.gamma = nn.Parameter(0.01 * torch.ones(c2), requires_grad=True) if a2 and residual else None
        self.m = nn.ModuleList(
            nn.Sequential(*(ABlock(c_, c_ // 32, mlp_ratio, area) for _ in range(2)))
            if a2
            else C3k(c_, c_, 2, shortcut, g)
            for _ in range(n)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through A2C2f layer.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after processing.
        """
        y = [self.cv1(x)]
        y.extend(m(y[-1]) for m in self.m)
        y = self.cv2(torch.cat(y, 1))
        if self.gamma is not None:
            return x + self.gamma.view(-1, self.gamma.shape[0], 1, 1) * y
        return y


class SwiGLUFFN(nn.Module):
    """SwiGLU Feed-Forward Network for transformer-based architectures."""

    def __init__(self, gc: int, ec: int, e: int = 4) -> None:
        """Initialize SwiGLU FFN with input dimension, output dimension, and expansion factor.

        Args:
            gc (int): Guide channels.
            ec (int): Embedding channels.
            e (int): Expansion factor.
        """
        super().__init__()
        self.w12 = nn.Linear(gc, e * ec)
        self.w3 = nn.Linear(e * ec // 2, ec)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply SwiGLU transformation to input features."""
        x12 = self.w12(x)
        x1, x2 = x12.chunk(2, dim=-1)
        hidden = F.silu(x1) * x2
        return self.w3(hidden)


class Residual(nn.Module):
    """Residual connection wrapper for neural network modules."""

    def __init__(self, m: nn.Module) -> None:
        """Initialize residual module with the wrapped module.

        Args:
            m (nn.Module): Module to wrap with residual connection.
        """
        super().__init__()
        self.m = m
        nn.init.zeros_(self.m.w3.bias)
        # For models with l scale, please change the initialization to
        # nn.init.constant_(self.m.w3.weight, 1e-6)
        nn.init.zeros_(self.m.w3.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply residual connection to input features."""
        return x + self.m(x)


class SAVPE(nn.Module):
    """Spatial-Aware Visual Prompt Embedding module for feature enhancement."""

    def __init__(self, ch: list[int], c3: int, embed: int):
        """Initialize SAVPE module with channels, intermediate channels, and embedding dimension.

        Args:
            ch (list[int]): List of input channel dimensions.
            c3 (int): Intermediate channels.
            embed (int): Embedding dimension.
        """
        super().__init__()
        self.cv1 = nn.ModuleList(
            nn.Sequential(
                Conv(x, c3, 3), Conv(c3, c3, 3), nn.Upsample(scale_factor=i * 2) if i in {1, 2} else nn.Identity()
            )
            for i, x in enumerate(ch)
        )

        self.cv2 = nn.ModuleList(
            nn.Sequential(Conv(x, c3, 1), nn.Upsample(scale_factor=i * 2) if i in {1, 2} else nn.Identity())
            for i, x in enumerate(ch)
        )

        self.c = 16
        self.cv3 = nn.Conv2d(3 * c3, embed, 1)
        self.cv4 = nn.Conv2d(3 * c3, self.c, 3, padding=1)
        self.cv5 = nn.Conv2d(1, self.c, 3, padding=1)
        self.cv6 = nn.Sequential(Conv(2 * self.c, self.c, 3), nn.Conv2d(self.c, self.c, 3, padding=1))

    def forward(self, x: list[torch.Tensor], vp: torch.Tensor) -> torch.Tensor:
        """Process input features and visual prompts to generate enhanced embeddings."""
        y = [self.cv2[i](xi) for i, xi in enumerate(x)]
        y = self.cv4(torch.cat(y, dim=1))

        x = [self.cv1[i](xi) for i, xi in enumerate(x)]
        x = self.cv3(torch.cat(x, dim=1))

        B, C, H, W = x.shape

        Q = vp.shape[1]

        x = x.view(B, C, -1)

        y = y.reshape(B, 1, self.c, H, W).expand(-1, Q, -1, -1, -1).reshape(B * Q, self.c, H, W)
        vp = vp.reshape(B, Q, 1, H, W).reshape(B * Q, 1, H, W)

        y = self.cv6(torch.cat((y, self.cv5(vp)), dim=1))

        y = y.reshape(B, Q, self.c, -1)
        vp = vp.reshape(B, Q, 1, -1)

        score = y * vp + torch.logical_not(vp) * torch.finfo(y.dtype).min
        score = F.softmax(score, dim=-1).to(y.dtype)
        aggregated = score.transpose(-2, -3) @ x.reshape(B, self.c, C // self.c, -1).transpose(-1, -2)

        return F.normalize(aggregated.transpose(-2, -3).reshape(B, Q, -1), dim=-1, p=2)


class Proto26(Proto):
    """Ultralytics YOLO26 models mask Proto module for segmentation models."""

    def __init__(self, ch: tuple = (), c_: int = 256, c2: int = 32, nc: int = 80):
        """Initialize the Ultralytics YOLO models mask Proto module with specified number of protos and masks.

        Args:
            ch (tuple): Tuple of channel sizes from backbone feature maps.
            c_ (int): Intermediate channels.
            c2 (int): Output channels (number of protos).
            nc (int): Number of classes for semantic segmentation.
        """
        super().__init__(c_, c_, c2)
        self.feat_refine = nn.ModuleList(Conv(x, ch[0], k=1) for x in ch[1:])
        self.feat_fuse = Conv(ch[0], c_, k=3)
        self.semseg = nn.Sequential(Conv(ch[0], c_, k=3), Conv(c_, c_, k=3), nn.Conv2d(c_, nc, 1))

    def forward(self, x: torch.Tensor, return_semseg: bool = True) -> torch.Tensor:
        """Perform a forward pass by fusing multi-scale feature maps and generating proto masks."""
        feat = x[0]
        for i, f in enumerate(self.feat_refine):
            up_feat = f(x[i + 1])
            up_feat = F.interpolate(up_feat, size=feat.shape[2:], mode="nearest")
            feat = feat + up_feat
        p = super().forward(self.feat_fuse(feat))
        if self.training and return_semseg:
            semseg = self.semseg(feat)
            return (p, semseg)
        return p

    def fuse(self):
        """Fuse the model for inference by removing the semantic segmentation head."""
        self.semseg = None


class RealNVP(nn.Module):
    """RealNVP: a flow-based generative model.

    References:
        https://arxiv.org/abs/1605.08803
        https://github.com/open-mmlab/mmpose/blob/main/mmpose/models/utils/realnvp.py
    """

    @staticmethod
    def nets():
        """Get the scale model in a single invertible mapping."""
        return nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2), nn.Tanh())

    @staticmethod
    def nett():
        """Get the translation model in a single invertible mapping."""
        return nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2))

    @property
    def prior(self):
        """The prior distribution."""
        return torch.distributions.MultivariateNormal(self.loc, self.cov)

    def __init__(self):
        super().__init__()

        self.register_buffer("loc", torch.zeros(2))
        self.register_buffer("cov", torch.eye(2))
        self.register_buffer("mask", torch.tensor([[0, 1], [1, 0]] * 3, dtype=torch.float32))

        self.s = torch.nn.ModuleList([self.nets() for _ in range(len(self.mask))])
        self.t = torch.nn.ModuleList([self.nett() for _ in range(len(self.mask))])
        self.init_weights()

    def init_weights(self):
        """Initialize model weights."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.01)

    def backward_p(self, x):
        """Apply mapping from the data space to the latent space and calculate the log determinant of the Jacobian
        matrix.
        """
        log_det_jacob, z = x.new_zeros(x.shape[0]), x
        for i in reversed(range(len(self.t))):
            z_ = self.mask[i] * z
            s = self.s[i](z_) * (1 - self.mask[i])
            t = self.t[i](z_) * (1 - self.mask[i])
            z = (1 - self.mask[i]) * (z - t) * torch.exp(-s) + z_
            log_det_jacob -= s.sum(dim=1)
        return z, log_det_jacob

    def log_prob(self, x):
        """Calculate the log probability of given sample in data space."""
        if x.dtype == torch.float32 and self.s[0][0].weight.dtype != torch.float32:
            self.float()
        z, log_det = self.backward_p(x)
        return self.prior.log_prob(z) + log_det


# --------------------------------------------------------------------------------------
# CSRE-lite: SPD-Conv + energy attention + residual (RFE-YOLO / Sensors 26(9):2903 精简版)
# --------------------------------------------------------------------------------------


class EnergyAttention(nn.Module):
    """SimAM-style parameter-free energy attention (0 parameters).

    Two modes because the source paper's Eq.(3)-(4) is self-contradictory:

    mode="paper"  -- literal transcription of RFE-YOLO Eq.(3)(4):
        e_t   = -d / (4*(var + lamb)) + 0.5
        alpha = sigmoid(1 / e_t)
        Note: this AMPLIFIES neurons close to the spatial mean and SUPPRESSES
        deviating ones -- the opposite of the paper's own prose ("Neurons deviating
        from the spatial mean signify high information content"). It is also
        discontinuous where e_t crosses 0, hence the safe reciprocal below.

    mode="simam"  -- standard SimAM formulation:
        e_t   = d / (4*(var + lamb)) + 0.5
        alpha = sigmoid(e_t)
        Amplifies deviating neurons, matches the paper's prose, numerically safe.

    Args:
        mode (str): "paper" or "simam".
        lamb (float): numerical-stability constant lambda in Eq.(3).
        eps (float): floor for |e_t| before the reciprocal (mode="paper" only).
    """

    def __init__(self, mode: str = "paper", lamb: float = 1e-4, eps: float = 1e-4):
        super().__init__()
        assert mode in ("paper", "simam"), mode
        self.mode = mode
        self.lamb = lamb
        self.eps = eps

    def forward(self, x):
        """Apply parameter-free energy attention.

        Args:
            x (torch.Tensor): [B, C, H, W].

        Returns:
            (torch.Tensor): attention map in (0, 1), same shape as x.
        """
        d = (x - x.mean(dim=(2, 3), keepdim=True)).pow(2)
        var = d.mean(dim=(2, 3), keepdim=True)
        denom = 4.0 * (var + self.lamb)
        if self.mode == "paper":
            e = -d / denom + 0.5
            # 安全倒数：保留符号，限制幅值，避免 e_t 过零时 1/e_t 爆炸
            e_safe = torch.sign(e) * torch.clamp(torch.abs(e), min=self.eps)
            return torch.sigmoid(1.0 / e_safe)
        e = d / denom + 0.5
        return torch.sigmoid(e)

    def extra_repr(self):
        return f"mode={self.mode}, lamb={self.lamb}"


class CSRELite(nn.Module):
    """CSRE skeleton without C3k2-DIMB: SPD-Conv + energy attention + residual.

    Mirrors RFE-YOLO Eq.(5):  Y = (x_feat (x) alpha) (+) f_res(X_spd)
    with x_feat = X_spd because the C3k2-DIMB stage is (deliberately) omitted here.
    f_res is a 1x1 projection (no activation) so the residual is a true projection
    rather than a rescaling of the same tensor.

    Pipeline (c1 -> c2, HxW -> H/2 x W/2):
        S2D   : [B, 4*c1, H/2, W/2]
        DW3x3 : [B, 4*c1, H/2, W/2]   spatial aggregation / anti-aliasing
        PW1x1 : [B, c2,   H/2, W/2]
        energy: parameter-free attention on X_spd
        out   : X_spd * alpha + Conv1x1(X_spd)

    Args:
        c1 (int): input channels.
        c2 (int): output channels.
        mode (str): EnergyAttention mode, "paper" or "simam".
    """

    def __init__(self, c1: int, c2: int, mode: str = "paper"):
        super().__init__()
        self.c2 = c2
        self.spd = SPDDownsampleV2(c1, c2)
        self.energy = EnergyAttention(mode=mode)
        self.res = Conv(c2, c2, k=1, s=1, act=False)

    def forward(self, x):
        """Forward pass."""
        x_spd = self.spd(x)
        return x_spd * self.energy(x_spd) + self.res(x_spd)

    def extra_repr(self):
        return f"c2={self.c2}, mode={self.energy.mode}"


# --------------------------------------------------------------------------------------
# C3k2-DIMB: RFE-YOLO (Sensors 2026, 26, 2903) Figure 3 / Sec. 3.3
# --------------------------------------------------------------------------------------


class DropPath(nn.Module):
    """Stochastic depth (per-sample drop of the whole residual branch)."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        """Apply stochastic depth."""
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep)
        return x * mask / keep

    def extra_repr(self):
        return f"drop_prob={self.drop_prob}"


class LayerScale(nn.Module):
    """Per-channel learnable scale, initialised small (1e-2) for stable residual start."""

    def __init__(self, dim: int, init_value: float = 1e-2):
        super().__init__()
        self.gamma = nn.Parameter(init_value * torch.ones(dim, 1, 1))

    def forward(self, x):
        """Scale channels."""
        return x * self.gamma


class DynamicInceptionDWConv2d(nn.Module):
    """Three heterogeneous depth-wise convolutions fused by GAP-driven dynamic kernel weighting.

    Branches: square k x k, horizontal 1 x k_band, vertical k_band x 1.
    Weights come from a Softmax over three logits produced by a GAP -> 1x1 controller,
    so the three kernels compete for a fixed budget of unit total weight.

    Args:
        c (int): channels.
        kernels (tuple): (square kernel, band kernel), e.g. (3, 11) or (5, 17).
    """

    def __init__(self, c: int, kernels=(3, 11)):
        super().__init__()
        k_sq, k_bd = int(kernels[0]), int(kernels[1])
        self.kernels = (k_sq, k_bd)
        self.dw_square = nn.Conv2d(c, c, k_sq, 1, k_sq // 2, groups=c, bias=False)
        self.dw_hband = nn.Conv2d(c, c, (1, k_bd), 1, (0, k_bd // 2), groups=c, bias=False)
        self.dw_vband = nn.Conv2d(c, c, (k_bd, 1), 1, (k_bd // 2, 0), groups=c, bias=False)
        self.dkw = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, 3, 1, bias=True),
            nn.Softmax(dim=1),
        )
        self.bn = nn.BatchNorm2d(c)
        self.act = nn.SiLU()

    def forward(self, x):
        """Dynamic kernel weighting + depth-wise convs."""
        a = self.dkw(x)  # [B, 3, 1, 1]
        y = (a[:, 0:1] * self.dw_square(x)
             + a[:, 1:2] * self.dw_hband(x)
             + a[:, 2:3] * self.dw_vband(x))
        return self.act(self.bn(y))

    def extra_repr(self):
        return f"kernels={self.kernels}"


class ConvolutionalGLU(nn.Module):
    """Channel-mixing stage: gated linear unit with a depth-wise conv on the value path."""

    def __init__(self, dim: int, hidden: int = None, kernel: int = 3):
        super().__init__()
        hidden = hidden or dim
        self.fc1 = nn.Conv2d(dim, hidden * 2, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden * 2)
        self.dw = nn.Conv2d(hidden, hidden, kernel, 1, kernel // 2, groups=hidden, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden)
        self.act = nn.SiLU()
        self.fc2 = nn.Conv2d(hidden, dim, 1, bias=False)

    def forward(self, x):
        """Gated channel mixing."""
        u, g = self.bn1(self.fc1(x)).chunk(2, dim=1)
        return self.fc2(self.act(self.bn2(self.dw(u))) * g)


class DynamicInceptionMixer(nn.Module):
    """Spatial mixing stage: two DynamicInceptionDWConv2d branches on half channels each."""

    def __init__(self, c: int):
        super().__init__()
        assert c % 2 == 0, f"channels must be even, got {c}"
        ch = c // 2
        self.branch1 = DynamicInceptionDWConv2d(ch, (3, 11))
        self.branch2 = DynamicInceptionDWConv2d(ch, (5, 17))
        self.cv = nn.Conv2d(c, c, 1, bias=False)
        self.bn = nn.BatchNorm2d(c)

    def forward(self, x):
        """Split -> two dynamic branches -> concat -> 1x1."""
        x1, x2 = x.chunk(2, dim=1)
        y = torch.cat((self.branch1(x1), self.branch2(x2)), dim=1)
        return self.bn(self.cv(y))


class DynamicIncMixerBlock(nn.Module):
    """One DynamicIncMixerBlock: spatial mixing + channel mixing, both residual."""

    def __init__(self, c: int, layer_scale: float = 1e-2, drop_path: float = 0.0):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(c)
        self.mixer = DynamicInceptionMixer(c)
        self.drop_path = DropPath(drop_path)
        self.ls1 = LayerScale(c, layer_scale)
        self.bn2 = nn.BatchNorm2d(c)
        self.glu = ConvolutionalGLU(c)
        self.ls2 = LayerScale(c, layer_scale)

    def forward(self, x):
        """Residual spatial then channel mixing."""
        x = x + self.ls1(self.drop_path(self.mixer(self.bn1(x))))
        x = x + self.ls2(self.glu(self.bn2(x)))
        return x


class C3k2DIMB(nn.Module):
    """C3k2-DIMB: CSP-style block whose bottlenecks are DynamicIncMixerBlocks.

    Mirrors ultralytics C2f/C3k2 wiring so it is a drop-in replacement for C3k2:
        cv1 -> split -> [identity | n x DynamicIncMixerBlock] -> cat -> cv2

    Args:
        c1 (int): input channels.
        c2 (int): output channels.
        n (int): number of DynamicIncMixerBlock.
        c3k (bool): accepted for C3k2 signature compatibility (unused).
        e (float): expansion ratio for the hidden width.
    """

    def __init__(self, c1: int, c2: int, n: int = 1, c3k: bool = False, e: float = 0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.m = nn.ModuleList(DynamicIncMixerBlock(self.c) for _ in range(n))
        self.cv2 = Conv((2 + n) * self.c, c2, 1)

    def forward(self, x):
        """Forward pass."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def extra_repr(self):
        return f"c={self.c}, n={len(self.m)}"
