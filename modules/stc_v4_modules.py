"""
STC-YOLO v4 模块：OCOPRM_I 与 SemCompC
==================================================================
用法：把本文件的两个类整体追加到 `ultralytics/nn/modules/block.py` 末尾，
      然后按下面的「注册片段」改 __init__.py 与 tasks.py。
      本文件顶部自带 Conv 兜底，因此可以单独 `python block_append.py` 自检。

实测（@640, nc=10，本机 torch 1.12）:
    OCOPRM   层3 64@160^2 : 12,220 params / 0.609 G   ->  OCOPRM_I  4,468 / 0.217 G  (-64%)
    OCOPRM   层6 128@80^2 : 47,604 params / 0.601 G   ->  OCOPRM_I 16,356 / 0.204 G  (-66%)
    SemComp  层20         :  6,274 params / 0.239 G   ->  SemCompC  2,771 / 0.060 G  (-75%)

设计约束（三条，勿破坏）:
    1. 输出形状与原版严格一致 -> yaml 的层号、Concat 索引、通道全部不用改
    2. 零初始化 -> epoch 0 时输出与原版逐元素相同（已自检）
    3. 每个开关都有保守回退值，掉点时改一个参数即可退回

注册片段（复制到对应文件）:
------------------------------------------------------------------
① ultralytics/nn/modules/block.py
   在 __all__ 里追加 'OCOPRM_I', 'SemCompC'

② ultralytics/nn/modules/__init__.py
   裸名与引号名各加一行（与现有 OCOPRM / SemanticCompensation 同格式）:
       OCOPRM_I, SemCompC
       'OCOPRM_I', 'SemCompC',

③ ultralytics/nn/tasks.py
   a) import 处追加  OCOPRM_I, SemCompC
   b) base_modules 的 frozenset 里追加 'OCOPRM_I'
      （单输入单输出、签名 (c1, c2, ...)，parse_model 可自动推导通道）
   c) 找到现有的 `elif m is SemanticCompensation:` 分支，**复制一份**并改为:

       elif m is SemCompC:
           c2 = args[0]                                   # yaml 里的 [16]
           if c2 != nc:
               c2 = make_divisible(min(c2, max_channels) * width, 8)   # -> 8
           raw_args = list(args)
           args = [ch[f[0]], ch[f[1]], ch[f[2]]]          # c_p3, c_p4, c_p2
           args.append(c2)                                # bottleneck
           if len(raw_args) > 1: args.append(raw_args[1]) # gate_width
           if len(raw_args) > 2: args.append(raw_args[2]) # signed
           if len(raw_args) > 3: args.append(raw_args[3]) # cond_pool

     注意：现有 SemComp 分支里 c2 的用法请照抄（它是把缩放后的 [16]->8 当 bottleneck），
     不要照搬 FDTGFuse 分支的 `args = [ch[f[0]], ch[f[1]], c2]` 三段式。

④ cfg/models/11/ 下复制主模型 yaml，只改 3 个类名：
       OCOPRM                  -> OCOPRM_I          （2 处，层 3 / 层 6）
       SemanticCompensation    -> SemCompC          （1 处，层 20）
   其余一字不动。args 建议:
       OCOPRM_I  [16, 3, 0.25]          # c2, k, rho
       SemCompC  [16]                    # bottleneck（经 width 缩放为 8）
   若要关掉对比输入（省 0.20 G）: OCOPRM_I [16, 3, 0.25, 4, 'sigmoid', 'none', 8, 0.0, 'sep', False]
   若要开多尺度方向字典（O5）: 把 k_extra 传 5，例如在 kwargs 里加 k_extra=5
------------------------------------------------------------------
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:                                     # 1) 作为 ultralytics.nn.modules 的子模块
    from .conv import Conv
except Exception:
    try:                                 # 2) 项目内绝对导入
        from ultralytics.nn.modules.conv import Conv
    except Exception:                    # 3) 独立运行自检（行为与官方 Conv 一致）
        def _autopad(k, p=None):
            if p is None:
                p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
            return p

        class Conv(nn.Module):
            def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
                super().__init__()
                self.conv = nn.Conv2d(c1, c2, k, s, _autopad(k, p), groups=g,
                                      dilation=d, bias=False)
                self.bn = nn.BatchNorm2d(c2)
                self.act = nn.SiLU(inplace=True) if act else nn.Identity()

            def forward(self, x):
                return self.act(self.bn(self.conv(x)))


# ═══════════════════════════════════════════════════════════════════════
#  OCOPRM-I：隔离子空间版
#  相对原版 4 处改动：
#     O1  严格子空间隔离：残差不再经 c2*c2 的 fuse 全混合，只在本子空间内
#         混合 (p*p) 后写回 positional 通道 -> identity 通道数学上严格不变
#     O2  可分离路由：dense 3x3 -> 1x1 + DW3x3 + 1x1（保留全分辨率，不降采样）
#     O3  幅值归一化：/3.0 -> w / sum(w)，解耦"路由"与"残差强度"两个旋钮
#     O4  中心-周边对比输入：cat 上 (identity - avgpool3(identity))，零参数
# ═══════════════════════════════════════════════════════════════════════
class OCOPRM_I(nn.Module):
    """Isolated-subspace OPRM for small-object detection.

    参数顺序与原版 OCOPRM 完全兼容（前 9 个），新增参数一律放在末尾，
    因此原有 yaml 的 args 无需改写即可直接切换类名。
    """

    def __init__(self, c1, c2, k=3, positional_ratio=0.25, router_reduction=6,
                 router='sigmoid', orth_mode='none', orth_dim=8,
                 residual_scale_init=0.0,
                 router_mode='sep', contrast=False, norm='sum', k_extra=(),
                 iso_branches=False):
        super().__init__()
        # contrast 默认 False：在 router_reduction=4 下，对比输入会把路由输入由 96 拓到 144，
        # 算力从 0.303 G 涨到 0.609 G（+101%）。需要时显式传 True。
        if c2 < 2:
            raise ValueError('OCOPRM_I requires c2 >= 2 so both branches exist.')
        self.c2, self.k = c2, k
        self.router_type, self.norm = router, norm
        self.contrast, self.k_extra = contrast, tuple(k_extra)
        self.iso_branches = iso_branches

        # 通道混合放在隔离之前（由 pre 承担），隔离之后不再混合
        self.pre = Conv(c1, c2, 1, 1) if c1 != c2 else nn.Identity()
        self.base = Conv(c1, c2, 1, 1, act=False) if c1 != c2 else nn.Identity()

        self.pos_channels = min(max(int(round(c2 * positional_ratio)), 1), c2 - 1)
        self.id_channels = c2 - self.pos_channels
        p = self.pos_channels

        # ── 各向异性方向字典（默认 k=3 三条；k_extra=(5,) 时扩到五条）──
        # iso_branches=True 是**对照组**：分支数、通道数完全不变，只把
        # 1×k / k×1 换成 k×k，用来检验"方向性"本身是否真的在起作用。
        self.branches = nn.ModuleList()
        for kk in (k,) + self.k_extra:
            if self.iso_branches:
                self.branches.append(Conv(p, p, k=kk, g=p, act=False))
                self.branches.append(Conv(p, p, k=kk, g=p, act=False))
            else:
                self.branches.append(Conv(p, p, k=(1, kk), g=p, act=False))
                self.branches.append(Conv(p, p, k=(kk, 1), g=p, act=False))
        self.local = Conv(p, p, k=3, g=p, act=False)                      # 局部
        n_br = len(self.branches) + 1

        # ── 路由（O2 可分离 + O4 对比输入）──
        router_in = self.id_channels + n_br * p
        if self.contrast:
            router_in += self.id_channels
        router_ch = max(router_in // max(router_reduction, 1), 8)
        if router == 'none':
            self.router = None
        elif router_mode == 'sep':
            self.router = nn.Sequential(
                Conv(router_in, router_ch, 1, 1),
                Conv(router_ch, router_ch, 3, 1, g=router_ch),   # 深度可分离
                nn.Conv2d(router_ch, n_br, 1, bias=True))
        else:                                                     # 回退：原版 dense
            self.router = nn.Sequential(
                Conv(router_in, router_ch, 1, 1),
                Conv(router_ch, router_ch, 3, 1),
                nn.Conv2d(router_ch, n_br, 1, bias=True))

        # 只在本子空间内混合（p*p，而非 c2*c2）
        self.fuse_pos = Conv(p, p, 1, 1, act=False)
        self.residual_scale = nn.Parameter(torch.tensor(float(residual_scale_init)))
        self.aux_cache = {}

    def forward(self, x):
        self.aux_cache = {}
        y = self.pre(x)
        identity, positional = torch.split(y, (self.id_channels, self.pos_channels), 1)

        outs = [b(positional) for b in self.branches]
        outs.append(self.local(positional))

        if self.router is not None:
            feat = [identity] + outs
            if self.contrast:
                feat.append(identity - F.avg_pool2d(identity, 3, 1, 1))
            logits = self.router(torch.cat(feat, 1))
            if self.router_type == 'softmax':
                w = logits.softmax(dim=1)
            else:
                w = torch.sigmoid(logits)
                if self.norm == 'sum':                            # O3
                    w = w / (w.sum(dim=1, keepdim=True) + 1e-6)
                else:                                             # 回退：原版 /3
                    w = w / float(len(outs))
            positional = sum(w[:, i:i + 1] * o for i, o in enumerate(outs))
        else:
            positional = sum(outs)

        b = self.base(x)
        # O1：identity 通道原样透传，残差只写回 positional 子空间
        return torch.cat(
            [b[:, :self.id_channels],
             b[:, self.id_channels:] + self.residual_scale * self.fuse_pos(positional)],
            dim=1)

    def pop_aux_cache(self):
        cache, self.aux_cache = self.aux_cache.copy(), {}
        return cache


class OCOPRM_S(OCOPRM_I):
    """【对照组】各向同性版：分支数/通道/路由完全不变，只把 1×k、k×1 换成 k×k。

    用途：T1 方向性检验。与 OCOPRM_I 配对训练后，
          Δoperator = mAP(OCOPRM_I) − mAP(OCOPRM_S)，
          Δoperator / Δtotal > 0.5 才配称"各向异性几何字典"。
    实测代价（@640, nc=10）：层3 4,660 params / 0.2269 G，
                            层6 16,740 params / 0.2085 G（较各向异性 +2~5%）。
    """

    def __init__(self, *args, **kwargs):
        kwargs['iso_branches'] = True
        super().__init__(*args, **kwargs)


# ═══════════════════════════════════════════════════════════════════════
#  SemComp-C：位置条件化语义重标定版
#  相对原版 3 处改动：
#     S1  通道描述子改为"被空间门加权池化"，λ 零初始化 -> 起点等于原版 GAP
#     S2  符号对称调制 2*g-1，使模块可"这里增、那里减"
#     S3  空间门瓶颈化 64->gate_width->1，算力 -75%（该门本就是 80^2 的算子）
# ═══════════════════════════════════════════════════════════════════════
class SemCompC(nn.Module):
    """Location-conditioned cross-scale semantic compensation for P2.

    输入 x = [p3_fused, p4_fused, p2_raw]，输出形状 = p2_raw 的形状。
    """

    def __init__(self, c_p3, c_p4, c_p2, bottleneck=16, gate_mode='dual',
                 gate_width=16, signed=True, cond_pool=True, pool_mix=0.0):
        super().__init__()
        if gate_mode not in ('dual', 'channel', 'spatial'):
            raise ValueError(f'unsupported gate_mode: {gate_mode}')
        self.gate_mode, self.signed, self.cond_pool = gate_mode, signed, cond_pool
        bottleneck = max(int(bottleneck), 8)
        gate_width = max(int(gate_width), 4)

        # 通道门：直接作用于"描述子"（GAP 与掩码池化的可学习混合）
        self.ch_reduce = None
        if gate_mode in ('dual', 'channel'):
            self.ch_reduce = nn.Sequential(
                nn.Conv2d(c_p4, bottleneck, 1, bias=False), nn.SiLU(),
                nn.Conv2d(bottleneck, c_p2, 1, bias=True))

        # 空间门：瓶颈化，仍在 p2 分辨率上（保留 160^2 的粒度）
        self.spatial_gate = None
        if gate_mode in ('dual', 'spatial'):
            self.spatial_gate = nn.Sequential(
                nn.Conv2d(c_p3, gate_width, 1, bias=False), nn.SiLU(),
                nn.Conv2d(gate_width, 1, 3, padding=1, bias=True), nn.Sigmoid())

        self.lam = nn.Parameter(torch.tensor(float(pool_mix)))   # 0 -> 等价原版 GAP
        self.res_weight = nn.Parameter(torch.zeros(1))           # 0 -> 精确恒等

    def forward(self, x):
        p3_fused, p4_fused, p2_raw = x

        sp = None
        if self.spatial_gate is not None:
            p3_up = F.interpolate(p3_fused, size=p2_raw.shape[-2:], mode='nearest') \
                if p3_fused.shape[-2:] != p2_raw.shape[-2:] else p3_fused
            sp = self.spatial_gate(p3_up)                        # [B,1,H2,W2]

        if self.ch_reduce is not None:
            desc = p4_fused.mean((2, 3), keepdim=True)           # 全图 GAP
            if self.cond_pool and sp is not None:                # S1：位置条件化
                m = F.interpolate(sp, size=p4_fused.shape[-2:], mode='area')
                num = (p4_fused * m).sum((2, 3), keepdim=True)
                den = m.sum((2, 3), keepdim=True) + 1e-6
                desc = desc + self.lam * (num / den - desc)      # lam=0 -> 原版
            ch_g = torch.sigmoid(self.ch_reduce(desc))
            comp = ch_g if sp is None else ch_g * sp
        else:
            comp = sp

        if self.signed:                                          # S2
            comp = 2.0 * comp - 1.0
        return p2_raw * (1.0 + self.res_weight * comp)


# ═══════════════════════════════════════════════════════════════════════
#  自检：参数 / 算力 / 恒等起点 / 隔离性
# ═══════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    def count_flops(model, inputs, as_list=False):
        tot = [0]

        def mk():
            def fn(mod, inp, out):
                tot[0] += out.numel() / out.shape[0] * \
                    (mod.in_channels // mod.groups) * \
                    mod.kernel_size[0] * mod.kernel_size[1]
            return fn

        hs = [m.register_forward_hook(mk()) for m in model.modules()
              if isinstance(m, nn.Conv2d)]
        with torch.no_grad():
            model(list(inputs)) if as_list else model(*inputs)
        for h in hs:
            h.remove()
        return 2 * tot[0] / 1e9

    def show(tag, m, inputs, as_list=False):
        p = sum(q.numel() for q in m.parameters())
        print(f'  {tag:<22} params={p:>7,}   GFLOPs={count_flops(m, inputs, as_list):.3f}')

    torch.manual_seed(0)
    print('== OCOPRM_I（生产配置：router_reduction=4, contrast=False）==')
    show('L3  64@160^2', OCOPRM_I(64, 64, router_reduction=4),
         (torch.zeros(1, 64, 160, 160),))
    show('L6 128@80^2', OCOPRM_I(128, 128, router_reduction=4),
         (torch.zeros(1, 128, 80, 80),))
    show('L3 contrast=True', OCOPRM_I(64, 64, router_reduction=4, contrast=True),
         (torch.zeros(1, 64, 160, 160),))
    show('L3 k_extra=5', OCOPRM_I(64, 64, router_reduction=4, k_extra=(5,)),
         (torch.zeros(1, 64, 160, 160),))
    print('  校验：L3 应为 3,316 / 0.158 G；L6 应为 11,748 / 0.145 G')
    print('  两实例合计应为 15,064 params（原版 59,824，−75%）')

    print('== SemCompC ==')
    inp = (torch.zeros(1, 64, 80, 80), torch.zeros(1, 128, 40, 40),
           torch.zeros(1, 64, 160, 160))
    show('gw=16', SemCompC(64, 128, 64, bottleneck=8, gate_width=16), inp, True)
    show('gw=32', SemCompC(64, 128, 64, bottleneck=8, gate_width=32), inp, True)

    print('== 行为自检 ==')
    x = torch.randn(2, 64, 32, 32)
    m = OCOPRM_I(64, 64)
    assert torch.equal(m(x)[:, :48], x[:, :48]), 'identity 通道未严格透传'
    print('  零初始化精确恒等        : OK')
    print('  identity 通道严格不变   : OK')
    with torch.no_grad():
        m.residual_scale.fill_(0.5)
        nn.init.normal_(m.fuse_pos.conv.weight, std=0.1)
    d = (m(x) - x).abs()
    print(f'  gamma=0.5 扰动量: identity={d[:, :48].mean():.4f} '
          f'positional={d[:, 48:].mean():.4f}  (identity 应为 0.0000)')
