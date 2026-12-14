# modules/ — 四个自定义模块源码

均位于 `block.py`（fork 整文件快照，Ultralytics 8.4.33）：

| 模块 | 类名 | 行号 | 说明 |
|---|---|---|---|
| C3k2-DIMB | `C3k2DIMB` / `DynamicIncMixerBlock` / `DynamicInceptionMixer` / `DynamicInceptionDWConv2d` / `ConvolutionalGLU` | 3550–3675 | 三异构深度核 + GAP-Softmax 动态加权 + CGLU 残差 |
| SemComp | `SemanticCompensation`（V1，乘法门控） | 1175–1269 | 通道门 × 空间门 rank-1，λ 零初始化 |
| FDTGFuse | `FDTGFuse` | 789–1059 | 频率解耦（S=AvgPool, T=low−S）+ 语义门控残差注入 |
| OCOPRM | `OCOPRM` | 353– | Stage-4 历史模块（本配置 `orth_mode='none'`） |

## 补充：SemComp 重构探索（论文附录/讨论，非主线）

`semcomp_variants.py` 提供三个探索性变体：

| 类 | 方案 |
|---|---|
| `SemanticCompensationRankK` | k 组独立双门 + 加性补偿（V_B） |
| `SemanticCompensationP5` | 通道门改用 P5 backbone 语义（V_C） |
| `FDTGFuseSC` | 在 FDTGFuse 内对结构分量 S 做语义门控（V_D） |

V_A 直接复用 `block.py` 中已有的 `SemanticCompensationV2`（加性注入 + 双向 tanh 门）。

**两个 DIMB "变体"是 yaml 级配置差异，不是代码差异**：

- 替换式（`configs/C`）：`[-1, 2, C3k2DIMB, [256, False, 0.25]]`（n=2, e=0.25，替换整个 C3k2 stage，29,692 params）
- 插入式（`configs/D/E`）：`[-1, 1, C3k2DIMB, [256, False, 0.5]]`（n=1, e=0.5，C3k2 保留、后插，79,468 params）

接入 Ultralytics 8.4.33：

1. 把 `block.py`、`conv.py`、`stc_v4_modules.py`、`semcomp_variants.py` 放入 `ultralytics/nn/modules/`，`tasks.py` 放入 `ultralytics/nn/`；
2. `modules/__init__.py` 的 import + `__all__` 注册新模块（已包含 V_B/V_C/V_D）；
3. `tasks.py` 的 `base_modules`（`C3k2DIMB` 另需 `repeat_modules`）与 `FDTGFuse` / `SemanticCompensation` / 三个变体的专属 `elif` 分支必须同步；
4. **禁止 `pip install -U ultralytics`**（会覆盖 fork）。
