# configs/ — 论文配置索引

## 1. 主线（论文表格用）

| 文件 | 论文位置 | 配置 | params | GFLOPs |
|---|---|---|---|---|
| A_baseline_yolov11n.yaml | Table 1 row A / Table 3 baseline | YOLO11n | 2,591,790 | 6.32 |
| B_C1_A0_yolo11n_p2.yaml | Table 1 row B / 析因 C1 | +P2 检测头 | 2,668,008 | 10.21 |
| C_C2_STC_yolo11n_p2_dimb.yaml | Table 1 row C / 析因 C2 | +C3k2-DIMB（替换式 n=2, e=0.25） | 2,664,980 | 10.18 |
| D_C4_STC_yolo11n_dimb_semcomp_nofdtgfuse.yaml | Table 1 row D / 析因 C4 | C5 去 FDTGFuse（插入式 DIMB + SemComp） | 2,753,750 | 12.13 |
| C3_STC_yolo11n_dimb_fdtgfuse_nosemcomp.yaml | 析因 C3 / **deployable 主线** | C5 去 SemComp | 2,905,672 | 15.18 |
| E_C5_STC_yolo11n_dimb_swap.yaml | Table 1 row E / 主模型 C5 | 完整 STC-YOLO11n | 2,911,946 | 15.42 |
| S4_A3SC_stage4.yaml | Stage-4（历史） | P2+OCOPRM+SemComp+FDTGFuse | 2,892,302 | 14.96 |

**注意**：C（替换式 DIMB）与 D/E（插入式 DIMB）不是嵌套配置——C 用 DIMB 整体替换两个 C3k2 stage，D/E 保留 stage 并后插 DIMB；D−C 的 88,770 参数差主要来自骨干拓扑差异（82,496），SemComp 本身仅 6,274。

## 2. SemComp 重构探索（论文附录/讨论，非主线）

| 文件 | 方案 | params | GFLOPs | 3-seed mAP50:95 |
|---|---|---|---|---|
| V_A_semcomp_add.yaml | 加性注入（`SemanticCompensationV2`，置于 FDTGFuse② 之后） | 2,910,153 | 15.34 | 24.30 ± 0.11 |
| V_B_semcomp_rankk.yaml | rank-4 多门 + 加性 | 2,920,269 | 15.66 | 24.14 ± 0.35（seed42 后期不稳） |
| V_C_semcomp_p5.yaml | 通道门改用 P5 backbone 语义源 | 2,910,346 | 15.30 | 24.38 ± 0.14 |
| V_D_fdtgfuse_sc.yaml | FDTGFuse 内对结构分量 S 做语义门控 | 2,909,193 | 15.32 | 24.14 ± 0.09（三种子全负） |

对照：C3 = 24.35 ± 0.25；C5 = 24.15 ± 0.29。四种重构均未带来可测量增益。

参数/GFLOPs 口径：`DetectionModel(yaml, nc=10)` + `get_flops(copy.deepcopy(m).fuse(), imgsz=640)`。
