# STC-YOLO11n — 可复现材料

> Shallow-detail reconstruction + cross-scale semantic compensation for small-object detection in UAV aerial imagery.

## 环境

| 项 | 值 |
|---|---|
| 框架 | Ultralytics **8.4.33 定制 fork**（非 PyPI 版） |
| Python / torch / CUDA | 3.10 / 2.2.1 / 11.8 |
| 训练协议 | 300 ep / batch 8 / imgsz 640 / SGD lr0=0.01 lrf=0.01 / momentum 0.937 / wd 5e-4 / warmup 3 / close_mosaic 10 / patience 100 / **from-scratch** / deterministic |
| 数据 | VisDrone2019-DET（自配）；DOTA-v1.0 HBB 1024-patch（自配） |

## 目录

```
configs/   模型配置（见 configs/README.md：A→E 阶梯、C1–C5 析因、S4）
modules/   四个自定义模块源码（见 modules/README.md）
eval/      训练/评估脚本（见 eval/README.md）
weights/   baseline、STC-YOLO11n(C5)、C3 三种子 ckpt（见 weights/SHA256.txt）
LICENSE.md 许可说明（AGPL-3.0 衍生）
```

## 结果速览（VisDrone2019-DET val，mAP50:95，3 seeds）

| 模型 | mean ± sd | params | GFLOPs |
|---|---|---|---|
| YOLO11n | 19.66 ± 0.27 | 2.59 M | 6.32 |
| Stage-4（A3SC） | 23.37 ± 0.19 | 2.89 M | 14.96 |
| **STC-YOLO11n (C5)** | **24.15 ± 0.29** | **2.91 M** | **15.42** |
| C3（无 SemComp，deployable） | 24.35 ± 0.25 | 2.91 M | 15.18 |

DOTA-v1.0（HBB）：C5 @640 = 48.36 / @1024 = 51.37（baseline 46.51 / 49.50）。

## SemComp 重构探索（附录/讨论，非主线）

四种重构均以 C3 为基座、3 seeds、同协议复测；**无可测量增益**：

| 变体 | 方案 | mAP50:95 | vs C3（配对） |
|---|---|---|---|
| V_A | 加性注入（V2，置于 FDTGFuse② 后） | 24.30 ± 0.11 | −0.05 |
| V_B | rank-4 多门 + 加性 | 24.14 ± 0.35 | −0.21（seed42 后期不稳） |
| V_C | 通道门改用 P5 backbone 语义 | 24.38 ± 0.14 | +0.03 |
| V_D | FDTGFuse 内结构分量语义门控 | 24.14 ± 0.09 | −0.21（三种子全负） |

配置见 ，变体实现见 。结论：SemComp 在完整管线中的边际贡献未被证实，deployable 主线建议 C3（24.35 ± 0.25）。

## 权重

`weights/` 共 9 个 best.pt（≈54 MB）：baseline / C5 / C3 各 3 seeds。
校验：`sha256sum -c weights/SHA256.txt`。

## 引用

论文：*STC-YOLO11n: a scale-boundary-aware detector with shallow detail
reconstruction and cross-scale semantic compensation for small object
detection in UAV aerial imagery.*（投稿中）

## 缺失（如实记录）

- DOTA 权重与评估脚本未包含（DOTA 实验的 baseline / Stage-4 / F ckpt 可应要求补充）；
- 分尺度 AP 的生成脚本未找到（仅有结果 `scale_ap_results.jsonl`）；
- 训练日志与 runs/ 目录未打包。

## 许可

AGPL-3.0（见 LICENSE.md）。
