# eval/ — 评估与训练脚本

> 脚本中的路径已替换为环境变量 `STC_ROOT`（仓库根）与 `STC_DATA`（数据根），不再含个人绝对路径。未做可运行性验证。

| 脚本 | 用途 |
|---|---|
| `train_paper_v2.py` | 单 run 训练启动器（yaml/seed/device/data/imgsz 参数化，300 ep 协议） |
| `val_ckpt.py` | 用 best.pt 在 VisDrone val 复评 mAP50 / mAP50:95 |
| `perclass_ap.py` | VisDrone val 逐类 AP50 / AP50:95（baseline / C5 / C3 三种子） |
| `latency.py` | 延迟测量（端到端含 NMS + 纯前向，fp16，warmup 50 + 200 次） |

## 三种子训练命令模板

```bash
export STC_ROOT=<repo_root>
export STC_DATA=<datasets_root>
for s in 0 1 42; do
  python eval/train_paper_v2.py --yaml configs/E_C5_STC_yolo11n_dimb_swap.yaml \
    --name stc_s$s --seed $s --device 0 \
    --data $STC_DATA/VisDrone/visdrone.yaml --imgsz 640 --workers 2
done
```

## 缺失（如实记录）

- **分尺度 AP（scale-bin）生成脚本未找到**：服务器只有 `runs/scale_ap/scale_ap_results.jsonl`（pycocotools 结果），未见其生成脚本。
- DOTA 评估脚本与权重未包含（见主 README 的缺失清单）。
