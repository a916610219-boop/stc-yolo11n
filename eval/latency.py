#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Task 2: end-to-end (with NMS) + pure-forward latency for 4 models."""
import os, sys, time, copy
import numpy as np
import torch
BASE = "${STC_ROOT}"
os.chdir(BASE); sys.path.insert(0, BASE)
import ultralytics
assert BASE in ultralytics.__file__, ultralytics.__file__
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops

DEV = 0
IMG = "${STC_DATA}/VisDrone/images/val/0000295_00600_d_0000024.jpg"
CASES = [
    ("baseline", "runs/detect/runs/ablation_960_b8/baseline_scratch_640_b8/weights/best.pt"),
    ("STC-YOLO11n (C5)", "runs/spd/F_dimb_swap/weights/best.pt"),
    ("C3 (no SemComp)", "runs/paper_v2/vs_nosemcomp_s42/weights/best.pt"),
    ("Stage-4", "runs/spd/A_stc_yolo_baseline/weights/best.pt"),
]
WARMUP, N = 50, 200


def measure(model, m, x):
    # end-to-end predict (with NMS), fp16
    for _ in range(WARMUP):
        model.predict(IMG, imgsz=640, device=DEV, half=True, verbose=False)
    torch.cuda.synchronize()
    ts = []
    for _ in range(N):
        t0 = time.perf_counter()
        model.predict(IMG, imgsz=640, device=DEV, half=True, verbose=False)
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    e2e = (float(np.mean(ts)), float(np.std(ts)))
    # pure forward, fp16
    with torch.no_grad():
        for _ in range(20):
            m(x)
        torch.cuda.synchronize()
        ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
        ts = []
        for _ in range(N):
            ev0.record()
            m(x)
            ev1.record()
            torch.cuda.synchronize()
            ts.append(ev0.elapsed_time(ev1))
    fwd = (float(np.mean(ts)), float(np.std(ts)))
    return e2e, fwd


print("torch", torch.__version__, "| cuda", torch.version.cuda,
      "| gpu", torch.cuda.get_device_name(0))
import platform
print("cpu:", platform.processor() or "n/a")

rows = []
for name, ckpt in CASES:
    model = YOLO(ckpt)
    model.fuse()
    m = model.model.half().cuda().eval()
    x = torch.randn(1, 3, 640, 640, device="cuda").half()
    p = sum(q.numel() for q in model.model.parameters()) / 1e6
    gf = float(get_flops(copy.deepcopy(model.model).fuse(), imgsz=640))
    e2e, fwd = measure(model, m, x)
    rows.append((name, p, gf, e2e, fwd))
    print("%-18s params=%.3fM gf=%.2f e2e=%.2f±%.2fms (%.1f FPS) fwd=%.2f±%.2fms (%.1f FPS)" % (
        name, p, gf, e2e[0], e2e[1], 1000 / e2e[0], fwd[0], fwd[1], 1000 / fwd[0]), flush=True)
import json
json.dump([dict(model=n, params_M=round(p, 3), gflops=gf,
                e2e_ms=[round(v, 3) for v in e], fwd_ms=[round(v, 3) for v in f])
           for n, p, gf, e, f in rows], open("/tmp/latency.json", "w"), indent=1)
print("saved /tmp/latency.json")
