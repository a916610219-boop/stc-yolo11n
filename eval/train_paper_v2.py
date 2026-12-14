#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One-run launcher for the paper-v2 supplementary experiments.
Usage: python run_paper_v2.py --yaml <cfg> --name <run> --seed <int> --device <int>
                              --data <yaml> --imgsz <int> --workers <int>"""
import os, sys, argparse

BASE = "${STC_ROOT}"
os.chdir(BASE); sys.path.insert(0, BASE)
from ultralytics import YOLO
import ultralytics
assert BASE in ultralytics.__file__, ultralytics.__file__

ap = argparse.ArgumentParser()
ap.add_argument("--yaml", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--device", type=int, required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--workers", type=int, default=2)
ap.add_argument("--project", default=BASE + "/runs/paper_v2")
a = ap.parse_args()

model = YOLO(a.yaml)
model.train(
    data=a.data, epochs=300, batch=8, imgsz=a.imgsz, device=a.device,
    workers=a.workers, seed=a.seed, deterministic=True, pretrained=False,
    optimizer="SGD", lr0=0.01, lrf=0.01, momentum=0.937, weight_decay=0.0005,
    warmup_epochs=3.0, warmup_momentum=0.8, warmup_bias_lr=0.1,
    close_mosaic=10, patience=100, amp=True, cache=False,
    project=a.project, name=a.name, exist_ok=False, plots=False, verbose=True,
)
