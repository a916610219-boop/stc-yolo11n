#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only val re-evaluation of the two Stage-4 seed-42 checkpoints.
Writes only to /tmp/audit_val, never into the repo."""
import os, sys, json
BASE = "${STC_ROOT}"
os.chdir(BASE); sys.path.insert(0, BASE)
from ultralytics import YOLO
import ultralytics
assert BASE in ultralytics.__file__, ultralytics.__file__

DATA = "${STC_DATA}/VisDrone/visdrone.yaml"
CASES = [
    ("spd_A_stc_yolo_baseline", "runs/spd/A_stc_yolo_baseline/weights/best.pt"),
    ("fair_v2_pretrained", "runs/detect/runs/ablation_960_b8/A3SC_ocoprm_semcomp_fdtgfuse_fair_640_b8_v2/weights/best.pt"),
    ("semv3_B_semcomp_v1", "runs/semv3/B_stc_yolo_semcomp_v1/weights/best.pt"),
]
out = {}
for name, ckpt in CASES:
    if not os.path.exists(ckpt):
        out[name] = {"error": "missing"}
        continue
    m = YOLO(ckpt)
    r = m.val(data=DATA, imgsz=640, batch=8, workers=2, device=0,
              project="/tmp/audit_val", name=name, exist_ok=True,
              plots=False, save_json=False, verbose=False)
    out[name] = {"mAP50": round(float(r.box.map50), 5),
                 "mAP50-95": round(float(r.box.map), 5),
                 "precision": round(float(r.box.mp), 5),
                 "recall": round(float(r.box.mr), 5)}
    print(name, out[name], flush=True)
print(json.dumps(out, indent=1))
