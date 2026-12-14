#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Task 3: per-class AP on VisDrone val for baseline / F / C3, 3 seeds each."""
import os, sys, json
BASE = "${STC_ROOT}"
os.chdir(BASE); sys.path.insert(0, BASE)
import ultralytics
assert BASE in ultralytics.__file__, ultralytics.__file__
from ultralytics import YOLO

DATA = "${STC_DATA}/VisDrone/visdrone.yaml"
CASES = [
    ("baseline_s0", "runs/detect/runs/ablation_960_b8/baseline_scratch_640_b8_s0/weights/best.pt"),
    ("baseline_s1", "runs/detect/runs/ablation_960_b8/baseline_scratch_640_b8_s1/weights/best.pt"),
    ("baseline_s42", "runs/detect/runs/ablation_960_b8/baseline_scratch_640_b8/weights/best.pt"),
    ("F_s0", "runs/dimb_main/F_dimb_seed0/weights/best.pt"),
    ("F_s1", "runs/dimb_main/F_dimb_seed1/weights/best.pt"),
    ("F_s42", "runs/spd/F_dimb_swap/weights/best.pt"),
    ("C3_s0", "runs/paper_v2/vs_nosemcomp_s0/weights/best.pt"),
    ("C3_s1", "runs/paper_v2/vs_nosemcomp_s1/weights/best.pt"),
    ("C3_s42", "runs/paper_v2/vs_nosemcomp_s42/weights/best.pt"),
]
out = {}
for tag, ckpt in CASES:
    if not os.path.exists(ckpt):
        out[tag] = {"error": "missing ckpt"}
        continue
    r = YOLO(ckpt).val(data=DATA, imgsz=640, batch=8, workers=2, device=0,
                       split="val", plots=False, verbose=False)
    names = r.names
    idx = r.box.ap_class_index.tolist()
    ap50 = [round(float(x), 5) for x in r.box.ap50]
    ap95 = [round(float(x), 5) for x in r.box.maps]
    out[tag] = dict(
        all_map50=round(float(r.box.map50), 5),
        all_map5095=round(float(r.box.map), 5),
        classes=[dict(name=names[i], ap50=ap50[j], ap95=ap95[j]) for j, i in enumerate(idx)],
    )
    print(tag, "map50=%.4f map5095=%.4f" % (out[tag]["all_map50"], out[tag]["all_map5095"]), flush=True)
json.dump(out, open("/tmp/perclass_ap.json", "w"), indent=1)
print("saved /tmp/perclass_ap.json")
