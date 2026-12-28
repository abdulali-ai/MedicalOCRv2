#!/usr/bin/env python3
"""Profile CPU preprocessing, PyMuPDF rendering, YOLOv8 (detect + orient), and OpenCV deskew with PyTorch Profiler."""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, "/app")
from app.core.vision.pipeline import VisionModels, crop_box, deskew, read_bgr, top_crop, write_bgr


def main():
    img_dir = Path(sys.argv[1])
    out_json = Path(sys.argv[2])
    trace_path = Path(sys.argv[3])

    images = sorted(list(img_dir.glob("*.png")) + list(img_dir.glob("*.jpg")))
    if not images:
        raise SystemExit(f"No images in {img_dir}")

    t_load0 = time.perf_counter()
    models = VisionModels()
    model_load_s = time.perf_counter() - t_load0

    # Warmup once outside profiler
    warm = read_bgr(images[0])
    models.detect(warm)
    models.upright(warm)

    stage_totals = {
        "read_bgr_ms": 0.0,
        "yolo_detect_ms": 0.0,
        "yolo_orient_ms": 0.0,
        "opencv_deskew_ms": 0.0,
        "write_png_ms": 0.0,
    }
    per_page = []

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        with profile(
            activities=[ProfilerActivity.CPU],
            record_shapes=True,
            profile_memory=True,
            with_stack=False,
        ) as prof:
            t_all0 = time.perf_counter()
            for idx, img_path in enumerate(images, start=1):
                t0 = time.perf_counter()
                img = read_bgr(img_path)
                t1 = time.perf_counter()

                id_boxes, saw_passport = models.detect(img)
                t2 = time.perf_counter()

                orient_ms = 0.0
                deskew_ms = 0.0
                write_ms = 0.0
                route = "classify"
                angle = 0.0

                if id_boxes:
                    route = f"id_card({len(id_boxes)})"
                    for ci, box in enumerate(id_boxes):
                        ta = time.perf_counter()
                        up = models.upright(crop_box(img, box))
                        tb = time.perf_counter()
                        write_bgr(tmp / f"p{idx}_card{ci}.jpg", up)
                        tc = time.perf_counter()
                        orient_ms += (tb - ta) * 1000.0
                        write_ms += (tc - tb) * 1000.0
                elif saw_passport:
                    route = "passport_skip"
                else:
                    ta = time.perf_counter()
                    up = models.upright(img)
                    tb = time.perf_counter()
                    up, angle = deskew(up, min_deg=0.5)
                    tc = time.perf_counter()
                    write_bgr(tmp / f"p{idx}_upright.jpg", up)
                    write_bgr(tmp / f"p{idx}_top.jpg", top_crop(up))
                    td = time.perf_counter()
                    orient_ms = (tb - ta) * 1000.0
                    deskew_ms = (tc - tb) * 1000.0
                    write_ms = (td - tc) * 1000.0

                read_ms = (t1 - t0) * 1000.0
                det_ms = (t2 - t1) * 1000.0
                total_ms = read_ms + det_ms + orient_ms + deskew_ms + write_ms

                stage_totals["read_bgr_ms"] += read_ms
                stage_totals["yolo_detect_ms"] += det_ms
                stage_totals["yolo_orient_ms"] += orient_ms
                stage_totals["opencv_deskew_ms"] += deskew_ms
                stage_totals["write_png_ms"] += write_ms

                per_page.append({
                    "file": img_path.name,
                    "shape": list(img.shape),
                    "route": route,
                    "deskew_angle": round(angle, 2),
                    "read_bgr_ms": round(read_ms, 2),
                    "yolo_detect_ms": round(det_ms, 2),
                    "yolo_orient_ms": round(orient_ms, 2),
                    "opencv_deskew_ms": round(deskew_ms, 2),
                    "write_png_ms": round(write_ms, 2),
                    "total_ms": round(total_ms, 2),
                })
            wall_s = time.perf_counter() - t_all0

        prof.export_chrome_trace(str(trace_path))

        # Extract top CPU ops from PyTorch Profiler
        key_avgs = prof.key_averages()
        top_ops = []
        for evt in sorted(key_avgs, key=lambda e: e.self_cpu_time_total, reverse=True)[:25]:
            top_ops.append({
                "name": evt.key,
                "count": evt.count,
                "self_cpu_ms": round(evt.self_cpu_time_total / 1000.0, 2),
                "cpu_total_ms": round(evt.cpu_time_total / 1000.0, 2),
                "self_cpu_mem_mb": round(evt.self_cpu_memory_usage / (1024 * 1024), 2),
            })

    total_stage_ms = sum(stage_totals.values())
    summary = {
        "n_pages": len(images),
        "model_load_s": round(model_load_s, 3),
        "wall_s": round(wall_s, 3),
        "pages_per_sec": round(len(images) / wall_s, 3),
        "mean_ms_per_page": round(wall_s * 1000.0 / len(images), 2),
        "stage_totals_ms": {k: round(v, 2) for k, v in stage_totals.items()},
        "stage_pct": {k: round(100.0 * v / total_stage_ms, 2) for k, v in stage_totals.items()},
        "torch_profiler_top_cpu_ops": top_ops,
        "per_page": per_page,
    }
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_page"}, indent=2))


if __name__ == "__main__":
    main()
