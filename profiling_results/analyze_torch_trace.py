#!/usr/bin/env python3
"""Analyze PyTorch Profiler Chrome/Kineto JSON (.json or .json.gz) traces from vLLM."""
from __future__ import annotations

import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path


def load_trace(path: Path) -> list[dict]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            data = json.load(f)
    else:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    return data.get("traceEvents", data) if isinstance(data, dict) else data


def analyze_trace(path: Path) -> dict:
    events = load_trace(path)
    by_cat: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(lambda: [0, 0.0, 0.0]))  # [count, total_us, max_us]

    kern_intervals: list[tuple[float, float]] = []
    py_intervals: list[tuple[float, float, str]] = []
    ts_min = float("inf")
    ts_max = 0.0

    for ev in events:
        if ev.get("ph") != "X":
            continue
        dur = float(ev.get("dur") or 0.0)
        ts = float(ev.get("ts") or 0.0)
        if dur <= 0:
            continue
        cat = str(ev.get("cat") or "unknown")
        name = str(ev.get("name") or "")
        if ts < ts_min:
            ts_min = ts
        if ts + dur > ts_max:
            ts_max = ts + dur

        rec = by_cat[cat][name]
        rec[0] += 1
        rec[1] += dur
        if dur > rec[2]:
            rec[2] = dur

        if cat == "kernel":
            kern_intervals.append((ts, ts + dur))
        elif cat == "python_function" and dur >= 1000.0:
            py_intervals.append((ts, ts + dur, name))

    # Merge GPU kernel intervals inside this PyTorch Profiler capture
    kern_intervals.sort()
    merged: list[list[float]] = []
    for s, e in kern_intervals:
        if not merged or s > merged[-1][1]:
            merged.append([s, e])
        elif e > merged[-1][1]:
            merged[-1][1] = e

    span_us = (ts_max - ts_min) if ts_max > ts_min else 1.0
    gpu_active_us = sum(e - s for s, e in merged)
    kern_span_us = (merged[-1][1] - merged[0][0]) if merged else 1.0

    def top_n(cat_name: str, n: int = 20) -> list[dict]:
        items = by_cat.get(cat_name, {})
        tot_cat = sum(v[1] for v in items.values()) or 1.0
        out = []
        for name, (cnt, tot, mx) in sorted(items.items(), key=lambda kv: kv[1][1], reverse=True)[:n]:
            out.append({
                "name": name[:130],
                "count": cnt,
                "total_ms": round(tot / 1000.0, 2),
                "pct": round(100.0 * tot / tot_cat, 2),
                "avg_us": round(tot / cnt, 2),
                "max_ms": round(mx / 1000.0, 2),
            })
        return out

    # Highlight key Python hotspot buckets (xgrammar, mm/image, scheduler, sampler, model_runner)
    py_items = by_cat.get("python_function", {})
    py_buckets = defaultdict(float)
    for name, (cnt, tot, mx) in py_items.items():
        low = name.lower()
        if any(k in low for k in ("xgrammar", "grammar", "structured_output", "bitmask", "fsm")):
            py_buckets["xgrammar / structured_output"] += tot
        if any(k in low for k in ("image", "pil", "multimodal", "mm_", "processor", "vision", "resize", "jpeg")):
            py_buckets["multimodal / image preprocessing"] += tot
        if any(k in low for k in ("schedul", "engine_core", "step", "execute_model")):
            py_buckets["vLLM scheduler / engine_core"] += tot
        if any(k in low for k in ("sampl", "logit", "rejection")):
            py_buckets["sampler / logits"] += tot
        if any(k in low for k in ("tokeniz", "detokeniz")):
            py_buckets["tokenizer / detokenizer"] += tot

    return {
        "trace_file": str(path),
        "total_events": len(events),
        "categories_present": {k: sum(v[0] for v in d.values()) for k, d in by_cat.items()},
        "trace_span_s": round(span_us / 1e6, 3),
        "kernel_span_s": round(kern_span_us / 1e6, 3),
        "gpu_active_ms": round(gpu_active_us / 1000.0, 2),
        "gpu_active_pct_of_trace": round(100.0 * gpu_active_us / span_us, 2),
        "gpu_active_pct_of_kern_span": round(100.0 * gpu_active_us / kern_span_us, 2),
        "top_cpu_ops": top_n("cpu_op", 20),
        "top_cuda_kernels": top_n("kernel", 20),
        "top_cuda_runtime": top_n("cuda_runtime", 15),
        "top_user_annotations": top_n("user_annotation", 20),
        "top_python_functions": top_n("python_function", 25),
        "python_hotspot_buckets_cum_ms": {k: round(v / 1000.0, 2) for k, v in sorted(py_buckets.items(), key=lambda kv: kv[1], reverse=True)},
    }


def main():
    files = [Path(p) for p in sys.argv[1:-1]]
    out = Path(sys.argv[-1])
    results = [analyze_trace(f) for f in files]
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    for r in results:
        print(
            f"{Path(r['trace_file']).name}: span={r['trace_span_s']}s, "
            f"GPU active={r['gpu_active_pct_of_kern_span']}% (of kern span), "
            f"events={r['total_events']}"
        )


if __name__ == "__main__":
    main()
