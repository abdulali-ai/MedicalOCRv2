#!/usr/bin/env python3
"""Deep microsecond-level analysis of NVIDIA Nsight Systems (.sqlite) GPU/CPU traces."""
from __future__ import annotations

import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path


def classify_kernel(name: str) -> str:
    n = name.lower()
    if any(k in n for k in ("cutlass", "cublas", "gemm", "gemv", "marlin", "fp8", "nvjet", "sm120_xmma", "wgmma", "splitk", "scaled_mm")):
        return "GEMM / Linear (FP8/BF16)"
    if any(k in n for k in ("flash", "fmha", "paged_attention", "attention", "sdpa", "reshape_and_cache")):
        return "Attention & KV Cache"
    if any(k in n for k in ("conv", "cudnn", "winograd", "im2col", "patch", "vision")):
        return "Vision / Conv"
    if any(k in n for k in ("rms_norm", "layernorm", "layer_norm", "rotary", "rope", "silu", "gelu", "act_and_mul", "softmax")):
        return "Norm / RoPE / Activation"
    if any(k in n for k in ("topk", "sample", "argmax", "sort", "radix", "bitmask", "logit", "multinomial")):
        return "Sampling / Grammar Masking"
    if any(k in n for k in ("reduce", "sum", "mean", "scatter", "gather", "index", "cat", "concat", "copy", "elementwise", "vectorized", "unrolled", "fill", "memcpy", "memset")):
        return "Elementwise / Indexing / Copy"
    return "Other CUDA Kernels"


def analyze_sqlite(db_path: Path) -> dict:
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()

    tables = {row[0] for row in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")}

    # String lookup
    strings = dict(cur.execute("SELECT id, value FROM StringIds"))

    # 1. All CUDA kernels ordered by start time
    kernels = cur.execute(
        "SELECT start, end, shortName, demangledName, streamId, gridX*gridY*gridZ, blockX*blockY*blockZ "
        "FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start ASC"
    ).fetchall()

    if not kernels:
        return {"error": "No CUDA kernels found in trace", "tables": sorted(tables)}

    t_first = kernels[0][0]
    t_last = max(k[1] for k in kernels)
    span_ns = t_last - t_first

    # Merge overlapping kernel intervals for true GPU active time vs true GPU idle gaps
    merged: list[list[int]] = []
    for s, e, *_ in kernels:
        if not merged or s > merged[-1][1]:
            merged.append([s, e])
        elif e > merged[-1][1]:
            merged[-1][1] = e

    gpu_active_ns = sum(e - s for s, e in merged)
    gpu_idle_ns = span_ns - gpu_active_ns

    # Gap analysis between merged active intervals
    gaps_ns: list[tuple[int, int, int]] = []  # (gap_ns, gap_start_rel_ms, gap_end_rel_ms)
    for i in range(1, len(merged)):
        g_start = merged[i - 1][1]
        g_end = merged[i][0]
        g = g_end - g_start
        if g > 0:
            gaps_ns.append((g, g_start - t_first, g_end - t_first))

    buckets = [
        ("<50us", 0, 50_000),
        ("50us-250us", 50_000, 250_000),
        ("250us-1ms", 250_000, 1_000_000),
        ("1ms-10ms", 1_000_000, 10_000_000),
        ("10ms-100ms", 10_000_000, 100_000_000),
        ("100ms-1s", 100_000_000, 1_000_000_000),
        (">=1s", 1_000_000_000, 10**18),
    ]
    gap_hist = []
    for label, lo, hi in buckets:
        matching = [g[0] for g in gaps_ns if lo <= g[0] < hi]
        tot_ms = sum(matching) / 1e6
        gap_hist.append({
            "bucket": label,
            "count": len(matching),
            "total_ms": round(tot_ms, 2),
            "pct_of_idle": round(100.0 * sum(matching) / max(1, gpu_idle_ns), 2),
            "pct_of_wall": round(100.0 * sum(matching) / max(1, span_ns), 2),
        })

    top_gaps = sorted(gaps_ns, key=lambda x: x[0], reverse=True)[:15]
    top_gaps_fmt = [
        {
            "duration_ms": round(g / 1e6, 2),
            "start_s": round(s / 1e9, 3),
            "end_s": round(e / 1e9, 3),
        }
        for g, s, e in top_gaps
    ]

    # Time-bucketed GPU occupancy timeline (1-second bins)
    bin_ns = 1_000_000_000
    n_bins = max(1, int((span_ns + bin_ns - 1) // bin_ns))
    bin_active = [0] * n_bins
    for s, e in merged:
        rs, re = s - t_first, e - t_first
        b0 = max(0, rs // bin_ns)
        b1 = min(n_bins - 1, re // bin_ns)
        for b in range(b0, b1 + 1):
            ov_s = max(rs, b * bin_ns)
            ov_e = min(re, (b + 1) * bin_ns)
            if ov_e > ov_s:
                bin_active[b] += ov_e - ov_s
    timeline_1s = [round(100.0 * x / bin_ns, 1) for x in bin_active]

    # Kernel breakdown by name & category
    by_name: dict[str, list] = defaultdict(lambda: [0, 0, 10**18, 0])  # [count, total_ns, min_ns, max_ns]
    by_cat: dict[str, list] = defaultdict(lambda: [0, 0])  # [count, total_ns]
    total_kern_exec_ns = 0
    for s, e, short_id, demang_id, *_ in kernels:
        dur = e - s
        total_kern_exec_ns += dur
        name = strings.get(short_id) or strings.get(demang_id) or str(short_id)
        demang = strings.get(demang_id) or name
        rec = by_name[name]
        rec[0] += 1
        rec[1] += dur
        if dur < rec[2]:
            rec[2] = dur
        if dur > rec[3]:
            rec[3] = dur
        cat = classify_kernel(demang)
        by_cat[cat][0] += 1
        by_cat[cat][1] += dur

    top_kernels = []
    for name, (cnt, tot, mn, mx) in sorted(by_name.items(), key=lambda kv: kv[1][1], reverse=True)[:20]:
        top_kernels.append({
            "name": name[:120],
            "count": cnt,
            "total_ms": round(tot / 1e6, 2),
            "pct_gpu_time": round(100.0 * tot / max(1, total_kern_exec_ns), 2),
            "avg_us": round(tot / cnt / 1e3, 2),
            "min_us": round(mn / 1e3, 2),
            "max_us": round(mx / 1e3, 2),
        })

    categories = []
    for cat, (cnt, tot) in sorted(by_cat.items(), key=lambda kv: kv[1][1], reverse=True):
        categories.append({
            "category": cat,
            "count": cnt,
            "total_ms": round(tot / 1e6, 2),
            "pct_gpu_time": round(100.0 * tot / max(1, total_kern_exec_ns), 2),
        })

    # CUDA Runtime API summary
    cuda_api = []
    if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables:
        rows = cur.execute(
            "SELECT nameId, COUNT(*), SUM(end - start), AVG(end - start), MAX(end - start) "
            "FROM CUPTI_ACTIVITY_KIND_RUNTIME GROUP BY nameId ORDER BY SUM(end - start) DESC LIMIT 15"
        ).fetchall()
        tot_api_ns = sum(r[2] for r in rows) or 1
        for nid, cnt, tot, avg, mx in rows:
            cuda_api.append({
                "api": strings.get(nid, str(nid)),
                "count": cnt,
                "total_ms": round(tot / 1e6, 2),
                "avg_us": round(avg / 1e3, 2),
                "max_ms": round(mx / 1e6, 2),
            })

    # Memcpy summary
    memcpy_summary = []
    if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
        copy_kind_map = {1: "HtoD", 2: "DtoH", 3: "HtoA", 4: "AtoH", 5: "AtoA", 6: "AtoD", 7: "DtoA", 8: "DtoD", 9: "HtoH", 10: "PtoP"}
        rows = cur.execute(
            "SELECT copyKind, COUNT(*), SUM(end - start), SUM(bytes) "
            "FROM CUPTI_ACTIVITY_KIND_MEMCPY GROUP BY copyKind ORDER BY SUM(end - start) DESC"
        ).fetchall()
        for ck, cnt, tot, b in rows:
            memcpy_summary.append({
                "kind": copy_kind_map.get(ck, str(ck)),
                "count": cnt,
                "total_ms": round(tot / 1e6, 2),
                "total_mb": round((b or 0) / (1024 * 1024), 2),
            })

    # NVTX summary
    nvtx_summary = []
    if "NVTX_EVENTS" in tables:
        rows = cur.execute(
            "SELECT COALESCE(text, (SELECT value FROM StringIds WHERE id = textId)), COUNT(*), "
            "SUM(end - start), AVG(end - start), MAX(end - start) "
            "FROM NVTX_EVENTS WHERE end IS NOT NULL AND end > start "
            "GROUP BY 1 ORDER BY SUM(end - start) DESC LIMIT 20"
        ).fetchall()
        for txt, cnt, tot, avg, mx in rows:
            if txt:
                nvtx_summary.append({
                    "range": txt[:100],
                    "count": cnt,
                    "total_ms": round(tot / 1e6, 2),
                    "avg_ms": round(avg / 1e6, 2),
                    "max_ms": round(mx / 1e6, 2),
                })

    # OS Runtime top blocking calls (e.g., epoll_wait, poll, futex, read)
    osrt_summary = []
    if "OSRT_API" in tables:
        rows = cur.execute(
            "SELECT nameId, COUNT(*), SUM(end - start), MAX(end - start) "
            "FROM OSRT_API GROUP BY nameId ORDER BY SUM(end - start) DESC LIMIT 12"
        ).fetchall()
        for nid, cnt, tot, mx in rows:
            osrt_summary.append({
                "syscall": strings.get(nid, str(nid)),
                "count": cnt,
                "total_ms": round(tot / 1e6, 2),
                "max_ms": round(mx / 1e6, 2),
            })

    conn.close()
    return {
        "sqlite_path": str(db_path),
        "kernel_count": len(kernels),
        "merged_active_bursts": len(merged),
        "trace_span_s": round(span_ns / 1e9, 3),
        "gpu_active_s": round(gpu_active_ns / 1e9, 3),
        "gpu_idle_s": round(gpu_idle_ns / 1e9, 3),
        "gpu_active_pct": round(100.0 * gpu_active_ns / max(1, span_ns), 2),
        "gpu_idle_pct": round(100.0 * gpu_idle_ns / max(1, span_ns), 2),
        "total_kernel_exec_s": round(total_kern_exec_ns / 1e9, 3),
        "mean_kernel_us": round(total_kern_exec_ns / len(kernels) / 1e3, 2),
        "gap_histogram": gap_hist,
        "top_15_idle_gaps": top_gaps_fmt,
        "gpu_active_1s_timeline_pct": timeline_1s,
        "kernel_categories": categories,
        "top_20_kernels": top_kernels,
        "cuda_api_top15": cuda_api,
        "memcpy_summary": memcpy_summary,
        "nvtx_top20": nvtx_summary,
        "osrt_top12": osrt_summary,
    }


def main():
    db = Path(sys.argv[1])
    out = Path(sys.argv[2])
    res = analyze_sqlite(db)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Analyzed {db}: span={res.get('trace_span_s')}s, GPU active={res.get('gpu_active_pct')}%, idle={res.get('gpu_idle_pct')}%, kernels={res.get('kernel_count')}")


if __name__ == "__main__":
    main()
