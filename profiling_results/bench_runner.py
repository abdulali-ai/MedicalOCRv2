#!/usr/bin/env python3
"""End-to-end OCR & e-PDF benchmark driver with vLLM Prometheus metrics & GPU telemetry."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

import httpx

API_BASE = os.environ.get("OCR_API_URL", "http://127.0.0.1:5000")
VLLM_BASE = os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000")
API_KEY = os.environ.get("OCR_API_KEY", "ocr-dev-api-key-change-in-production")

EPDF_SUITE = [
    ("janzour", "/home/utec/ocr/tests/epdfs/janzour/document - 2026-10-28T121905.859.pdf"),
    ("janzour", "/home/utec/ocr/tests/epdfs/janzour/document - 2026-10-28T121733.990.pdf"),
]

SCANNED_SUITE = [
    ("janzour", "/home/utec/ocr/results/2026-11-15/janzour/Claim 2.pdf"),
    ("janzour", "/home/utec/ocr/results/2026-11-15/janzour/Claim 1.pdf"),
    ("janzour", "/home/utec/ocr/results/2026-11-15/janzour/Claim 3.pdf"),
    ("safwa", "/home/utec/ocr/results/2026-11-15/safwa/3.pdf"),
    ("safwa", "/home/utec/ocr/results/2026-11-15/safwa/4.pdf"),
    ("musafat", "/home/utec/ocr/results/2026-11-15/musafat/6.pdf"),
    ("massara", "/home/utec/ocr/results/2026-11-15/massara/img11242025_0015.pdf"),
]

SCANNED_COMPACT = [
    ("janzour", "/home/utec/ocr/results/2026-11-15/janzour/Claim 1.pdf"),
    ("safwa", "/home/utec/ocr/results/2026-11-15/safwa/3.pdf"),
    ("musafat", "/home/utec/ocr/results/2026-11-15/musafat/6.pdf"),
    ("massara", "/home/utec/ocr/results/2026-11-15/massara/img11242025_0015.pdf"),
]


class GpuMonitor:
    """Sample nvidia-smi utilization, memory, power, and clocks at 100ms."""

    def __init__(self, interval_s: float = 0.1):
        self.interval_s = interval_s
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self) -> list[dict]:
        self._stop.set()
        self._thread.join(timeout=2.0)
        return self.samples

    def _run(self):
        cmd = [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm,temperature.gpu",
            "--format=csv,noheader,nounits",
        ]
        t0 = time.perf_counter()
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(cmd, text=True, timeout=1.5).strip()
                parts = [p.strip() for p in out.split(",")]
                if len(parts) >= 6:
                    self.samples.append({
                        "t": round(time.perf_counter() - t0, 3),
                        "gpu_util": float(parts[0]),
                        "mem_util": float(parts[1]),
                        "mem_used_mib": float(parts[2]),
                        "power_w": float(parts[3]),
                        "sm_clock_mhz": float(parts[4]),
                        "temp_c": float(parts[5]),
                    })
            except Exception:
                pass
            self._stop.wait(self.interval_s)


def scrape_vllm_metrics(client: httpx.Client) -> dict[str, float]:
    resp = client.get(f"{VLLM_BASE}/metrics", timeout=10.0)
    resp.raise_for_status()
    metrics: dict[str, float] = {}
    for line in resp.text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        m = re.match(r"^([a-zA-Z0-9_:]+)(?:\{([^}]*)\})?\s+([0-9eE.+\-]+)$", line)
        if not m:
            continue
        name, labels, val = m.group(1), m.group(2) or "", float(m.group(3))
        key = f"{name}{{{labels}}}" if labels else name
        metrics[key] = val
    return metrics


def diff_vllm_metrics(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    wanted_prefixes = (
        "vllm:prompt_tokens_total",
        "vllm:generation_tokens_total",
        "vllm:prefix_cache_queries_total",
        "vllm:prefix_cache_hits_total",
        "vllm:mm_cache_queries_total",
        "vllm:mm_cache_hits_total",
        "vllm:request_success_total",
        "vllm:e2e_request_latency_seconds_sum",
        "vllm:e2e_request_latency_seconds_count",
        "vllm:time_to_first_token_seconds_sum",
        "vllm:time_to_first_token_seconds_count",
        "vllm:request_prefill_time_seconds_sum",
        "vllm:request_prefill_time_seconds_count",
        "vllm:request_decode_time_seconds_sum",
        "vllm:request_decode_time_seconds_count",
        "vllm:request_queue_time_seconds_sum",
        "vllm:request_queue_time_seconds_count",
        "vllm:request_inference_time_seconds_sum",
        "vllm:request_inference_time_seconds_count",
        "vllm:inter_token_latency_seconds_sum",
        "vllm:inter_token_latency_seconds_count",
    )
    out: dict[str, float] = {}
    for k, v_after in after.items():
        if any(k.startswith(p) for p in wanted_prefixes):
            dv = v_after - before.get(k, 0.0)
            short = k.split("{")[0].replace("vllm:", "")
            if "finished_reason=" in k:
                m = re.search(r'finished_reason="([^"]+)"', k)
                if m:
                    short += f"[{m.group(1)}]"
            out[short] = out.get(short, 0.0) + dv
    return out


def summarize_gpu(samples: list[dict]) -> dict:
    if not samples:
        return {}
    utils = [s["gpu_util"] for s in samples]
    powers = [s["power_w"] for s in samples]
    clocks = [s["sm_clock_mhz"] for s in samples]
    mems = [s["mem_used_mib"] for s in samples]
    idle_pct = 100.0 * sum(1 for u in utils if u <= 5.0) / len(utils)
    low_pct = 100.0 * sum(1 for u in utils if u < 30.0) / len(utils)
    high_pct = 100.0 * sum(1 for u in utils if u >= 80.0) / len(utils)
    return {
        "n_samples": len(samples),
        "gpu_util_mean_pct": round(sum(utils) / len(utils), 2),
        "gpu_util_max_pct": round(max(utils), 2),
        "gpu_util_p50_pct": round(sorted(utils)[len(utils) // 2], 2),
        "gpu_idle_le5_pct": round(idle_pct, 2),
        "gpu_low_lt30_pct": round(low_pct, 2),
        "gpu_high_ge80_pct": round(high_pct, 2),
        "power_mean_w": round(sum(powers) / len(powers), 1),
        "power_max_w": round(max(powers), 1),
        "sm_clock_mean_mhz": round(sum(clocks) / len(clocks), 0),
        "mem_used_max_mib": round(max(mems), 0),
    }


def submit_pdf(client: httpx.Client, endpoint: str, template: str, pdf_path: str) -> tuple[str, float]:
    t0 = time.perf_counter()
    p = Path(pdf_path)
    with p.open("rb") as f:
        resp = client.post(
            f"{API_BASE}{endpoint}",
            headers={"X-API-Key": API_KEY},
            data={"template": template},
            files={"file": (p.name, f, "application/pdf")},
            timeout=60.0,
        )
    resp.raise_for_status()
    data = resp.json()
    return data["task_id"], time.perf_counter() - t0


def poll_jobs(client: httpx.Client, task_meta: dict[str, dict]) -> list[dict]:
    remaining = set(task_meta.keys())
    results: dict[str, dict] = {}
    while remaining:
        for tid in list(remaining):
            resp = client.get(
                f"{API_BASE}/api/jobs/{tid}",
                headers={"X-API-Key": API_KEY},
                params={"include_raw_pages": "true"},
                timeout=30.0,
            )
            resp.raise_for_status()
            job = resp.json()
            status = job.get("status")
            meta = task_meta[tid]
            now = time.perf_counter()
            if status == "processing" and meta.get("t_processing") is None:
                meta["t_processing"] = now
            if status in {"completed", "error"}:
                elapsed = now - meta["t_submit"]
                result = job.get("result") or {}
                raw_pages = result.get("raw_pages") or []
                kinds: dict[str, int] = {}
                for rp in raw_pages:
                    k = rp.get("kind", "unknown")
                    kinds[k] = kinds.get(k, 0) + 1
                results[tid] = {
                    "task_id": tid,
                    "template": meta["template"],
                    "file": Path(meta["pdf_path"]).name,
                    "pipeline": meta["pipeline"],
                    "status": status,
                    "pages": len(raw_pages) or int(job.get("total_pages") or 0),
                    "page_kinds": kinds,
                    "invoices_count": len(result.get("invoices") or []),
                    "id_cards_count": len(result.get("id_cards") or []),
                    "errors_count": len(result.get("errors") or []),
                    "elapsed_s": round(elapsed, 3),
                    "upload_s": round(meta["upload_s"], 3),
                }
                remaining.remove(tid)
                print(
                    f"  [DONE] {meta['pipeline']:7s} | {meta['template']:8s} | "
                    f"{Path(meta['pdf_path']).name:34s} | {results[tid]['pages']:2d}p | "
                    f"{elapsed:6.2f}s | kinds={kinds}",
                    flush=True,
                )
        if remaining:
            time.sleep(0.25)
    return [results[tid] for tid in task_meta]


def run_suite(
    name: str,
    items: list[tuple[str, str]],
    endpoint: str,
    pipeline: str,
    concurrent: bool,
    trigger_profile: bool,
    profile_prefix: str | None,
) -> dict:
    print(f"\n=== Running suite: {name} ({len(items)} PDFs, concurrent={concurrent}) ===", flush=True)
    with httpx.Client() as client:
        before = scrape_vllm_metrics(client)
        monitor = GpuMonitor(interval_s=0.1)
        monitor.start()

        if trigger_profile:
            body = {"profile_prefix": profile_prefix} if profile_prefix else None
            r = client.post(f"{VLLM_BASE}/start_profile", json=body, timeout=30.0)
            print(f"  [vLLM /start_profile] status={r.status_code}", flush=True)

        t_wall0 = time.perf_counter()
        job_results: list[dict] = []
        if concurrent:
            task_meta = {}
            for template, pdf_path in items:
                t_sub = time.perf_counter()
                tid, up_s = submit_pdf(client, endpoint, template, pdf_path)
                task_meta[tid] = {
                    "template": template,
                    "pdf_path": pdf_path,
                    "pipeline": pipeline,
                    "t_submit": t_sub,
                    "upload_s": up_s,
                }
            job_results = poll_jobs(client, task_meta)
        else:
            for template, pdf_path in items:
                t_sub = time.perf_counter()
                tid, up_s = submit_pdf(client, endpoint, template, pdf_path)
                task_meta = {
                    tid: {
                        "template": template,
                        "pdf_path": pdf_path,
                        "pipeline": pipeline,
                        "t_submit": t_sub,
                        "upload_s": up_s,
                    }
                }
                job_results.extend(poll_jobs(client, task_meta))

        wall_s = time.perf_counter() - t_wall0

        if trigger_profile:
            r = client.post(f"{VLLM_BASE}/stop_profile", timeout=60.0)
            print(f"  [vLLM /stop_profile] status={r.status_code}", flush=True)

        gpu_samples = monitor.stop()
        after = scrape_vllm_metrics(client)

    vllm_diff = diff_vllm_metrics(before, after)
    total_pages = sum(j["pages"] for j in job_results)
    prompt_toks = vllm_diff.get("prompt_tokens_total", 0.0)
    gen_toks = vllm_diff.get("generation_tokens_total", 0.0)
    pref_q = vllm_diff.get("prefix_cache_queries_total", 0.0)
    pref_h = vllm_diff.get("prefix_cache_hits_total", 0.0)
    n_reqs = vllm_diff.get("e2e_request_latency_seconds_count", 0.0) or 1.0

    summary = {
        "suite": name,
        "pipeline": pipeline,
        "concurrent": concurrent,
        "wall_s": round(wall_s, 3),
        "total_pdfs": len(job_results),
        "total_pages": total_pages,
        "pages_per_sec": round(total_pages / wall_s, 3) if wall_s > 0 else 0.0,
        "sec_per_page": round(wall_s / total_pages, 3) if total_pages > 0 else 0.0,
        "vllm_requests": int(vllm_diff.get("e2e_request_latency_seconds_count", 0.0)),
        "prompt_tokens": int(prompt_toks),
        "generation_tokens": int(gen_toks),
        "prompt_tok_per_s": round(prompt_toks / wall_s, 1) if wall_s > 0 else 0.0,
        "gen_tok_per_s": round(gen_toks / wall_s, 1) if wall_s > 0 else 0.0,
        "prefix_cache_hit_pct": round(100.0 * pref_h / pref_q, 2) if pref_q > 0 else 0.0,
        "mean_e2e_req_s": round(vllm_diff.get("e2e_request_latency_seconds_sum", 0.0) / n_reqs, 3),
        "mean_ttft_s": round(vllm_diff.get("time_to_first_token_seconds_sum", 0.0) / max(1.0, vllm_diff.get("time_to_first_token_seconds_count", 0.0)), 3),
        "mean_prefill_s": round(vllm_diff.get("request_prefill_time_seconds_sum", 0.0) / max(1.0, vllm_diff.get("request_prefill_time_seconds_count", 0.0)), 3),
        "mean_decode_s": round(vllm_diff.get("request_decode_time_seconds_sum", 0.0) / max(1.0, vllm_diff.get("request_decode_time_seconds_count", 0.0)), 3),
        "mean_queue_s": round(vllm_diff.get("request_queue_time_seconds_sum", 0.0) / max(1.0, vllm_diff.get("request_queue_time_seconds_count", 0.0)), 3),
        "mean_itl_ms": round(1000.0 * vllm_diff.get("inter_token_latency_seconds_sum", 0.0) / max(1.0, vllm_diff.get("inter_token_latency_seconds_count", 0.0)), 2),
        "vllm_metrics_diff": vllm_diff,
        "gpu_telemetry": summarize_gpu(gpu_samples),
        "jobs": job_results,
    }
    print(
        f"  => wall={wall_s:.2f}s | {total_pages}p ({summary['pages_per_sec']:.2f} p/s) | "
        f"vLLM reqs={summary['vllm_requests']} | prompt={int(prompt_toks)} tok | gen={int(gen_toks)} tok ({summary['gen_tok_per_s']} tok/s) | "
        f"TTFT={summary['mean_ttft_s']}s | ITL={summary['mean_itl_ms']}ms | "
        f"GPU util mean={summary['gpu_telemetry'].get('gpu_util_mean_pct')}% (idle<=5%: {summary['gpu_telemetry'].get('gpu_idle_le5_pct')}%)",
        flush=True,
    )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["baseline", "epdf_only", "scanned_compact", "scanned_seq", "scanned_batch", "single_scanned", "single_epdf"], required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--trigger-profile", action="store_true")
    parser.add_argument("--profile-prefix", default=None)
    args = parser.parse_args()

    runs = []
    if args.mode == "baseline":
        runs.append(run_suite("epdf_concurrent", EPDF_SUITE, "/api/epdf/process", "epdf", True, False, None))
        runs.append(run_suite("scanned_sequential_2pdfs", SCANNED_SUITE[:2], "/process-pdf/", "scanned", False, False, None))
        runs.append(run_suite("scanned_concurrent_batch", SCANNED_SUITE, "/process-pdf/", "scanned", True, False, None))
    elif args.mode == "epdf_only":
        runs.append(run_suite("epdf_concurrent", EPDF_SUITE, "/api/epdf/process", "epdf", True, args.trigger_profile, args.profile_prefix))
    elif args.mode == "scanned_compact":
        runs.append(run_suite("scanned_compact_4providers", SCANNED_COMPACT, "/process-pdf/", "scanned", True, args.trigger_profile, args.profile_prefix))
    elif args.mode == "scanned_seq":
        runs.append(run_suite("scanned_seq_claim1", [SCANNED_SUITE[1]], "/process-pdf/", "scanned", False, args.trigger_profile, args.profile_prefix))
    elif args.mode == "scanned_batch":
        runs.append(run_suite("scanned_batch", SCANNED_SUITE, "/process-pdf/", "scanned", True, args.trigger_profile, args.profile_prefix))
    elif args.mode == "single_scanned":
        runs.append(run_suite("single_scanned_claim2", [SCANNED_SUITE[0]], "/process-pdf/", "scanned", False, args.trigger_profile, args.profile_prefix))
    elif args.mode == "single_epdf":
        runs.append(run_suite("single_epdf_8p", [EPDF_SUITE[0]], "/api/epdf/process", "epdf", False, args.trigger_profile, args.profile_prefix))

    Path(args.out).write_text(json.dumps(runs, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark results to {args.out}")


if __name__ == "__main__":
    main()
