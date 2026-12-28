#!/usr/bin/env python3
"""Controlled A/B benchmark for vLLM MTP (accuracy + throughput + spec-decode metrics)."""
from __future__ import annotations

import argparse
import json
import os
import re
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
        "vllm:spec_decode_",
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
            if "position=" in k:
                m = re.search(r'position="([^"]+)"', k)
                if m:
                    short += f"[pos={m.group(1)}]"
            out[short] = out.get(short, 0.0) + dv
    return out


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
    return resp.json()["task_id"], time.perf_counter() - t0


def run_suite(
    name: str,
    items: list[tuple[str, str]],
    endpoint: str,
    pipeline: str,
    concurrent: bool,
    out_dir: Path,
) -> dict:
    print(f"\n=== Running {name} ({len(items)} PDFs, concurrent={concurrent}) ===", flush=True)
    with httpx.Client() as client:
        before = scrape_vllm_metrics(client)
        t_wall0 = time.perf_counter()

        task_meta: dict[str, dict] = {}
        results_list: list[dict] = []

        def _poll(pending_map: dict[str, dict]) -> list[dict]:
            rem = set(pending_map.keys())
            done: dict[str, dict] = {}
            while rem:
                for tid in list(rem):
                    resp = client.get(
                        f"{API_BASE}/api/jobs/{tid}",
                        headers={"X-API-Key": API_KEY},
                        params={"include_raw_pages": "true"},
                        timeout=30.0,
                    )
                    resp.raise_for_status()
                    job = resp.json()
                    status = job.get("status")
                    if status in {"completed", "error"}:
                        meta = pending_map[tid]
                        elapsed = time.perf_counter() - meta["t_submit"]
                        res = job.get("result") or {}
                        out_name = f"{pipeline}__{meta['template']}__{Path(meta['pdf_path']).name}.json"
                        (out_dir / out_name).write_text(
                            json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
                        )
                        raw_pages = res.get("raw_pages") or []
                        kinds: dict[str, int] = {}
                        for rp in raw_pages:
                            k = rp.get("kind", "unknown")
                            kinds[k] = kinds.get(k, 0) + 1
                        done[tid] = {
                            "task_id": tid,
                            "out_file": out_name,
                            "template": meta["template"],
                            "file": Path(meta["pdf_path"]).name,
                            "pipeline": pipeline,
                            "status": status,
                            "pages": len(raw_pages) or int(job.get("page_count") or 0),
                            "page_kinds": kinds,
                            "invoices_count": len(res.get("invoices") or []),
                            "id_cards_count": len(res.get("id_cards") or []),
                            "errors_count": len(res.get("errors") or []),
                            "elapsed_s": round(elapsed, 3),
                        }
                        rem.remove(tid)
                        print(
                            f"  [DONE] {pipeline:7s} | {meta['template']:8s} | "
                            f"{Path(meta['pdf_path']).name:34s} | {done[tid]['pages']:2d}p | "
                            f"{elapsed:6.2f}s | kinds={kinds} | errs={done[tid]['errors_count']}",
                            flush=True,
                        )
                if rem:
                    time.sleep(0.25)
            return [done[tid] for tid in pending_map]

        if concurrent:
            for template, pdf_path in items:
                t_sub = time.perf_counter()
                tid, _ = submit_pdf(client, endpoint, template, pdf_path)
                task_meta[tid] = {"template": template, "pdf_path": pdf_path, "t_submit": t_sub}
            results_list = _poll(task_meta)
        else:
            for template, pdf_path in items:
                t_sub = time.perf_counter()
                tid, _ = submit_pdf(client, endpoint, template, pdf_path)
                results_list.extend(_poll({tid: {"template": template, "pdf_path": pdf_path, "t_submit": t_sub}}))

        wall_s = time.perf_counter() - t_wall0
        after = scrape_vllm_metrics(client)

    vllm_diff = diff_vllm_metrics(before, after)
    total_pages = sum(j["pages"] for j in results_list)
    prompt_toks = vllm_diff.get("prompt_tokens_total", 0.0)
    gen_toks = vllm_diff.get("generation_tokens_total", 0.0)
    pref_q = vllm_diff.get("prefix_cache_queries_total", 0.0)
    pref_h = vllm_diff.get("prefix_cache_hits_total", 0.0)
    n_reqs = vllm_diff.get("e2e_request_latency_seconds_count", 0.0) or 1.0

    drafts = vllm_diff.get("spec_decode_num_drafts_total", 0.0)
    draft_toks = vllm_diff.get("spec_decode_num_draft_tokens_total", 0.0)
    acc_toks = vllm_diff.get("spec_decode_num_accepted_tokens_total", 0.0)

    summary = {
        "suite": name,
        "pipeline": pipeline,
        "concurrent": concurrent,
        "wall_s": round(wall_s, 3),
        "total_pdfs": len(results_list),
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
        "spec_decode_drafts": int(drafts),
        "spec_decode_draft_tokens": int(draft_toks),
        "spec_decode_accepted_tokens": int(acc_toks),
        "spec_decode_acceptance_rate_pct": round(100.0 * acc_toks / draft_toks, 2) if draft_toks > 0 else None,
        "spec_decode_mean_acceptance_len": round(1.0 + acc_toks / drafts, 3) if drafts > 0 else None,
        "vllm_metrics_diff": vllm_diff,
        "jobs": results_list,
    }
    print(
        f"  => wall={wall_s:.2f}s | {total_pages}p ({summary['pages_per_sec']:.3f} p/s) | "
        f"gen={int(gen_toks)} tok ({summary['gen_tok_per_s']} tok/s) | "
        f"decode={summary['mean_decode_s']}s | ITL={summary['mean_itl_ms']}ms | "
        f"spec_acc={summary['spec_decode_acceptance_rate_pct']}% (len={summary['spec_decode_mean_acceptance_len']})",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--out-root", default="/home/utec/ocr/profiling_results/mtp_benchmark")
    args = parser.parse_args()

    out_dir = Path(args.out_root) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = [
        run_suite("single_scanned", [SCANNED_SUITE[0]], "/process-pdf/", "scanned", False, out_dir),
        run_suite("scanned_batch", SCANNED_SUITE, "/process-pdf/", "scanned", True, out_dir),
        run_suite("epdf_concurrent", EPDF_SUITE, "/api/epdf/process", "epdf", True, out_dir),
    ]
    (out_dir / "metrics.json").write_text(json.dumps(runs, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved all outputs & metrics to {out_dir}")


if __name__ == "__main__":
    main()
