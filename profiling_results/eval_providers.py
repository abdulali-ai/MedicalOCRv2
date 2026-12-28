#!/usr/bin/env python3
"""Evaluate Massara (18 PDFs), Musafat (5 PDFs), and Safwa (5 PDFs) on live MTP=2 OCR API."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import httpx
import pymupdf

API_BASE = "http://127.0.0.1:5000"
VLLM_BASE = "http://127.0.0.1:8000"
API_KEY = "ocr-dev-api-key-change-in-production"
OUT_ROOT = Path("/home/utec/ocr/profiling_results/mtp_benchmark/providers_mtp2")

PROVIDERS = [
    (
        "massara",
        Path("/home/utec/ocr/results/2026-11-15/massara"),
        [Path("/home/utec/ocr/results/2026-11-27/massara"), Path("/home/utec/ocr/results/2026-11-15/massara")],
    ),
    (
        "musafat",
        Path("/home/utec/ocr/results/2026-11-15/musafat"),
        [Path("/home/utec/ocr/results/2026-11-27/musafat"), Path("/home/utec/ocr/results/2026-11-15/musafat")],
    ),
    (
        "safwa",
        Path("/home/utec/ocr/results/2026-11-15/safwa"),
        [Path("/home/utec/ocr/results/2026-11-17/safwa"), Path("/home/utec/ocr/results/2026-11-15/safwa")],
    ),
]


def flatten(obj, prefix=""):
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}.{k}" if prefix else k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(flatten(v, f"{prefix}[{i}]"))
    else:
        out[prefix] = obj
    return out


def count_items(res: dict) -> int:
    return sum(
        len(s.get("items") or [])
        for inv in (res.get("invoices") or [])
        for s in (inv.get("sections") or [])
    )


def extract_totals(res: dict) -> list:
    totals = []
    for inv in res.get("invoices") or []:
        summ = inv.get("summary")
        if isinstance(summ, dict):
            if "net" in summ:
                net = summ.get("net")
                totals.append(net.get("value") if isinstance(net, dict) else net)
            else:
                tot = summ.get("total")
                totals.append(tot.get("value") if isinstance(tot, dict) else tot)
        else:
            # Outpatient bills without summary block: sum item net_prices
            s = sum(
                float(it.get("net_price") or 0)
                for sec in (inv.get("sections") or [])
                for it in (sec.get("items") or [])
                if isinstance(it, dict) and isinstance(it.get("net_price"), (int, float))
            )
            totals.append(round(s, 2))
    return totals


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


def diff_spec_metrics(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    wanted = (
        "vllm:prompt_tokens_total",
        "vllm:generation_tokens_total",
        "vllm:e2e_request_latency_seconds_count",
        "vllm:request_decode_time_seconds_sum",
        "vllm:request_decode_time_seconds_count",
        "vllm:spec_decode_num_drafts_total",
        "vllm:spec_decode_num_draft_tokens_total",
        "vllm:spec_decode_num_accepted_tokens_total",
    )
    out: dict[str, float] = {}
    for k, va in after.items():
        if any(k.startswith(p) for p in wanted):
            short = k.split("{")[0].replace("vllm:", "")
            out[short] = out.get(short, 0.0) + (va - before.get(k, 0.0))
    return out


def eval_provider(provider: str, pdf_dir: Path, ref_dirs: list[Path]) -> dict:
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    out_dir = OUT_ROOT / provider
    out_dir.mkdir(parents=True, exist_ok=True)
    headers = {"X-API-Key": API_KEY}

    print(f"\n================ {provider.upper()} ({len(pdfs)} PDFs) ================", flush=True)
    results_by_stem: dict[str, dict] = {}
    t0 = time.perf_counter()

    with httpx.Client(timeout=60.0) as client:
        m_before = scrape_vllm_metrics(client)
        for wave_idx in range(0, len(pdfs), 6):
            wave = pdfs[wave_idx : wave_idx + 6]
            pending: dict[str, tuple[Path, float]] = {}
            for p in wave:
                ts = time.perf_counter()
                with p.open("rb") as f:
                    r = client.post(
                        f"{API_BASE}/process-pdf/",
                        headers=headers,
                        data={"template": provider},
                        files={"file": (p.name, f, "application/pdf")},
                    )
                r.raise_for_status()
                pending[r.json()["task_id"]] = (p, ts)

            while pending:
                for tid in list(pending):
                    r = client.get(
                        f"{API_BASE}/api/jobs/{tid}",
                        headers=headers,
                        params={"include_raw_pages": "false"},
                    )
                    r.raise_for_status()
                    job = r.json()
                    if job.get("status") in {"completed", "error"}:
                        p, ts = pending.pop(tid)
                        dt = time.perf_counter() - ts
                        res = job.get("result") or {}
                        (out_dir / f"{p.stem}.json").write_text(
                            json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
                        )
                        with pymupdf.open(p) as doc:
                            n_pages = doc.page_count
                        results_by_stem[p.stem] = {
                            "elapsed_s": round(dt, 2),
                            "status": job.get("status"),
                            "pages": n_pages,
                            "result": res,
                        }
                        print(
                            f"  [DONE] {p.name:28s} | {n_pages:2d}p | {dt:5.1f}s | "
                            f"invs={len(res.get('invoices') or [])} | items={count_items(res):3d} | "
                            f"cards={len(res.get('id_cards') or [])} | errs={len(res.get('errors') or [])}",
                            flush=True,
                        )
                if pending:
                    time.sleep(0.35)
        m_after = scrape_vllm_metrics(client)

    wall_s = time.perf_counter() - t0
    total_pages = sum(v["pages"] for v in results_by_stem.values())
    md = diff_spec_metrics(m_before, m_after)
    drafts = md.get("spec_decode_num_drafts_total", 0.0)
    draft_toks = md.get("spec_decode_num_draft_tokens_total", 0.0)
    acc_toks = md.get("spec_decode_num_accepted_tokens_total", 0.0)
    gen_toks = md.get("generation_tokens_total", 0.0)

    tot_fields = tot_exact = tot_num = tot_num_exact = tot_id = tot_id_exact = 0
    tot_ref_items = tot_got_items = tot_ok_pdfs = 0
    tot_errs = 0
    rows = []

    print(f"\n--- {provider.upper()} ACCURACY vs LATEST REFERENCE ---")
    for p in pdfs:
        ref_path = next((d / f"{p.stem}.json" for d in ref_dirs if (d / f"{p.stem}.json").is_file()), None)
        ref = json.loads(ref_path.read_text(encoding="utf-8"))
        got = results_by_stem[p.stem]["result"]

        keys_to_cmp = ("invoices", "id_cards", "other_pages", "errors")
        fb = flatten({k: ref.get(k) for k in keys_to_cmp})
        fa = flatten({k: got.get(k) for k in keys_to_cmp})
        all_k = sorted(set(fb) | set(fa))
        diffs = [(k, fb.get(k), fa.get(k)) for k in all_k if fb.get(k) != fa.get(k)]
        num_k = [k for k in all_k if isinstance(fb.get(k), (int, float)) or isinstance(fa.get(k), (int, float))]
        num_diffs = [(k, fb.get(k), fa.get(k)) for k in num_k if fb.get(k) != fa.get(k)]
        id_k = [k for k in all_k if k.startswith("id_cards")]
        id_diffs = [(k, fb.get(k), fa.get(k)) for k in id_k if fb.get(k) != fa.get(k)]

        ref_items, got_items = count_items(ref), count_items(got)
        ref_tots, got_tots = extract_totals(ref), extract_totals(got)
        tot_ok = ref_tots == got_tots
        if tot_ok:
            tot_ok_pdfs += 1

        tot_fields += len(all_k)
        tot_exact += len(all_k) - len(diffs)
        tot_num += len(num_k)
        tot_num_exact += len(num_k) - len(num_diffs)
        tot_id += len(id_k)
        tot_id_exact += len(id_k) - len(id_diffs)
        tot_ref_items += ref_items
        tot_got_items += got_items
        tot_errs += len(got.get("errors") or [])

        row = {
            "file": p.name,
            "ref_dir": ref_path.parent.parent.name,
            "pages": results_by_stem[p.stem]["pages"],
            "elapsed_s": results_by_stem[p.stem]["elapsed_s"],
            "field_match_pct": round(100.0 * (len(all_k) - len(diffs)) / max(1, len(all_k)), 2),
            "num_match_pct": round(100.0 * (len(num_k) - len(num_diffs)) / max(1, len(num_k)), 2),
            "num_exact": f"{len(num_k)-len(num_diffs)}/{len(num_k)}",
            "ref_items": ref_items,
            "got_items": got_items,
            "ref_totals": ref_tots,
            "got_totals": got_tots,
            "total_exact": tot_ok,
            "errors": len(got.get("errors") or []),
            "sample_num_diffs": num_diffs[:5],
        }
        rows.append(row)
        print(
            f"  {p.name:28s} | {row['pages']:2d}p | F={row['field_match_pct']:6.2f}% | "
            f"N={row['num_match_pct']:6.2f}% ({row['num_exact']:7s}) | "
            f"items={ref_items:3d}->{got_items:3d} | tot_ok={str(tot_ok):5s} | errs={row['errors']}"
        )
        for k, bv, av in num_diffs[:3]:
            print(f"      NUM DIFF {k}: {bv!r} -> {av!r}")

    summary = {
        "provider": provider,
        "total_pdfs": len(pdfs),
        "total_pages": total_pages,
        "wall_s": round(wall_s, 2),
        "pages_per_sec": round(total_pages / wall_s, 3),
        "gen_tok_per_s": round(gen_toks / wall_s, 1),
        "spec_acc_pct": round(100.0 * acc_toks / draft_toks, 2) if draft_toks else None,
        "spec_mean_len": round(1.0 + acc_toks / drafts, 3) if drafts else None,
        "field_match_pct": round(100.0 * tot_exact / max(1, tot_fields), 2),
        "field_exact": f"{tot_exact}/{tot_fields}",
        "numeric_match_pct": round(100.0 * tot_num_exact / max(1, tot_num), 2),
        "numeric_exact": f"{tot_num_exact}/{tot_num}",
        "id_card_match_pct": round(100.0 * tot_id_exact / max(1, tot_id), 2),
        "id_card_exact": f"{tot_id_exact}/{tot_id}",
        "items_ref_vs_got": f"{tot_ref_items} -> {tot_got_items}",
        "totals_exact_pdfs": f"{tot_ok_pdfs}/{len(pdfs)}",
        "total_errors": tot_errs,
        "per_pdf": rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== {provider.upper()} SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_pdf"}, indent=2))
    return summary


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    all_summaries = []
    for provider, pdf_dir, ref_dirs in PROVIDERS:
        all_summaries.append(eval_provider(provider, pdf_dir, ref_dirs))
    (OUT_ROOT / "all_providers_summary.json").write_text(
        json.dumps(all_summaries, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
