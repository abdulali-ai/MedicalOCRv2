#!/usr/bin/env python3
"""Run all 21 Janzour scanned PDFs against live OCR API and compare against Nov 25 references."""
from __future__ import annotations

import json
import time
from pathlib import Path

import fitz
import httpx

API_BASE = "http://127.0.0.1:5000"
API_KEY = "ocr-dev-api-key-change-in-production"
PDF_DIR = Path("/home/utec/ocr/results/2026-11-15/janzour")
REF_DIR = Path("/home/utec/ocr/results/2026-11-25/janzour")
OUT_DIR = Path("/home/utec/ocr/profiling_results/janzour_eval_hybrid")
OUT_DIR.mkdir(parents=True, exist_ok=True)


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


def extract_nets(res: dict) -> list:
    nets = []
    for inv in res.get("invoices") or []:
        summ = inv.get("summary") or {}
        net = (summ.get("net") or {}).get("value") if isinstance(summ.get("net"), dict) else summ.get("net")
        nets.append(net)
    return nets


def main():
    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    headers = {"X-API-Key": API_KEY}
    t0 = time.perf_counter()

    results_by_stem: dict[str, dict] = {}
    with httpx.Client(timeout=60.0) as client:
        # Submit in waves of 7 PDFs
        for wave_idx in range(0, len(pdfs), 7):
            wave = pdfs[wave_idx : wave_idx + 7]
            pending: dict[str, tuple[Path, float]] = {}
            for p in wave:
                ts = time.perf_counter()
                with p.open("rb") as f:
                    r = client.post(
                        f"{API_BASE}/process-pdf/",
                        headers=headers,
                        data={"template": "janzour"},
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
                        (OUT_DIR / f"{p.stem}.json").write_text(
                            json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
                        )
                        with fitz.open(p) as doc:
                            n_pages = doc.page_count
                        results_by_stem[p.stem] = {
                            "elapsed_s": round(dt, 2),
                            "status": job.get("status"),
                            "pages": n_pages,
                            "result": res,
                        }
                        print(
                            f"  [DONE] {p.name:28s} | {results_by_stem[p.stem]['pages']:2d}p | "
                            f"{dt:5.1f}s | invs={len(res.get('invoices') or [])} | "
                            f"items={count_items(res):3d} | errs={len(res.get('errors') or [])}",
                            flush=True,
                        )
                if pending:
                    time.sleep(0.4)

    wall_s = time.perf_counter() - t0
    total_pages = sum(v["pages"] for v in results_by_stem.values())
    print(f"\n=== COMPLETED {len(pdfs)} JANZOUR PDFs ({total_pages} pages) in {wall_s:.2f}s ({total_pages/wall_s:.2f} pages/s) ===\n")

    tot_fields = tot_exact = tot_num = tot_num_exact = tot_id = tot_id_exact = 0
    tot_ref_items = tot_got_items = net_matches = net_total = 0
    rows = []
    for p in pdfs:
        ref_path = REF_DIR / f"{p.stem}.json"
        ref = json.loads(ref_path.read_text(encoding="utf-8"))
        got = results_by_stem[p.stem]["result"]

        keys_to_cmp = ("invoices", "id_cards", "other_pages", "errors")
        fb = flatten({k: ref.get(k) for k in keys_to_cmp})
        fa = flatten({k: got.get(k) for k in keys_to_cmp})
        all_k = sorted(set(fb) | set(fa))
        diffs = [(k, fb.get(k), fa.get(k)) for k in all_k if fb.get(k) != fa.get(k)]

        n_exact = len(all_k) - len(diffs)
        num_k = [k for k in all_k if isinstance(fb.get(k), (int, float)) or isinstance(fa.get(k), (int, float))]
        num_diffs = [(k, fb.get(k), fa.get(k)) for k in num_k if fb.get(k) != fa.get(k)]
        id_k = [k for k in all_k if k.startswith("id_cards")]
        id_diffs = [(k, fb.get(k), fa.get(k)) for k in id_k if fb.get(k) != fa.get(k)]

        ref_items, got_items = count_items(ref), count_items(got)
        ref_nets, got_nets = extract_nets(ref), extract_nets(got)
        net_ok = ref_nets == got_nets
        net_total += 1
        if net_ok:
            net_matches += 1

        tot_fields += len(all_k)
        tot_exact += n_exact
        tot_num += len(num_k)
        tot_num_exact += len(num_k) - len(num_diffs)
        tot_id += len(id_k)
        tot_id_exact += len(id_k) - len(id_diffs)
        tot_ref_items += ref_items
        tot_got_items += got_items

        row = {
            "file": p.name,
            "pages": results_by_stem[p.stem]["pages"],
            "elapsed_s": results_by_stem[p.stem]["elapsed_s"],
            "field_match_pct": round(100.0 * n_exact / max(1, len(all_k)), 2),
            "num_match_pct": round(100.0 * (len(num_k) - len(num_diffs)) / max(1, len(num_k)), 2),
            "ref_items": ref_items,
            "got_items": got_items,
            "ref_nets": ref_nets,
            "got_nets": got_nets,
            "net_exact": net_ok,
            "errors": len(got.get("errors") or []),
            "sample_num_diffs": num_diffs[:4],
        }
        rows.append(row)
        print(
            f"  {p.name:28s} | {row['pages']:2d}p | fields={row['field_match_pct']:6.2f}% | "
            f"nums={row['num_match_pct']:6.2f}% ({len(num_k)-len(num_diffs)}/{len(num_k)}) | "
            f"items={ref_items:3d}->{got_items:3d} | net_ok={str(net_ok):5s} | errs={row['errors']}"
        )
        for k, bv, av in num_diffs[:3]:
            print(f"      NUM DIFF {k}: {bv!r} -> {av!r}")

    summary = {
        "total_pdfs": len(pdfs),
        "total_pages": total_pages,
        "wall_s": round(wall_s, 2),
        "pages_per_sec": round(total_pages / wall_s, 3),
        "overall_field_match_pct": round(100.0 * tot_exact / max(1, tot_fields), 2),
        "overall_field_exact": f"{tot_exact}/{tot_fields}",
        "numeric_match_pct": round(100.0 * tot_num_exact / max(1, tot_num), 2),
        "numeric_exact": f"{tot_num_exact}/{tot_num}",
        "id_card_match_pct": round(100.0 * tot_id_exact / max(1, tot_id), 2),
        "id_card_exact": f"{tot_id_exact}/{tot_id}",
        "items_ref_vs_got": f"{tot_ref_items} -> {tot_got_items}",
        "grand_total_exact_pdfs": f"{net_matches}/{net_total}",
        "per_pdf": rows,
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== JANZOUR 21-PDF SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_pdf"}, indent=2))


if __name__ == "__main__":
    main()
