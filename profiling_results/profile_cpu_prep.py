#!/usr/bin/env python3
"""Profile CPU-side PDF rendering (PyMuPDF), e-PDF parsing (pdfplumber+bidi), and PIL/JPEG query encoding."""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, "/home/utec/ocr")
from app.core.document.render import extract_images_from_pdf
from app.core.epdf import get_epdf_parser
from app.core.extract.budget import CLASSIFY_IMAGE_DPI, VLLM_IMAGE_DPI
from app.core.extract.client import _prepare_encoded_query
from app.core.extract.examples import classifier_examples, invoice_examples
from app.core.extract.templates import load_registry


def main():
    out_json = Path(sys.argv[1])
    render_out_dir = Path(sys.argv[2])
    render_out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Profile PyMuPDF 300 DPI rendering on scanned test PDFs
    scanned_pdfs = [
        ("janzour", "/home/utec/ocr/results/2026-11-15/janzour/Claim 2.pdf"),
        ("janzour", "/home/utec/ocr/results/2026-11-15/janzour/Claim 1.pdf"),
        ("safwa", "/home/utec/ocr/results/2026-11-15/safwa/3.pdf"),
        ("musafat", "/home/utec/ocr/results/2026-11-15/musafat/6.pdf"),
        ("massara", "/home/utec/ocr/results/2026-11-15/massara/img11242025_0015.pdf"),
    ]
    render_stats = []
    all_rendered = []
    for tpl, pdf_path in scanned_pdfs:
        sub = render_out_dir / f"{tpl}_{Path(pdf_path).stem.replace(' ', '_')}"
        t0 = time.perf_counter()
        imgs = extract_images_from_pdf(pdf_path, str(sub))
        dt = time.perf_counter() - t0
        render_stats.append({
            "template": tpl,
            "file": Path(pdf_path).name,
            "pages": len(imgs),
            "render_s": round(dt, 3),
            "ms_per_page": round(dt * 1000.0 / max(1, len(imgs)), 2),
        })
        all_rendered.extend([(tpl, p) for p in imgs])

    # 2. Profile e-PDF pdfplumber + bidi parsing
    epdf_pdfs = [
        "/home/utec/ocr/tests/epdfs/janzour/document - 2026-10-28T121905.859.pdf",
        "/home/utec/ocr/tests/epdfs/janzour/document - 2026-10-28T121733.990.pdf",
    ]
    parser = get_epdf_parser("janzour")
    epdf_stats = []
    for pdf_path in epdf_pdfs:
        t0 = time.perf_counter()
        doc = parser(pdf_path)
        dt = time.perf_counter() - t0
        epdf_stats.append({
            "file": Path(pdf_path).name,
            "pages": len(doc.pages),
            "parse_s": round(dt, 3),
            "ms_per_page": round(dt * 1000.0 / max(1, len(doc.pages)), 2),
            "total_chars": sum(len(p.text) for p in doc.pages),
        })

    # 3. Profile extract_worker PIL resize + DPI cap + JPEG base64 encoding
    registry = load_registry()
    enc_classify_ms = []
    enc_invoice_ms = []
    for tpl, img_path in all_rendered[:10]:
        schema = registry.get(tpl)
        c_ex = classifier_examples(tpl)
        i_ex = invoice_examples(tpl, "invoice")
        t0 = time.perf_counter()
        _prepare_encoded_query(img_path, {"document_type": list(schema["classify"]["document_type"])}, 256, c_ex, 1, False, CLASSIFY_IMAGE_DPI)
        enc_classify_ms.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _prepare_encoded_query(img_path, schema["invoice"], 8192, i_ex, 1, True, VLLM_IMAGE_DPI)
        enc_invoice_ms.append((time.perf_counter() - t0) * 1000.0)

    res = {
        "pymupdf_render_300dpi": render_stats,
        "pymupdf_total_pages": sum(x["pages"] for x in render_stats),
        "pymupdf_total_s": round(sum(x["render_s"] for x in render_stats), 3),
        "pymupdf_mean_ms_per_page": round(1000.0 * sum(x["render_s"] for x in render_stats) / max(1, sum(x["pages"] for x in render_stats)), 2),
        "epdf_pdfplumber_bidi": epdf_stats,
        "epdf_mean_ms_per_page": round(1000.0 * sum(x["parse_s"] for x in epdf_stats) / max(1, sum(x["pages"] for x in epdf_stats)), 2),
        "client_encode_classify_mean_ms": round(sum(enc_classify_ms) / max(1, len(enc_classify_ms)), 2),
        "client_encode_invoice_mean_ms": round(sum(enc_invoice_ms) / max(1, len(enc_invoice_ms)), 2),
    }
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
