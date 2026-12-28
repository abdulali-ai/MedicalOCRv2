#!/usr/bin/env python3
"""Warm up xgrammar tokenizer compilation and multimodal Triton kernels after vLLM starts."""
from __future__ import annotations

import base64
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request

from PIL import Image


def _tiny_jpeg_b64() -> str:
    img = Image.new("RGB", (256, 256), color=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main() -> int:
    port = os.environ.get("VLLM_PORT", "8000")
    model = os.environ.get("VLLM_MODEL_NAME", "numind/NuExtract3-FP8")
    base = f"http://127.0.0.1:{port}"

    # Wait up to 300s for vLLM HTTP server to become reachable.
    deadline = time.monotonic() + 300.0
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base}/v1/models", timeout=5.0) as resp:
                if resp.status == 200:
                    break
        except Exception:
            time.sleep(1.0)
    else:
        print("warmup_vllm: timed out waiting for vLLM", file=sys.stderr, flush=True)
        return 1

    template = {"ok": "string"}
    schema = {
        "type": "object",
        "properties": {"ok": {"type": "string"}},
        "required": ["ok"],
        "additionalProperties": False,
    }
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": 8,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{_tiny_jpeg_b64()}"},
                    }
                ],
            }
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "warmup", "schema": schema},
        },
        "chat_template_kwargs": {
            "template": json.dumps(template),
            "enable_thinking": False,
        },
    }
    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=120.0) as resp:
            resp.read()
        dt = time.perf_counter() - t0
        print(f"warmup_vllm: xgrammar + multimodal JIT warmup completed in {dt:.2f}s", flush=True)
        return 0
    except Exception as exc:
        print(f"warmup_vllm: warmup request failed: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
