#!/usr/bin/env python3
"""Refuse to serve unless the NuExtract3-FP8 checkpoint config matches this deployment.

Reads the local checkpoint config. Does not download weights.
Validates MTP weights are present when VLLM_MTP_NUM_SPEC_TOKENS > 0.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

MODEL_DIR = Path(os.environ.get("VLLM_MODEL_DIR", "/models/NuExtract3-FP8"))
CONFIG_PATH = MODEL_DIR / "config.json"
MAX_MODEL_LEN = 32768


def main() -> None:
    try:
        with open(CONFIG_PATH, encoding="utf-8") as response:
            config = json.load(response)
    except Exception as exc:
        sys.exit(f"NuExtract3-FP8 config.json is missing or unreadable: {exc}")

    if config.get("model_type") != "qwen3_5":
        sys.exit(f"Unexpected model_type: {config.get('model_type')}")

    quant = config.get("quantization_config") or {}
    if quant.get("quant_method") != "compressed-tensors":
        sys.exit(f"Expected compressed-tensors FP8 quantization, got {quant.get('quant_method')}")

    vision = config.get("vision_config") or {}
    if vision.get("patch_size") != 16 or vision.get("spatial_merge_size") != 2:
        sys.exit(
            "Vision preprocessor does not match the recorded budget "
            f"(patch_size={vision.get('patch_size')}, spatial_merge_size={vision.get('spatial_merge_size')})"
        )

    text = config.get("text_config") or {}
    max_pos = int(text.get("max_position_embeddings") or 0)
    if max_pos < MAX_MODEL_LEN:
        sys.exit(f"Checkpoint context {max_pos} is smaller than --max-model-len {MAX_MODEL_LEN}")

    mtp_tokens = int(os.environ.get("VLLM_MTP_NUM_SPEC_TOKENS", "0") or "0")
    mtp_layers = int(text.get("mtp_num_hidden_layers") or 0)
    if mtp_tokens > 0:
        if mtp_layers < 1 or not (MODEL_DIR / "model_mtp.safetensors").is_file():
            sys.exit(
                f"MTP enabled (num_speculative_tokens={mtp_tokens}) but checkpoint is missing "
                f"MTP weights (mtp_num_hidden_layers={mtp_layers})"
            )

    print(
        "checkpoint ok:"
        f" quantization={quant.get('quant_method')}"
        f" patch={vision.get('patch_size')}"
        f" merge={vision.get('spatial_merge_size')}"
        f" max_position_embeddings={max_pos}"
        f" serving_max_model_len={MAX_MODEL_LEN}"
        f" mtp_num_hidden_layers={mtp_layers}"
        f" mtp_enabled={str(mtp_tokens > 0).lower()}"
        f" mtp_num_spec_tokens={mtp_tokens}"
    )


if __name__ == "__main__":
    main()
