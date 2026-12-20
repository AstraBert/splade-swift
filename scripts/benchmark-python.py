#!/usr/bin/env -S uv run --script
#
# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "torch==2.15.0",
#     "transformers==5.27.1",
#     "sentence-transformers==6.3.0",
# ]
# ///

import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass

import torch
from sentence_transformers import SparseEncoder

# Same as the Swift benchmark: 64 texts per call, and encode() sorts them by length
TEXTS_PER_CALL = 64
BATCH_SIZE = 16
DATASETS = ["scidocs", "fiqa", "trec-covid"]

# Same as the Swift code: Mac GPU, half precision (bfloat16 for SPARSEUP, as in Swift)
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
HALF = torch.float16 if DEVICE == "mps" else torch.float32
BFLOAT = torch.bfloat16 if DEVICE == "mps" else torch.float32

Encoder = Callable[[list[str]], None]


@dataclass
class EncodeResult:
    documents_per_second: float
    mean_call_ms: float
    slowest_call_ms: float


def load_texts(path: str) -> list[str]:
    """Read the "text" field of every line of a .jsonl file."""
    with open(path) as f:
        return [json.loads(line)["text"] for line in f]


def load_model(path: str, dtype: torch.dtype) -> SparseEncoder:
    return SparseEncoder(
        path, device=DEVICE, trust_remote_code=True, model_kwargs={"dtype": dtype}
    )


def benchmark_encode(texts: list[str], encode: Encoder) -> EncodeResult:
    """Time the encoding of texts, TEXTS_PER_CALL at a time."""
    encode(texts[:TEXTS_PER_CALL])  # warm-up: the first call pays one-time costs

    call_seconds: list[float] = []
    for start in range(0, len(texts), TEXTS_PER_CALL):
        begin = time.perf_counter()
        encode(texts[start : start + TEXTS_PER_CALL])
        call_seconds.append(time.perf_counter() - begin)

    total = sum(call_seconds)
    return EncodeResult(
        documents_per_second=len(texts) / total,
        mean_call_ms=total / len(call_seconds) * 1000,
        slowest_call_ms=max(call_seconds) * 1000,
    )


def encode_documents(model: SparseEncoder, texts: list[str]) -> None:
    """Encode texts as documents; .cpu() also waits for the GPU."""
    model.encode_document(texts, batch_size=BATCH_SIZE).cpu()


def run(
    label: str, model_path: str, dtype: torch.dtype, data: dict[str, list[str]]
) -> None:
    print(f"== {label} ==")
    begin = time.perf_counter()
    model = load_model(model_path, dtype)
    print(f"load (model + tokenizer): {time.perf_counter() - begin:.2f} s")

    for name, texts in data.items():
        result = benchmark_encode(texts, lambda batch: encode_documents(model, batch))
        print(f"{name} ({len(texts)} docs, {TEXTS_PER_CALL} per encode call):")
        print(f"  throughput:    {result.documents_per_second:.1f} docs/s")
        print(f"  mean call:     {result.mean_call_ms:.0f} ms")
        print(f"  slowest call:  {result.slowest_call_ms:.0f} ms")


def main() -> None:
    if len(sys.argv) < 5:
        sys.exit(
            "Usage: benchmark-python.py <data_dir> <granite_path> <spladev3_path> <sparseup_path>"
        )
    data_dir, granite_path, spladev3_path, sparseup_path = sys.argv[1:5]
    data = {name: load_texts(f"{data_dir}/{name}.jsonl") for name in DATASETS}
    print(f"device: {DEVICE}")
    run("sentence-transformers: granite-30m", granite_path, HALF, data)
    run("sentence-transformers: splade-v3", spladev3_path, HALF, data)
    run("sentence-transformers: sparseup-v2", sparseup_path, BFLOAT, data)


if __name__ == "__main__":
    main()
