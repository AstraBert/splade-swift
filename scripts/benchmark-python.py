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
from typing import Any, Literal

import torch
import torch.nn.functional as F
from sentence_transformers import SparseEncoder
from torch import Tensor
from transformers import AutoModel

# Same as the Swift benchmark: 64 texts per call, sorted by length inside the call
TEXTS_PER_CALL = 64
BATCH_SIZE = 16
MAX_BATCH_TOKENS = 4096  # padded tokens per batch, as in the Swift library
DATASETS = ["scidocs", "fiqa", "trec-covid"]

# Same as the Swift code: Mac GPU, half precision (bfloat16 for SPARSEUP, as in Swift)
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
HALF = torch.float16 if DEVICE == "mps" else torch.float32
BFLOAT = torch.bfloat16 if DEVICE == "mps" else torch.float32

Encoder = Callable[[list[str]], None]

# "sentence-transformers": ST's encode. "reference": the SPARSEUP authors' encode().
# "optimized": the same math as the Swift code, written by hand in torch.
Variant = Literal["sentence-transformers", "reference", "optimized"]


@dataclass
class EncodeResult:
    documents_per_second: float
    mean_call_ms: float
    slowest_call_ms: float


def load_texts(path: str) -> list[str]:
    """Read the "text" field of every line of a .jsonl file."""
    with open(path) as f:
        return [json.loads(line)["text"] for line in f]


@torch.inference_mode()
def encode_optimized(model: Any, texts: list[str]) -> Tensor:
    """SPARSEUP documents -> [N, vocab]: same math as model.encode(), minus the waste.

    Like the Swift code: shift, relu and top-k run on the raw scores, the max over
    tokens comes next, and the log is applied last, on [N, vocab] only.
    """
    config = model.config
    prefix, max_length = model._encode_args("document", None)
    ids, attention, pooling, _ = model._tokenize(texts, prefix, max_length)
    ids, attention, pooling = ids.to(DEVICE), attention.to(DEVICE), pooling.to(DEVICE)

    hidden = model.model(input_ids=ids, attention_mask=attention).last_hidden_state
    scores = F.relu(model.decoder(model.head(hidden)) - config.logit_shift)  # [B, T, V]
    cutoff = scores.topk(config.position_top_k, dim=-1).values[..., -1:]
    scores = scores * (scores >= cutoff) * pooling.unsqueeze(-1).to(scores.dtype)
    best = scores.max(dim=1).values.float()  # [B, V]
    folded, _ = model._fold(torch.log1p(best / config.logit_sigma))
    return folded.cpu()  # also waits for the GPU


def make_batches(lengths: list[int]) -> list[list[int]]:
    """Same rule as the Swift makeBatches: short texts first, within both limits."""
    shortest_first = sorted(range(len(lengths)), key=lengths.__getitem__)
    batches: list[list[int]] = []
    current: list[int] = []
    for i in shortest_first:
        # texts come shortest first, so text i is the longest of the batch it would join
        full = len(current) >= BATCH_SIZE
        too_big = (len(current) + 1) * lengths[i] > MAX_BATCH_TOKENS
        if current and (full or too_big):
            batches.append(current)
            current = []
        current.append(i)
    if current:
        batches.append(current)
    return batches


def token_lengths(model: Any, texts: list[str]) -> list[int]:
    prefix, max_length = model._encode_args("document", None)
    tokenizer = model._get_tokenizer()
    ids = tokenizer(
        [f"{prefix} {text}" for text in texts], truncation=True, max_length=max_length
    )["input_ids"]
    return [len(row) for row in ids]


def encode_in_batches(
    model: Any, texts: list[str], encode_batch: Callable[[list[str]], object]
) -> None:
    """Encode texts in the batches the Swift library would make."""
    for batch in make_batches(token_lengths(model, texts)):
        encode_batch([texts[i] for i in batch])


def load_sparseup(path: str, dtype: torch.dtype) -> Any:
    # sentence-transformers 6 cannot run this model: its forward returns a tensor
    model = AutoModel.from_pretrained(path, trust_remote_code=True, dtype=dtype)
    return model.to(DEVICE).eval()


def load_encoder(path: str, dtype: torch.dtype, variant: Variant) -> Encoder:
    """Load a model: the returned function encodes texts as documents."""
    if variant == "reference":
        model = load_sparseup(path, dtype)
        # this encode() does not batch by length, so we do it, like the Swift library
        return lambda texts: encode_in_batches(
            model, texts, lambda batch: model.encode(batch, kind="document")
        )

    if variant == "optimized":
        model = load_sparseup(path, dtype)
        check_same_as_reference(model)
        return lambda texts: encode_in_batches(
            model, texts, lambda batch: encode_optimized(model, batch)
        )

    sparse_encoder = SparseEncoder(
        path, device=DEVICE, trust_remote_code=True, model_kwargs={"dtype": dtype}
    )

    def encode_documents(texts: list[str]) -> None:
        # .cpu() also waits for the GPU
        sparse_encoder.encode_document(texts, batch_size=BATCH_SIZE).cpu()

    return encode_documents


def check_same_as_reference(model: Any) -> None:
    """Stop if the optimized encoder does not give the reference vectors."""
    texts = [
        "hello world",
        "Sparse retrieval expands a short query with related words.",
    ]
    expected = model.encode(texts, kind="document").float()
    actual = encode_optimized(model, texts).float()
    cosine = F.cosine_similarity(expected, actual, dim=1).min().item()
    if cosine < 0.99:
        sys.exit(f"optimized encoder differs from the reference: cosine {cosine:.4f}")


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


def run(
    label: str,
    model_path: str,
    dtype: torch.dtype,
    data: dict[str, list[str]],
    variant: Variant = "sentence-transformers",
) -> None:
    print(f"== {label} ==")
    begin = time.perf_counter()
    encode = load_encoder(model_path, dtype, variant)
    print(f"load (model + tokenizer): {time.perf_counter() - begin:.2f} s")

    for name, texts in data.items():
        result = benchmark_encode(texts, encode)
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
    run("sparseup-v2 (authors' encode)", sparseup_path, BFLOAT, data, "reference")
    run("sparseup-v2 (optimized torch)", sparseup_path, BFLOAT, data, "optimized")


if __name__ == "__main__":
    main()
