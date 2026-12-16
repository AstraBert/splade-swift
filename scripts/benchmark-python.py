#!/usr/bin/env -S uv run --script
#
# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.15.0", "transformers==5.27.1"]
# ///

import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor
from transformers import AutoModelForMaskedLM, AutoTokenizer
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

BATCH_SIZE = 16
DATASETS = ["scidocs", "fiqa", "trec-covid"]
MAX_LENGTH = 512

# Same as the Swift code: Mac GPU in half precision
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "mps" else torch.float32

Encoder = Callable[[list[str]], Tensor]


@dataclass
class EncodeResult:
    documents_per_second: float
    mean_batch_ms: float
    slowest_batch_ms: float


def load_texts(path: str) -> list[str]:
    """Read the "text" field of every line of a .jsonl file."""
    with open(path) as f:
        return [json.loads(line)["text"] for line in f]


def load_model(path: str) -> tuple[PreTrainedTokenizerBase, PreTrainedModel]:
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForMaskedLM.from_pretrained(path, dtype=DTYPE).to(DEVICE).eval()
    return tokenizer, model


@torch.no_grad()
def encode(
    tokenizer: PreTrainedTokenizerBase, model: PreTrainedModel, texts: list[str]
) -> Tensor:
    """Encode texts into dense SPLADE vectors of shape [batch, vocab]."""
    inputs = tokenizer(
        texts, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt"
    )
    inputs = inputs.to(DEVICE)
    logits = model(**inputs).logits  # [B, T, V]
    activations = torch.relu(logits) * inputs["attention_mask"].unsqueeze(
        -1
    )  # zero out padding
    strongest = activations.max(dim=1).values  # [B, V]
    return torch.log1p(strongest.float()).cpu()  # .cpu() also waits for the GPU


def benchmark_encode(texts: list[str], encode_batch: Encoder) -> EncodeResult:
    """Time the encoding of texts, batch by batch."""
    encode_batch(texts[:BATCH_SIZE])  # warm-up: the first batch pays one-time costs

    texts = sorted(texts, key=len)  # similar lengths in one batch: less padding
    batch_seconds: list[float] = []
    for start in range(0, len(texts), BATCH_SIZE):
        begin = time.perf_counter()
        encode_batch(texts[start : start + BATCH_SIZE])
        batch_seconds.append(time.perf_counter() - begin)

    total = sum(batch_seconds)
    return EncodeResult(
        documents_per_second=len(texts) / total,
        mean_batch_ms=total / len(batch_seconds) * 1000,
        slowest_batch_ms=max(batch_seconds) * 1000,
    )


def run(label: str, model_path: str, data: dict[str, list[str]]) -> None:
    print(f"== {label} ==")
    begin = time.perf_counter()
    tokenizer, model = load_model(model_path)
    print(f"load (model + tokenizer): {time.perf_counter() - begin:.2f} s")

    for name, texts in data.items():
        result = benchmark_encode(texts, lambda batch: encode(tokenizer, model, batch))
        print(f"{name} ({len(texts)} docs, batch size {BATCH_SIZE}):")
        print(f"  throughput:    {result.documents_per_second:.1f} docs/s")
        print(f"  mean batch:    {result.mean_batch_ms:.0f} ms")
        print(f"  slowest batch: {result.slowest_batch_ms:.0f} ms")


def main() -> None:
    if len(sys.argv) < 4:
        sys.exit("Usage: benchmark-python.py <data_dir> <granite_path> <spladev3_path>")
    data_dir, granite_path, spladev3_path = sys.argv[1:4]
    data = {name: load_texts(f"{data_dir}/{name}.jsonl") for name in DATASETS}
    print(f"device: {DEVICE}, dtype: {DTYPE}")
    run("transformers: granite-30m", granite_path, data)
    run("transformers: splade-v3", spladev3_path, data)


if __name__ == "__main__":
    main()
