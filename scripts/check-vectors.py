#!/usr/bin/env -S uv run --script
#
# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.15.0", "transformers==5.27.1"]
# ///

import json
import subprocess
import sys
from dataclasses import dataclass
from typing import TypedDict

import torch
from torch import Tensor
from transformers import AutoModelForMaskedLM, AutoTokenizer
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

# Different lengths on purpose: Swift encodes them in one padded batch
TEXTS = [
    "hello world",
    "Sparse retrieval expands a short query with related words that never appear in it.",
    (
        "The mitochondria is the organelle that produces most of the chemical energy a cell needs. "
        "It has its own small genome, which is inherited almost only from the mother, "
        "and it is thought to descend from a bacterium that was absorbed by an early cell."
    ),
    "What is the capital of France?",
]

# Swift runs in half precision and transformers here in full precision: expect small differences
MIN_COSINE = 0.995
MAX_ABS_DIFF = 0.1


class SwiftVector(TypedDict):
    indices: list[int]
    values: list[float]


@dataclass
class Comparison:
    cosine: float
    max_abs_diff: float
    reference_terms: int
    swift_terms: int

    def passed(self) -> bool:
        return self.cosine >= MIN_COSINE and self.max_abs_diff <= MAX_ABS_DIFF


def run_swift(binary: str, model_name: str, model_path: str) -> list[SwiftVector]:
    """Encode TEXTS with splade_cli: the last line it prints is the JSON."""
    command = [binary, "--json", model_name, model_path, *TEXTS]
    output = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    return json.loads(output.strip().splitlines()[-1])


def load_reference(path: str) -> tuple[PreTrainedTokenizerBase, PreTrainedModel]:
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForMaskedLM.from_pretrained(path).eval()  # full precision, CPU
    return tokenizer, model


@torch.no_grad()
def reference_vector(
    tokenizer: PreTrainedTokenizerBase, model: PreTrainedModel, text: str
) -> Tensor:
    """Encode one text alone (no padding): the ground truth."""
    inputs = tokenizer(text, truncation=True, max_length=512, return_tensors="pt")
    logits = model(**inputs).logits[0]  # [T, V]
    return torch.log1p(torch.relu(logits).max(dim=0).values)


def to_dense(vector: SwiftVector, vocab_size: int) -> Tensor:
    dense = torch.zeros(vocab_size)
    dense[torch.tensor(vector["indices"], dtype=torch.long)] = torch.tensor(
        vector["values"]
    )
    return dense


def compare(reference: Tensor, swift: Tensor) -> Comparison:
    return Comparison(
        cosine=torch.nn.functional.cosine_similarity(reference, swift, dim=0).item(),
        max_abs_diff=(reference - swift).abs().max().item(),
        reference_terms=int((reference > 0).sum().item()),
        swift_terms=int((swift > 0).sum().item()),
    )


def check_model(binary: str, label: str, model_name: str, model_path: str) -> bool:
    print(f"== {label} ==")
    swift_vectors = run_swift(binary, model_name, model_path)
    tokenizer, model = load_reference(model_path)
    vocab_size = model.config.vocab_size

    all_passed = True
    for text, swift_vector in zip(TEXTS, swift_vectors, strict=True):
        reference = reference_vector(tokenizer, model, text)
        result = compare(reference, to_dense(swift_vector, vocab_size))
        status = "PASS" if result.passed() else "FAIL"
        print(
            f"{status}  {text[:40]!r:44} cosine {result.cosine:.5f}  max diff {result.max_abs_diff:.4f}  "
            f"terms {result.reference_terms} vs {result.swift_terms}"
        )
        all_passed = all_passed and result.passed()
    return all_passed


def main() -> None:
    if len(sys.argv) < 4:
        sys.exit(
            "Usage: check-vectors.py <splade_cli binary> <granite_path> <spladev3_path>"
        )
    binary, granite_path, spladev3_path = sys.argv[1:4]
    granite_ok = check_model(binary, "granite-30m", "granite", granite_path)
    spladev3_ok = check_model(binary, "splade-v3", "spladev3", spladev3_path)
    sys.exit(0 if granite_ok and spladev3_ok else 1)


if __name__ == "__main__":
    main()
