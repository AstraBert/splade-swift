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
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, TypedDict

import torch
from sentence_transformers import SparseEncoder
from torch import Tensor
from transformers import AutoModel

Kind = Literal["query", "document"]
Encode = Callable[[list[str], Kind], Tensor]  # texts -> dense [N, vocab]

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

# More than 512 tokens: SPARSEUP scores them in two chunks, and only it can read this much
LONG_TEXT = " ".join(["The quick brown fox jumps over the lazy dog."] * 80)

# Swift runs in full precision here, like the reference: only the code can make a difference
MIN_COSINE = 0.9999
MAX_ABS_DIFF = 0.01


class SwiftVector(TypedDict):
    indices: list[int]
    values: list[float]


@dataclass
class Check:
    label: str
    model_name: str  # the name splade_cli knows
    model_path: str
    kind: Kind
    texts: list[str]


@dataclass
class Comparison:
    cosine: float
    max_abs_diff: float
    reference_terms: int
    swift_terms: int

    def passed(self) -> bool:
        return self.cosine >= MIN_COSINE and self.max_abs_diff <= MAX_ABS_DIFF


def run_swift(binary: str, check: Check) -> list[SwiftVector]:
    """Encode the texts with splade_cli: the last line it prints is the JSON."""
    command = [binary, "--json", "--precision", "float32"]
    if check.kind == "query":
        command.append("--query")
    command += [check.model_name, check.model_path, *check.texts]
    output = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    return json.loads(output.strip().splitlines()[-1])


def load_reference(path: str, model_name: str) -> Encode:
    """The same model in full precision on the CPU: the ground truth."""
    if model_name == "sparseupv2":
        # sentence-transformers 6 cannot run this model: its forward returns a tensor
        model = AutoModel.from_pretrained(
            path, trust_remote_code=True, dtype=torch.float32
        ).eval()
        return lambda texts, kind: model.encode(texts, kind=kind)

    sparse_encoder = SparseEncoder(
        path,
        device="cpu",
        trust_remote_code=True,
        model_kwargs={"dtype": torch.float32},
    )

    def encode(texts: list[str], kind: Kind) -> Tensor:
        method = (
            sparse_encoder.encode_query
            if kind == "query"
            else sparse_encoder.encode_document
        )
        return method(texts).to_dense()

    return encode


@torch.no_grad()
def reference_vector(encode: Encode, text: str, kind: Kind) -> Tensor:
    """Encode one text alone (no padding) into a dense [vocab] vector."""
    return encode([text], kind)[0]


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


def run_check(binary: str, check: Check) -> bool:
    print(f"== {check.label} ({check.kind}s) ==")
    swift_vectors = run_swift(binary, check)
    reference = load_reference(check.model_path, check.model_name)

    all_passed = True
    for text, swift_vector in zip(check.texts, swift_vectors, strict=True):
        expected = reference_vector(reference, text, check.kind)
        result = compare(expected, to_dense(swift_vector, expected.shape[0]))
        status = "PASS" if result.passed() else "FAIL"
        print(
            f"{status}  {text[:40]!r:44} cosine {result.cosine:.5f}  max diff {result.max_abs_diff:.4f}  "
            f"terms {result.reference_terms} vs {result.swift_terms}"
        )
        all_passed = all_passed and result.passed()
    return all_passed


def main() -> None:
    if len(sys.argv) < 5:
        sys.exit(
            "Usage: check-vectors.py <splade_cli binary> <granite_path> <spladev3_path> <sparseup_path>"
        )
    binary, granite_path, spladev3_path, sparseup_path = sys.argv[1:5]
    checks = [
        Check("granite-30m", "granite", granite_path, "document", TEXTS),
        Check("splade-v3", "spladev3", spladev3_path, "document", TEXTS),
        Check(
            "sparseup-v2", "sparseupv2", sparseup_path, "document", TEXTS + [LONG_TEXT]
        ),
        Check("sparseup-v2", "sparseupv2", sparseup_path, "query", TEXTS),
    ]
    results = [run_check(binary, check) for check in checks]
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
