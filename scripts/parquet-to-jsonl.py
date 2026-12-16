#!/usr/bin/env -S uv run --script
#
# /// script
# requires-python = ">=3.13"
# dependencies = ["pyarrow"]
# ///

"""Turn a BEIR-style parquet corpus into JSON lines: one {"text": "<title> <text>"} per line.

Usage: ./parquet-to-jsonl.py <corpus.parquet> <out.jsonl> [limit]
"""

import json
import sys

import pyarrow.parquet as pq

source, target = sys.argv[1], sys.argv[2]
limit = int(sys.argv[3]) if len(sys.argv) > 3 else 1000

table = pq.read_table(source, columns=["title", "text"]).slice(0, limit)
titles = table.column("title").to_pylist()
texts = table.column("text").to_pylist()

with open(target, "w") as f:
    for title, text in zip(titles, texts):
        joined = f"{title or ''} {text or ''}".strip()
        f.write(json.dumps({"text": joined}) + "\n")

print(f"Wrote {len(texts)} documents to {target}")
