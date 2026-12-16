#!/usr/bin/env -S uv run --script
#
# /// script
# requires-python = ">=3.12"
# dependencies = ["pyarrow==26.0.1"]
# ///

import json
import sys

import pyarrow.parquet as pq

DEFAULT_LIMIT = 1000


def join_title_and_text(title: str | None, text: str | None) -> str:
    return f"{title or ''} {text or ''}".strip()


def convert(source: str, target: str, limit: int) -> int:
    """Write the first `limit` documents of a BEIR parquet corpus as one {"text": ...} JSON line each."""
    table = pq.read_table(source, columns=["title", "text"]).slice(0, limit)
    titles: list[str | None] = table.column("title").to_pylist()
    texts: list[str | None] = table.column("text").to_pylist()
    with open(target, "w") as f:
        f.writelines(json.dumps({"text": join_title_and_text(title, text)}) + "\n" for title, text in zip(titles, texts))
    return len(texts)


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit("Usage: parquet-to-jsonl.py <corpus.parquet> <out.jsonl> [limit]")
    source, target = sys.argv[1], sys.argv[2]
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else DEFAULT_LIMIT
    print(f"Wrote {convert(source, target, limit)} documents to {target}")


if __name__ == "__main__":
    main()
