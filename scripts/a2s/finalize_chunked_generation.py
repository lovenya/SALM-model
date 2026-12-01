#!/usr/bin/env python
"""Validate and consolidate immutable chunked SALM generation output."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--expected", type=int, required=True)
    args = ap.parse_args()
    root, out = Path(args.chunks_root), Path(args.out_dir)
    if out.exists():
        raise SystemExit(f"refusing to overwrite final output: {out}")
    sourced_rows = []
    for manifest in sorted(root.glob("chunk_*/manifest.jsonl")):
        sourced_rows.extend(
            (manifest.parent, json.loads(line))
            for line in manifest.read_text().splitlines() if line.strip()
        )
    rows = [row for _, row in sourced_rows]
    if len(rows) != args.expected:
        raise SystemExit(f"expected {args.expected} rows, found {len(rows)}")
    ids = [row["sample_id"] for row in rows]
    if len(set(ids)) != args.expected:
        raise SystemExit("duplicate sample IDs across chunks")
    if any(row.get("status") != "success" for row in rows):
        raise SystemExit("one or more generation rows are unsuccessful")
    tmp = out.with_name(f".{out.name}.partial_{os.getpid()}")
    (tmp / "audio").mkdir(parents=True)
    for chunk_dir, row in sourced_rows:
        # Chunks are generated under a job-specific partial name and atomically
        # renamed when complete. The manifest therefore retains the old absolute
        # prefix; resolve the immutable WAV by basename inside its final chunk.
        src = chunk_dir / "audio" / Path(row["generated_file"]).name
        if not src.is_file():
            raise SystemExit(f"missing generated file: {src}")
        dst = tmp / "audio" / src.name
        os.link(src, dst)
        row["generated_file"] = str(dst).replace(str(tmp), str(out), 1)
        if "generated_file_rel" in row:
            row["generated_file_rel"] = f"audio/{src.name}"
    with (tmp / "manifest.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    tmp.rename(out)
    print(f"SUCCESS: consolidated {len(rows)} unique rows at {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
