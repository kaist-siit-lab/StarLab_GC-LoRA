"""LAION Aesthetics 5+ -> parquet, writing filtered batches incrementally.

Adapted from the full fine-tuning data pipeline. Memory is
bounded by --batch_size; thirty million rows are not accumulated in a list.
"""
import argparse
import json
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="laion/laion2B-en-aesthetic")
    p.add_argument("--target_count", type=int, default=30_000_000)
    p.add_argument("--min_score", type=float, default=5.0)
    p.add_argument("--batch_size", type=int, default=50_000)
    p.add_argument("--output", default="data/30m_subset_score_5plus.parquet")
    args = p.parse_args()
    if args.target_count < 1 or args.batch_size < 1:
        p.error("target_count and batch_size must be positive")
    token = os.environ.get("HF_TOKEN")
    if not token:
        p.error("Set HF_TOKEN to an account with access to the LAION dataset")
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    from datasets import load_dataset
    output = Path(args.output)
    temporary = output.with_suffix(".partial.parquet")
    if output.exists() or temporary.exists():
        raise FileExistsError(f"Choose a new output path; {output} or {temporary} exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(args.dataset, split="train", streaming=True, token=token)
    schema = pa.schema([("url", pa.string()), ("caption", pa.string()), ("aesthetic_score", pa.float64())])
    count = scanned = 0
    with pq.ParquetWriter(str(temporary), schema) as writer:
        for batch in dataset.iter(batch_size=args.batch_size):
            frame = pd.DataFrame(batch)
            def column(*aliases):
                for alias in aliases:
                    if alias in frame.columns:
                        return frame[alias]
                raise ValueError(f"Missing column among {aliases}; available: {list(frame.columns)}")
            normalized = pd.DataFrame({"url": column("url", "URL"),
                                       "caption": column("caption", "TEXT", "text"),
                                       "aesthetic_score": pd.to_numeric(column("aesthetic_score", "AESTHETIC_SCORE", "aesthetic"), errors="coerce")})
            keep = normalized["aesthetic_score"] >= args.min_score
            keep &= normalized["url"].map(lambda s: isinstance(s, str) and bool(s.strip()))
            keep &= normalized["caption"].map(lambda s: isinstance(s, str) and bool(s.strip()))
            filtered = normalized.loc[keep].head(args.target_count - count)
            if len(filtered):
                writer.write_table(pa.Table.from_pandas(filtered, schema=schema, preserve_index=False))
                count += len(filtered)
            scanned += len(frame)
            print(f"scanned={scanned:,} accepted={count:,}/{args.target_count:,}", flush=True)
            if count == args.target_count:
                break
    if count == 0:
        raise RuntimeError("No valid metadata was collected")
    temporary.replace(output)
    output.with_suffix(".metadata.json").write_text(json.dumps({**vars(args), "rows_written": count,
        "rows_scanned": scanned, "downloaded_images": None}, indent=2) + "\n")
    print(f"Saved {count:,} URL/caption rows to {output}; actual image count depends on downloads")


if __name__ == "__main__":
    main()
