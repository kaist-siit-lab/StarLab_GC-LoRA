"""Collect per-track JSON metrics in one CSV; never fills missing scores with zero."""
import argparse
import csv
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory")
    args = p.parse_args()
    root = Path(args.directory)
    rows = []
    for path in sorted(root.glob("cfg*/**/metrics.json")):
        result = json.loads(path.read_text())
        rows.append({"run": str(path.parent.relative_to(root)), **{
            k: v for k, v in result.items() if isinstance(v, (int, float))}})
    if not rows:
        raise SystemExit("No metrics.json files found")
    columns = ["run"] + sorted(set().union(*(r.keys() for r in rows)) - {"run"})
    with (root / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(str(r.get(c, "")) for c in columns) + " |" for r in rows]
    (root / "summary.md").write_text("\n".join(lines) + "\n")
    print(root / "summary.csv")


if __name__ == "__main__":
    main()
