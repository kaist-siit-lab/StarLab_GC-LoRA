"""Build the source/evaluation-reference distribution, excluding runs and caches."""
import argparse
import hashlib
from pathlib import Path
import zipfile


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", default=str(root.parent / (root.name + ".zip")))
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    output = Path(args.output).resolve()
    if output.exists() and not args.overwrite:
        raise FileExistsError(output)
    include_dirs = {"configs", "scripts", "data_processing", "coco_eval", "eval_refs", "docs", "tests"}
    files = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part.startswith(".") or part == "__pycache__" for part in rel.parts):
            continue
        if path.suffix in {".pyc", ".zip", ".tmp"} or path.name == "MANIFEST.sha256":
            continue
        if (len(rel.parts) == 1 and path.suffix in {".py", ".sh", ".md", ".txt"}) or rel.parts[0] in include_dirs or str(rel) == "coco/captions_coco14_test.pkl":
            files.append(path)
    manifest = root / "MANIFEST.sha256"
    manifest.write_text("".join(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(root).as_posix()}\n" for path in files))
    temporary = output.with_suffix(output.suffix + ".tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files + [manifest]:
            archive.write(path, str(Path(root.name) / path.relative_to(root)))
    with zipfile.ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("ZIP integrity check failed")
    temporary.replace(output)
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(output.suffix + ".sha256").write_text(f"{digest}  {output.name}\n")
    print(f"{output}\n{len(files)+1} files; {output.stat().st_size:,} bytes\nSHA256 {digest}")


if __name__ == "__main__":
    main()
