"""Extract PDF text by physical page, without looking at questions or labels."""
import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

from build_colqwen2 import (
    COMPACT_MANIFEST,
    MANIFEST,
    RAW,
    ROOT,
    corpus,
    digest,
    log,
    now,
    run_lock,
    write_json,
)

PAGES = ROOT / "data/indexes/pages-pdfium-5.13.0"
# Fingerprint of the independently verified 723 reports after whitespace normalization.
TEXT_SHA = "f094a36bf2732fca7981f5cfc8e81889fd508efd4e134707bf14dbdca21c077c"


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def manifest_bytes(pdf_dir):
    """Build the reference inventory from public PDFs alone, before reading any questions."""
    import pypdfium2 as pdf

    paths = sorted(pdf_dir.glob("*.pdf"), key=lambda p: p.name)
    if len(paths) != 723:
        raise ValueError(f"Expected 723 report PDFs in {pdf_dir}, found {len(paths)}")
    lines = []
    for path in paths:
        ticker, year = path.stem.rsplit("_10K_", 1)
        with pdf.PdfDocument(path) as document:
            count = len(document)
        row = dict(
            filename=path.name,
            path="pdf/" + path.name,
            ticker=ticker,
            filename_year=int(year),
            pages=count,
            size_bytes=path.stat().st_size,
            sha256=digest(path),
        )
        lines.append(json.dumps(row, sort_keys=True, separators=(",", ":")))
    content = ("\n".join(lines) + "\n").encode("utf8")
    if hashlib.sha256(content).hexdigest() != COMPACT_MANIFEST:
        raise ValueError("PDF inventory differs from the pinned FinMRAGBench-Corpus snapshot")
    return content


def ensure_manifest(raw):
    file = raw / "manifest.jsonl"
    if not file.exists():
        content = manifest_bytes(raw / "pdf")
        with file.open("xb") as f:
            f.write(content)
        log("Verified and indexed the 723 source PDFs")
    return corpus(raw)


def extract(job):
    import pypdfium2 as pdf

    row, folder = job
    source = RAW / row["path"]
    if digest(source) != row["sha256"]:
        raise ValueError(f"PDF mismatch: {source}")
    path = folder / f"{source.stem}.json"
    if path.exists():
        data = json.loads(path.read_bytes())
        if (
            data["pdf"] == row["sha256"]
            and len(data["pages"]) == row["pages"]
            and data["hash"] == fingerprint(data["pages"])
        ):
            return source.stem, data["hash"]
    pages = []
    with pdf.PdfDocument(source) as doc:
        if len(doc) != row["pages"]:
            raise ValueError(f"Wrong length: {source}")
        for page in doc:
            text = page.get_textpage()
            pages.append(text.get_text_bounded().replace("\r\n", "\n").strip())
            text.close()
            page.close()
    sha = fingerprint(pages)
    write_json(path, dict(pdf=row["sha256"], hash=sha, pages=pages))
    return source.stem, sha


def iter_reports(folder):
    meta = json.loads((folder / "source.json").read_bytes())
    if meta["manifest"] != MANIFEST or meta["text"] != TEXT_SHA or meta["pdfium"] != "5.13.0":
        raise ValueError("Unexpected page cache version")
    checks = {}
    for row in corpus(RAW):
        key = Path(row["filename"]).stem
        data = json.loads((folder / f"{key}.json").read_bytes())
        pages = data["pages"]
        if data["pdf"] != row["sha256"] or len(pages) != row["pages"]:
            raise ValueError(f"Invalid text source for {key}")
        checks[key] = fingerprint(pages)
        yield key, pages
    if fingerprint(checks) != TEXT_SHA:
        raise ValueError("Incorrect page text or order")


def main():
    import pypdfium2 as pdf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PAGES)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if str(pdf.PYPDFIUM_INFO) != "5.13.0":
        raise ValueError("Use pypdfium2==5.13.0")
    args.out.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    with run_lock(args.out):
        rows = ensure_manifest(RAW)
        hashes = {}
        with ProcessPoolExecutor(args.workers) as pool:
            for key, sha in pool.map(extract, ((row, args.out) for row in rows)):
                hashes[key] = sha
                if len(hashes) % 100 == 0:
                    log(f"Checked {len(hashes)}/{len(rows)} reports")
        if fingerprint(hashes) != TEXT_SHA:
            raise ValueError("Extracted text differs from the verified corpus")
        write_json(
            args.out / "source.json",
            dict(
                manifest=MANIFEST,
                text=TEXT_SHA,
                pdfium=str(pdf.PYPDFIUM_INFO),
                reports=len(rows),
                pages=sum(r["pages"] for r in rows),
                finished=now(),
                seconds=perf_counter() - start,
                command=sys.argv,
                script_sha256=digest(Path(__file__)),
            ),
        )
        log(f"Verified {len(hashes)} reports in {perf_counter()-start:.1f}s")


if __name__ == "__main__":
    main()
