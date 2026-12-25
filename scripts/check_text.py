"""Check the text vectors and join all pages to the existing ColQwen2 shards."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from safetensors import safe_open
import torch

from build_colqwen2 import MANIFEST, OUT, RAW, corpus, digest, now, write_json
from build_text import INDEX, MODEL_SHA, REVISION, read_shard
from prepare_pages import PAGES, TEXT_SHA, fingerprint, iter_reports


def page_map(folder):
    visual = json.loads((OUT / "index.json").read_bytes())
    checked = json.loads((OUT / "validation.json").read_bytes())
    if (
        not checked["complete"]
        or visual["signature"] != checked["signature"]
        or visual["config"]["manifest"] != MANIFEST
        or len(visual["reports"]) != 723
    ):
        raise ValueError("A validated ColQwen2 index is required")
    sources = {Path(row["filename"]).stem: row for row in corpus(RAW)}
    available, empty = set(), set()
    for report, pages in iter_reports(folder):
        record = visual["reports"][report]
        if record["pdf_sha256"] != sources[report]["sha256"] or record["pages"] != len(pages):
            raise ValueError(f"Visual source mismatch: {report}")
        names = [f"{report}_{n}.jpg" for n in range(1, len(pages) + 1)]
        with safe_open(str(OUT / record["file"]), framework="pt", device="cpu") as data:
            if set(data.keys()) != set(names) or data.metadata()["pdf"] != record["pdf_sha256"]:
                raise ValueError(f"Visual key mismatch: {report}")
        for name, text in zip(names, pages, strict=True):
            (available if text else empty).add(name)
    if len(available | empty) != 96549 or len(empty) != 55 or available & empty:
        raise ValueError("Duplicate, empty or missing page IDs")
    return available, empty, visual["signature"]


def load_index(root, pages, partial=False):
    start = perf_counter()
    raw = (root / "index.json").read_bytes()
    index = json.loads(raw)
    config = index["config"]
    if (
        fingerprint(config) != index["signature"]
        or config["revision"] != REVISION
        or fingerprint(config["files"]) != MODEL_SHA
        or config["manifest"] != MANIFEST
        or config["text"] != TEXT_SHA
        or index["total_pages"] != 96549
    ):
        raise ValueError("Stale text index or wrong source")
    available, empty, visual = page_map(pages)
    if index["empty_pages"] != sorted(empty):
        raise ValueError("Empty page mismatch")
    names, blocks = [], []
    size = 0
    for name, record in sorted(index["shards"].items()):
        keys, data = read_shard(root, name, record, index["signature"])
        names.extend(keys)
        blocks.append(data)
        size += (root / "shards" / name).stat().st_size
    found = set(names)
    if (
        not blocks
        or len(found) != len(names)
        or not found <= available
        or (not partial and found != available)
    ):
        raise ValueError(f"Invalid vector coverage: {len(found)}/{len(available)}")
    vectors = torch.cat(blocks)
    validation = dict(
        complete=found == available,
        reports=723,
        pages=len(available) + len(empty),
        vectors=len(names),
        empty=len(empty),
        bytes=size,
        signature=index["signature"],
        visual=visual,
        page_order=fingerprint(names),
        shards=len(blocks),
        seconds=perf_counter() - start,
        checked=now(),
        script_sha256=digest(Path(__file__)),
    )
    if not partial:
        write_json(root / "validation.json", validation)
    return names, vectors, index, validation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=INDEX)
    parser.add_argument("--pages", type=Path, default=PAGES)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    print(json.dumps(load_index(args.index, args.pages, args.partial)[-1], indent=2))
