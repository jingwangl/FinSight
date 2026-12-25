"""Check index integrity without loading the ColQwen2 model or allocating GPU memory."""
import argparse
import hashlib
import json
from pathlib import Path

from build_colqwen2 import MANIFEST, OUT, RAW, WEIGHTS, corpus, digest


def validate(root, rows, partial=False):
    import torch
    from safetensors import safe_open

    torch.set_num_threads(2)
    # Take one snapshot. The writer publishes only completed shards to index.json.
    index = json.loads((root / "index.json").read_bytes())
    config = index["config"]
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    if (
        index["signature"] != signature
        or config["weights"] != WEIGHTS
        or config["manifest"] != MANIFEST
        or config["dtype"] != "BF16"
        or config["dim"] != 128
        or config["page_base"] != 1
    ):
        raise ValueError("Invalid index configuration")
    expected = {Path(r["filename"]).stem: r for r in rows}
    records = index["reports"]
    missing = expected.keys() - records.keys()
    extra = records.keys() - expected.keys()
    if extra or (missing and not partial) or not records:
        raise ValueError(
            f"Incomplete or invalid index: {len(records)} present, "
            f"{len(missing)} missing, {len(extra)} unknown reports"
        )
    pages = tokens = nbytes = 0
    for key, record in records.items():
        source = expected[key]
        path = root / "shards" / f"{key}.safetensors"
        if (
            record["file"] != path.relative_to(root).as_posix()
            or source["pages"] != record["pages"]
            or source["sha256"] != record["pdf_sha256"]
            or path.stat().st_size != record["bytes"]
            or digest(path) != record["sha256"]
        ):
            raise ValueError(f"Manifest or checksum mismatch: {key}")
        with safe_open(path, framework="pt", device="cpu") as f:
            meta = f.metadata()
            if meta != {"signature": signature, "pdf": source["sha256"], "weights": WEIGHTS}:
                raise ValueError(f"Unexpected shard metadata: {key}")
            names = [f"{key}_{p}.jpg" for p in range(1, source["pages"] + 1)]
            if set(f.keys()) != set(names):
                raise ValueError(f"Incorrect page mapping: {key}")
            report_tokens = 0
            for name in names:
                vec = f.get_tensor(name)
                if (
                    vec.ndim != 2
                    or not len(vec)
                    or vec.shape[1] != 128
                    or vec.dtype != torch.bfloat16
                    or not torch.all((vec.float().norm(dim=-1) - 1).abs() < 0.02)
                ):
                    raise ValueError(f"Invalid vector: {name}")
                report_tokens += len(vec)
            if report_tokens != record["tokens"]:
                raise ValueError(f"Incorrect vector count: {key}")
            tokens += report_tokens
        nbytes += record["bytes"]
        pages += source["pages"]
    return dict(
        complete=not missing,
        reports=len(records),
        pages=pages,
        vectors=tokens,
        bytes=nbytes,
        signature=signature,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--partial", action="store_true", help="Validate only the reports committed so far")
    args = parser.parse_args()
    print(json.dumps(validate(args.out, corpus(args.raw), args.partial), indent=2))
