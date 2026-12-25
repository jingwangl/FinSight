"""Read verified model outputs without loading any benchmark labels."""
from pathlib import Path

import numpy as np

from build_colqwen2 import MANIFEST, OUT, ROOT, digest, publish
from run_colqwen2 import RUN as ORIGINAL, fingerprint
from score_visual_center import METHODS, read, valid_shard


def atomic_arrays(path, arrays):
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez(f, **arrays)
    publish(tmp, path)


def load_arrays(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def valid_part(path, signature):
    receipt = path.with_suffix(".json")
    if not path.is_file() or not receipt.is_file():
        return False
    try:
        info = read(receipt)
    except (ValueError, OSError):
        return False
    return (
        isinstance(info, dict) and info.get("signature") == signature and info.get("sha256") == digest(path)
    )


def input_identity(cfg, question_sha):
    txt = ROOT / cfg["text_cache"]
    meta = read(txt / "retrieval.json")
    scan = read(ORIGINAL / "scan.json")
    if (
        meta["depth"] != cfg["depth"]
        or cfg["depth"] != 200
        or cfg["top_k"] != 10
        or cfg["primary"] != "log.correlation"
        or cfg["rrf_k"] != 60
        or not meta["validation"]["complete"]
        or meta["validation"]["vectors"] != 96494
        or meta["filter"]
        or meta["rerank"]
        or meta["c2f"]
        or scan["c2f"]
        or scan["method"] != "MaxSim FP32"
        or scan["encoder"]["inputs"]["questions"] != meta["queries"]["inputs"]["questions"]
        or scan["encoder"]["inputs"]["index"] != meta["validation"]["visual"]
        or scan["encoder"]["inputs"]["questions"] != question_sha
    ):
        raise ValueError("Incompatible cached retrieval")
    for n in ("rankings.jsonl", "scores.npy", "order.json", "queries.safetensors"):
        if meta["files"][n] != digest(txt / n):
            raise ValueError("Text cache checksum: " + n)
    return dict(
        text=meta["files"],
        visual=scan["signature"],
        manifest=MANIFEST,
        visual_index=digest(OUT / "index.json"),
        text_index=meta["validation"]["signature"],
        questions=scan["encoder"]["inputs"]["questions"],
        script=digest(Path(__file__)),
        depth=cfg["depth"],
        numpy=np.__version__,
    )


def load_results(root, index, reports, settings, n):
    scan = read(root / "scan.json")
    settings = dict(settings, gpu=scan["settings"]["gpu"])
    if (
        scan["signature"] != fingerprint(settings)
        or scan["settings"] != settings
        or scan["methods"] != list(METHODS)
        or scan["saved_pages"] != 96549
        or scan["phase"] != "complete"
    ):
        raise ValueError("Missing or stale completed scan")
    names = []
    scores = np.empty((2, n, 96549), np.float32)
    worst = 0.0
    receipts = {}
    for row in reports:
        key = Path(row["filename"]).stem
        dest = root / "scores" / f"{key}.npz"
        shard = index["reports"][key]
        if not valid_shard(dest, scan["signature"], shard):
            raise ValueError(f"Missing or invalid score cache: {key}")
        original = ORIGINAL / "scores" / f"{key}.npy"
        prior = read(original.with_suffix(".json"))
        if (
            prior["signature"] != settings["source_scan"]
            or prior["shard"] != shard["sha256"]
            or digest(original) != prior["sha256"]
        ):
            raise ValueError(f"Baseline score cache changed: {key}")
        receipts[key] = read(dest.with_suffix(".json"))["sha256"]
        cols = slice(len(names), len(names) + row["pages"])
        with np.load(dest, allow_pickle=False) as part:
            block, center = part["scores"], part["page_mean"]
            if (
                block.shape != (4, n, row["pages"])
                or center.shape != (row["pages"], 128)
                or block.dtype != np.float32
                or center.dtype != np.float32
                or not np.isfinite(block).all()
                or not np.isfinite(center).all()
            ):
                raise ValueError(f"Invalid matrix: {key}")
            worst = max(worst, float(np.max(np.abs(block[0] - np.load(original, allow_pickle=False)))))
            # Full query only. Body-only scores are not used in this pipeline.
            scores[:, :, cols] = block[:2]
        names.extend(f"{key}_{p}.jpg" for p in range(1, row["pages"] + 1))
    if worst > 1e-4 or len(set(names)) != 96549:
        raise ValueError("Original scores or corpus IDs changed")
    return np.asarray(names), scores, dict(raw_max_abs_error=worst, shards=fingerprint(receipts))
