"""FinMRAGBench ColQwen2 vanilla retrieval. No labels, filters or reranker in scoring."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from build_colqwen2 import (ROOT, MODEL, OUT, RAW, WEIGHTS, corpus, digest, load_encoder,
                             log, now, publish, run_lock, write_json)

BENCH = ROOT / "references/FinMRAGBench/data_bench"
RUN = ROOT / "data/runs/colqwen2-vanilla"
TASKS = {
    "FV": ("explainable_fact_verification", 155),
    "NR": ("numerical_reasoning", 213),
    "TG": ("table_generation", 183),
    "CG": ("chart_generation", 182),
    "KR": ("knowledge_reasoning", 154),
}


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_questions():
    queries = {}
    for task, (name, expected) in TASKS.items():
        rows = json.loads((BENCH / f"{name}.json").read_bytes())["result"]
        if len(rows) != expected:
            raise ValueError(f"Unexpected number of {task} questions")
        for row in rows:
            key = f"{task}/{row['id']}"
            if key in queries or not row["question"].strip():
                raise ValueError(f"Duplicate or empty query: {key}")
            queries[key] = row["question"]
    return queries


def checked_index():
    index = json.loads((OUT / "index.json").read_bytes())
    config = index["config"]
    rows = corpus(RAW)
    if (index["signature"] != fingerprint(config) or config["weights"] != WEIGHTS
            or config["dim"] != 128 or config["dtype"] != "BF16"
            or {p.name: digest(p) for p in MODEL.glob("*.json")} != config["files"]):
        raise ValueError("Unexpected model or index version")
    if set(index["reports"]) != {Path(r["filename"]).stem for r in rows}:
        raise ValueError("Complete index required")
    return index, rows


@torch.inference_mode()
def encode(queries, index, run):
    """Use the same single-question forward pass as search_colqwen2.py."""
    import transformers

    inputs = dict(questions=fingerprint(queries), model=WEIGHTS, index=index["signature"],
                  batch=1, torch=str(torch.__version__), transformers=transformers.__version__)
    signature = fingerprint(inputs)
    path = run / "queries.safetensors"
    if path.exists():
        meta = json.loads((run / "encoding.json").read_bytes())
        if meta["inputs"] != inputs or digest(path) != meta["sha256"]:
            raise ValueError("Query cache mismatch, use a new --run directory")
        log(f"Reusing {len(queries)} verified query vectors")
        return meta
    start = perf_counter()
    if digest(MODEL / "model.safetensors") != WEIGHTS:
        raise ValueError("Model weight mismatch")
    processor, model = load_encoder(MODEL)
    log(f"Encoding {len(queries)} raw questions on {torch.cuda.get_device_name()}")
    vectors = {}
    for i, (key, text) in enumerate(queries.items(), 1):
        batch = processor.process_queries([text]).to("cuda")
        vec = model(**batch, use_cache=False).embeddings[0]
        vec = vec[batch["attention_mask"][0].bool()].cpu().contiguous()
        if (not len(vec) or vec.dtype != torch.bfloat16 or vec.shape[1] != 128
                or not torch.all((vec.float().norm(dim=1)-1).abs() < 0.02)):
            raise ValueError(f"Invalid query vector: {key}")
        vectors[key] = vec
        if i == 1 or i % 100 == 0:
            log(f"Encoded {i}/{len(queries)} in {perf_counter()-start:.1f}s")
    tmp = path.with_suffix(".partial")
    save_file(vectors, tmp, metadata={"signature": signature})
    meta = dict(inputs=inputs, sha256=digest(tmp), finished=now(), queries=len(vectors),
                tokens=sum(map(len, vectors.values())), seconds=perf_counter()-start,
                peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                device=torch.cuda.get_device_name())
    write_json(run / "encoding.json", meta)
    publish(tmp, path)
    log(f"Encoded {meta['queries']} queries, {meta['tokens']} tokens in {meta['seconds']:.1f}s")
    return meta


def pack_queries(vectors, device, token_budget=2048):
    """Group similar lengths. Zero query tokens contribute exactly zero to MaxSim."""
    order = sorted(range(len(vectors)), key=lambda i: len(vectors[i]))
    blocks = []
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and (end - start + 1) * len(vectors[order[end]]) <= token_budget:
            end += 1
        batch = [vectors[i] for i in order[start:end]]
        blocks.append(torch.nn.utils.rnn.pad_sequence(batch, batch_first=True).to(device).float())
        start = end
    inverse = torch.tensor(order, device=device).argsort()
    return blocks, inverse


def maxsim(packed, pages):
    """FP32 sum over query tokens of their best dot product with a token on each page."""
    blocks, inverse = packed
    flat_pages = pages.flatten(0, 1).T
    values = []
    for queries in blocks:
        sims = queries.flatten(0, 1) @ flat_pages
        best = sims.view(*queries.shape[:2], *pages.shape[:2]).amax(dim=3)
        values.append(best.sum(dim=1))
        del sims
    return torch.cat(values).index_select(0, inverse)


def load_report(row, record):
    from safetensors.torch import load
    key = Path(row["filename"]).stem
    blob = (OUT / "shards" / f"{key}.safetensors").read_bytes()
    if (hashlib.sha256(blob).hexdigest() != record["sha256"] or record["pdf_sha256"] != row["sha256"]
            or record["pages"] != row["pages"]):
        raise ValueError(f"Shard mismatch: {key}")
    tensors = load(blob)
    names = [f"{key}_{n}.jpg" for n in range(1, row["pages"] + 1)]
    if set(tensors) != set(names):
        raise ValueError(f"Wrong page IDs in {key}")
    # The fixed corpus was rendered to one shape. Never pad different page lengths.
    pages = torch.stack([tensors[name] for name in names])
    if pages.ndim != 3 or pages.dtype != torch.bfloat16 or pages.shape[2] != 128:
        raise ValueError(f"Unexpected ColQwen2 data in {key}")
    return pages


def scan_id(queries, meta):
    return fingerprint(dict(query_sha256=meta["sha256"], order=list(queries), score="maxsim-fp32-v1"))


@torch.inference_mode()
def scan(index, rows, queries, meta, run):
    from concurrent.futures import ThreadPoolExecutor
    import numpy as np

    started = perf_counter()
    score_dir = run / "scores"
    score_dir.mkdir(exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    with safe_open(run / "queries.safetensors", framework="pt", device="cpu") as f:
        if set(f.keys()) != queries.keys() or f.metadata()["signature"] != fingerprint(meta["inputs"]):
            raise ValueError("Mismatched query embeddings")
        vectors = [f.get_tensor(key) for key in queries]
    packed = pack_queries(vectors, "cuda")
    signature = scan_id(queries, meta)
    status = dict(started=now(), signature=signature, encoder=meta, queries=len(queries), c2f=False,
                  method="MaxSim FP32", device=torch.cuda.get_device_name(), page_batch=64,
                  script_sha256=digest(Path(__file__)), command=sys.argv)
    todo = []
    for row in rows:
        key = Path(row["filename"]).stem
        rec = index["reports"][key]
        path = score_dir / f"{key}.npy"
        receipt = path.with_suffix(".json")
        if receipt.exists() and path.exists():
            prev = json.loads(receipt.read_bytes())
            if (prev["signature"] == signature and prev["shard"] == rec["sha256"]
                    and prev["sha256"] == digest(path)):
                continue
        todo.append((row, rec, path))
    pending_pages = sum(row["pages"] for row, _, _ in todo)
    status["resumed_pages"] = 96549 - pending_pages
    log(f"{len(todo)} reports, {pending_pages} pages to score for all {len(queries)} questions")
    processed = 0
    if todo:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(load_report, *todo[0][:2])
            for pos, (row, rec, path) in enumerate(todo, 1):
                pages = future.result()
                if pos < len(todo):
                    future = pool.submit(load_report, *todo[pos][:2])
                chunks = [maxsim(packed, batch.to("cuda").float()) for batch in pages.split(64)]
                scores = torch.cat(chunks, dim=1).cpu().numpy()
                if scores.shape != (len(queries), row["pages"]) or not np.isfinite(scores).all():
                    raise ValueError(f"Invalid scores in {path}")
                tmp = path.with_suffix(".partial")
                with tmp.open("wb") as fp:
                    np.save(fp, scores, allow_pickle=False)
                publish(tmp, path)
                write_json(path.with_suffix(".json"), dict(signature=signature, shard=rec["sha256"],
                                                          sha256=digest(path)))
                processed += row["pages"]
                elapsed = perf_counter() - started
                remaining = (pending_pages - processed) * elapsed / processed
                if pos <= 3 or pos % 10 == 0 or pos == len(todo):
                    log(f"{processed}/{pending_pages} pages, {pos}/{len(todo)} reports, "
                        f"{processed/elapsed:.1f} pages/s, remaining {remaining/60:.1f} min")
                    write_json(run / "progress.json", dict(processed=processed, total=pending_pages,
                                                          seconds=elapsed, remaining=remaining, updated=now()))
    status.update(finished=now(), seconds=perf_counter()-started, pages=96549, reports=len(rows),
                  pairs=len(queries)*96549, peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
    if todo or not (run / "scan.json").exists():
        write_json(run / "scan.json", status)
    log(f"All {status['pairs']:,} query-page pairs scored, scan took {status['seconds']:.1f}s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--encode-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.run.mkdir(exist_ok=True, parents=True)
    with run_lock(args.run):
        index, rows = checked_index()
        queries = read_questions()
        meta = encode(queries, index, args.run)
        if args.encode_only:
            return
        gc.collect()
        torch.cuda.empty_cache()
        scan(index, rows, queries, meta, args.run)


if __name__ == "__main__":
    main()
