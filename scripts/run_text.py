"""Whole-page text retrieval and equal-weight RRF with the frozen visual top 200."""
import argparse
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from build_colqwen2 import ROOT, digest, log, now, publish, run_lock, write_json
from build_text import INDEX, MODEL, batches, check_vectors, encode, encoder, settings, tokenizer
from check_text import load_index
from prepare_pages import PAGES, fingerprint
from run_colqwen2 import RUN as VISUAL, TASKS, read_questions, scan_id

RUN = ROOT / "data/runs/qwen3-embedding-0.6b-rrf"
# Compatibility for the published baseline, whose original receipt predates top200_sha256.
PUBLISHED_VISUAL_SHA = "53163e242fc8af7ab9b59c7f57802a59fd8d931c2cbc51f5a10bfd4e28a626ae"
INSTRUCTION = "Given a financial question, retrieve annual report pages containing evidence to answer it."
DEPTH, CONSTANT = 200, 60


def rrf(visual, text):
    scores = {}
    for ranking in (visual, text):
        candidates = ranking[:DEPTH]
        if len(set(candidates)) != len(candidates):
            raise ValueError("Duplicate candidate in RRF input")
        for rank, page in enumerate(candidates, 1):
            scores[page] = scores.get(page, 0.0) + 1.0 / (CONSTANT + rank)
    pages = sorted(scores, key=lambda p: (-scores[p], p))
    return dict(pages=pages, scores=[scores[p] for p in pages])


def visual_checksum():
    summary = json.loads((VISUAL / "summary.json").read_bytes())
    return summary.get("top200_sha256", PUBLISHED_VISUAL_SHA)


def visual_rankings(queries, signature, universe):
    path = VISUAL / "top200.jsonl"
    scan = json.loads((VISUAL / "scan.json").read_bytes())
    meta = scan["encoder"]
    if (
        digest(path) != visual_checksum()
        or scan["c2f"]
        or scan["pages"] != len(universe)
        or meta["inputs"]["index"] != signature
        or scan["signature"] != scan_id(queries, meta)
        or meta["inputs"]["questions"] != fingerprint(queries)
    ):
        raise ValueError("Expected the frozen vanilla ColQwen2 FP32 run on the same inputs")
    rankings = {}
    for line in path.read_bytes().splitlines():
        record = json.loads(line)
        key = f"{record['task']}/{record['id']}"
        pages, scores = record["pages"], record["scores"]
        if (
            key in rankings
            or len(pages) != DEPTH
            or len(set(pages)) != DEPTH
            or not set(pages) <= universe
            or len(scores) != DEPTH
            or not all(map(math.isfinite, scores))
            or scores != sorted(scores, reverse=True)
        ):
            raise ValueError(f"Invalid visual candidates: {key}")
        rankings[key] = dict(pages=pages, scores=scores)
    if rankings.keys() != queries.keys():
        raise ValueError("Question mismatch")
    return rankings


def query_vectors(folder, queries, run, config):
    path = run / "queries.safetensors"
    receipt = run / "encoding.json"
    inputs = dict(
        questions=fingerprint(queries),
        model=fingerprint(config),
        instruction=INSTRUCTION,
        batch_by_task=True,
        template="Instruct: {instruction}\nQuery:{question}",
        encoder_sha256=digest(ROOT / "scripts/build_text.py"),
    )
    if path.exists():
        meta = json.loads(receipt.read_bytes())
        if meta["inputs"] != inputs or meta["sha256"] != digest(path):
            raise ValueError("Query settings or cache changed, choose a new --run directory")
        vectors = load_file(str(path))
        if vectors.keys() != queries.keys():
            raise ValueError("Wrong query IDs")
    else:
        tick = perf_counter()
        tok, model = tokenizer(folder), encoder(folder)
        torch.cuda.synchronize()
        loading = perf_counter() - tick
        vectors, seconds = {}, {}
        for task in TASKS:
            tick = perf_counter()
            keys = [key for key in queries if key.startswith(task + "/")]
            prompts = [inputs["template"].format(instruction=INSTRUCTION, question=queries[k]) for k in keys]
            tokens = tok(prompts, padding=False, truncation=False)["input_ids"]
            items = {k: np.asarray(t, dtype=np.int32) for k, t in zip(keys, tokens, strict=True)}
            for group in batches(items):
                block = encode(model, tok, items, group)
                vectors.update({k: v.clone() for k, v in zip(group, block, strict=True)})
            seconds[task] = perf_counter() - tick
        tmp = path.with_suffix(".partial")
        save_file(vectors, tmp, metadata={"inputs": fingerprint(inputs)})
        meta = dict(
            inputs=inputs,
            sha256=digest(tmp),
            loading_seconds=loading,
            task_seconds=seconds,
            peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
            finished=now(),
            command=sys.argv,
            script_sha256=digest(Path(__file__)),
        )
        write_json(receipt, meta)
        publish(tmp, path)
    vectors = torch.stack([vectors[k] for k in queries])
    check_vectors(vectors, len(queries))
    return vectors, meta


def retrieve(args):
    start = perf_counter()
    queries = read_questions()
    config = settings(args.model)
    q, meta = query_vectors(args.model, queries, args.run, config)
    log(f"Ready: {len(queries)} queries")
    if args.encode_only:
        return
    names, documents, index, validation = load_index(args.index, args.pages)
    if index["config"] != config:
        raise ValueError("Text encoder differs from the page index")
    visual = visual_rankings(queries, validation["visual"], set(names) | set(index["empty_pages"]))
    # Exhaustive FP32 inner products over all nonempty pages. No labels or metadata filters.
    tick = perf_counter()
    scores = (q @ documents.T).numpy()
    dot_seconds = perf_counter() - tick
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite text scores")
    with (args.run / "scores.partial").open("wb") as f:
        np.save(f, scores, allow_pickle=False)
    publish(args.run / "scores.partial", args.run / "scores.npy")
    write_json(args.run / "order.json", dict(queries=list(queries), pages=names))
    alphabetical = np.argsort(names)
    ranking_seconds = fusion_seconds = 0.0
    ties = {"text_10": 0, "text_200": 0, "rrf_10": 0}
    tmp = args.run / "rankings.partial"
    with tmp.open("w", encoding="utf-8") as out:
        for key, values in zip(queries, scores, strict=True):
            tick = perf_counter()
            order = alphabetical[np.argsort(-values[alphabetical], kind="stable")]
            first = order[:DEPTH]
            text = dict(pages=[names[i] for i in first], scores=values[first].tolist())
            ranking_seconds += perf_counter() - tick
            tick = perf_counter()
            fused = rrf(visual[key]["pages"], text["pages"])
            fusion_seconds += perf_counter() - tick
            for k in (10, DEPTH):
                ties[f"text_{k}"] += int(values[order[k - 1]] == values[order[k]])
            ties["rrf_10"] += int(fused["scores"][9] == fused["scores"][10])
            task, qid = key.split("/")
            row = dict(task=task, id=int(qid), visual=visual[key], text=text, rrf=fused)
            out.write(json.dumps(row, allow_nan=False) + "\n")
    publish(tmp, args.run / "rankings.jsonl")
    files = {
        n: digest(args.run / n) for n in ["queries.safetensors", "scores.npy", "order.json", "rankings.jsonl"]
    }
    record = dict(
        command=sys.argv,
        script_sha256=digest(Path(__file__)),
        queries=meta,
        files=files,
        visual_sha256=visual_checksum(),
        validation=validation,
        index_sha256=digest(args.index / "index.json"),
        weights=[1, 1],
        constant=CONSTANT,
        depth=DEPTH,
        c2f=False,
        filter=False,
        rerank=False,
        score="normalized FP32 inner product, CPU",
        threads=torch.get_num_threads(),
        ties=ties,
        pairs=scores.size,
        dot_seconds=dot_seconds,
        ranking_seconds=ranking_seconds,
        fusion_seconds=fusion_seconds,
        seconds=perf_counter() - start,
        finished=now(),
    )
    write_json(args.run / "retrieval.json", record)
    log(f"Scored {scores.size:,} question-page pairs, saved {len(queries)} rankings")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--pages", type=Path, default=PAGES)
    parser.add_argument("--index", type=Path, default=INDEX)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--encode-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.run.mkdir(parents=True, exist_ok=True)
    with run_lock(args.run):
        retrieve(args)
