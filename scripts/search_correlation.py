"""Search one free-form question locally using ColQwen2 correlation correction and Qwen3 text."""
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from build_colqwen2 import MODEL, ROOT, WEIGHTS, digest, load_encoder, now
from build_text import INDEX, MODEL as TEXT_MODEL, encode, encoder, read_shard, settings, tokenizer
from correlation_retrieval import CONFIG, explain, ranked, retrieve
from run_colqwen2 import checked_index, fingerprint, load_report
from run_text import INSTRUCTION
from score_visual_center import PAGE_BATCH, pack, read, score_batch


def image_scores(question):
    index, reports = checked_index()
    if digest(MODEL / "model.safetensors") != WEIGHTS:
        raise ValueError("Unexpected ColQwen2 weights")
    processor, model = load_encoder(MODEL)
    batch = processor.process_queries([question]).to("cuda")
    q = model(**batch, use_cache=False).embeddings[0][batch["attention_mask"][0].bool()]
    if q.shape[1] != 128 or not torch.all((q.float().norm(dim=1) - 1).abs() < 0.02):
        raise ValueError("Invalid visual embeddings")
    del model
    packed = pack([q], "cuda")
    names, values = [], []
    for number, row in enumerate(reports, 1):
        report = Path(row["filename"]).stem
        pages = load_report(row, index["reports"][report])
        names.extend(f"{report}_{p}.jpg" for p in range(1, len(pages) + 1))
        # Keep all query tokens for both endpoints. No text-based pruning.
        for block in pages.split(PAGE_BATCH):
            values.append(score_batch(packed, block.cuda().float())[:2, 0].cpu().numpy())
        if number == 1 or number % 100 == 0 or number == len(reports):
            print(f"Visual scan: {number}/{len(reports)} reports", file=sys.stderr, flush=True)
    if len(set(names)) != 96549:
        raise ValueError("Incomplete image catalog")
    return np.array(names), np.concatenate(values, axis=1), index["signature"]


def text_scores(question, names, lexical, depth):
    index = read(INDEX / "index.json")
    if index["config"] != settings(TEXT_MODEL) or index["signature"] != fingerprint(index["config"]):
        raise ValueError("Incorrect embedding model or page index")
    tok = tokenizer(TEXT_MODEL)
    prompt = f"Instruct: {INSTRUCTION}\nQuery:{question}"
    ids = np.array(tok(prompt, truncation=False)["input_ids"], dtype=np.int32)
    query = encode(encoder(TEXT_MODEL), tok, {0: ids}, [0])[0]
    pages, values = [], []
    for name, entry in sorted(index["shards"].items()):
        keys, docs = read_shard(INDEX, name, entry, index["signature"])
        pages.extend(keys)
        values.append((docs @ query).numpy())
    empty = set(index["empty_pages"])
    if (
        len(pages) != 96494
        or len(set(pages)) != len(pages)
        or len(empty) != 55
        or set(pages) | empty != set(names)
    ):
        raise ValueError("Text/image page mismatch")
    lookup = {name: i for i, name in enumerate(names)}
    cols = np.asarray([lookup[p] for p in pages])
    scores = np.concatenate(values)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite text scores")
    head, top = ranked(scores, lexical[cols], depth)
    return (cols[head], top), index["signature"]


@torch.inference_mode()
def search(question, cfg):
    if not question.strip():
        raise ValueError("An original question is required")
    start = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    names, (raw, centered), visual_sig = image_scores(question)
    lexical = np.argsort(np.argsort(names))
    visual_done = perf_counter()
    text, text_sig = text_scores(question, names, lexical, cfg["depth"])
    text_done = perf_counter()
    rho, strength, rankings = retrieve(raw, centered, text, lexical, cfg)
    return dict(
        question=question,
        method=cfg["primary"],
        rho=rho,
        strength=strength,
        visual_pages=len(names),
        text_pages=96494,
        depth=cfg["depth"],
        visual_index=visual_sig,
        text_index=text_sig,
        top=explain(names, rankings, cfg),
        image_seconds=visual_done - start,
        text_seconds=text_done - visual_done,
        total_seconds=perf_counter() - start,
        peak_gpu_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
        device=torch.cuda.get_device_name(),
        finished=now(),
        config=fingerprint(cfg),
        script=digest(Path(__file__)),
        retriever=digest(ROOT / "scripts/correlation_retrieval.py"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--save", type=Path, help="Optional new JSON output path")
    args = parser.parse_args()
    if args.save and args.save.exists():
        parser.error("--save requires a new path")
    torch.set_num_threads(4)
    result = search(args.question, read(args.config))
    doc = json.dumps(result, indent=2, allow_nan=False)
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        with args.save.open("x", encoding="utf8") as f:
            f.write(doc + "\n")
    print(doc)
