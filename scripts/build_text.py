"""Build a resumable whole-page Qwen3-Embedding index over FinMRAGBench."""
import argparse
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
import torch
import transformers
from transformers import AutoModel, AutoTokenizer

from build_colqwen2 import (MANIFEST, ROOT, digest, log, now, publish, report_progress,
                            run_lock, write_json)
from prepare_pages import PAGES, TEXT_SHA, fingerprint, iter_reports

MODEL = ROOT / "models/Qwen3-Embedding-0.6B"
INDEX = ROOT / "data/indexes/qwen3-embedding-0.6b-page"
REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
MODEL_SHA = "077cd87b036194351fc979c8d363b7f1ce8f575fcc9d51337f42d306d00a8cbb"
MAX_BATCH, BUDGET, SHARD_BATCHES = 16, 8192, 96
DIM = 1024


def settings(folder):
    files = {name: digest(folder / name) for name in
             ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
              "vocab.json", "merges.txt")}
    if fingerprint(files) != MODEL_SHA:
        raise ValueError("Unexpected Qwen3-Embedding-0.6B model or tokenizer")
    return dict(model="Qwen/Qwen3-Embedding-0.6B", revision=REVISION, files=files,
                torch=str(torch.__version__), transformers=transformers.__version__,
                device=torch.cuda.get_device_name(), attention="sdpa", dtype="BF16",
                pooling="last token, L2 FP32", dim=DIM, padding="left",
                batch=MAX_BATCH, padded_tokens=BUDGET, shard_batches=SHARD_BATCHES,
                order="length desc, ID asc", text=TEXT_SHA, manifest=MANIFEST, format=1)


def tokenizer(folder):
    return AutoTokenizer.from_pretrained(folder, local_files_only=True, padding_side="left")


def encoder(folder):
    model, info = AutoModel.from_pretrained(folder, local_files_only=True, dtype=torch.bfloat16,
                                           attn_implementation="sdpa", output_loading_info=True)
    if any(info.values()):
        raise RuntimeError(info)
    return model.eval().to("cuda")


def page_tokens(folder, tok):
    items, empty = {}, []
    for report, pages in iter_reports(folder):
        # Keep compact arrays rather than millions of Python integers in memory.
        encoded = tok.backend_tokenizer.encode_batch_fast(pages)
        for i, (text, tokens) in enumerate(zip(pages, encoded, strict=True), 1):
            key = f"{report}_{i}.jpg"
            if not text:
                empty.append(key)
            else:
                items[key] = np.asarray(tokens.ids, dtype=np.int32)
    if (len(items), len(empty), sum(map(len, items.values()))) != (96494, 55, 84918612):
        raise ValueError("Unexpected page counts or tokenizer output")
    return items, sorted(empty)


def batches(items):
    keys = sorted(items, key=lambda k: (-len(items[k]), k))
    start = 0
    while start < len(keys):
        n = len(items[keys[start]])
        if not 0 < n <= BUDGET:
            raise ValueError(f"Invalid length for {keys[start]}: {n}. No truncation allowed.")
        size = min(MAX_BATCH, BUDGET // n)
        yield keys[start:start+size]
        start += size


def check_vectors(vectors, count):
    if (vectors.shape != (count, DIM) or vectors.dtype != torch.float32
            or not torch.all((vectors.norm(dim=1) - 1).abs() < 1e-5)):
        raise ValueError("Unexpected, nonfinite or unnormalized text vectors")


@torch.inference_mode()
def encode(model, tok, items, keys):
    ids = [items[k].tolist() for k in keys]
    batch = tok.pad({"input_ids": ids}, padding=True, return_tensors="pt")
    if not batch["attention_mask"][:, -1].all():
        raise ValueError("Left padding required for last-token pooling")
    out = model(**batch.to("cuda"), use_cache=False).last_hidden_state[:, -1, :]
    vectors = torch.nn.functional.normalize(out.float(), dim=1).cpu()
    check_vectors(vectors, len(keys))
    return vectors


def read_shard(root, name, record, signature):
    path = root / "shards" / name
    if digest(path) != record["sha256"]:
        raise ValueError(f"Corrupt shard: {name}")
    with safe_open(str(path), framework="pt", device="cpu") as data:
        if data.metadata()["signature"] != signature:
            raise ValueError(f"Stale shard: {name}")
        keys = json.loads(data.metadata()["pages"])
        if fingerprint(keys) != record["order"] or len(keys) != record["pages"]:
            raise ValueError(f"Invalid page order: {name}")
        vectors = data.get_tensor("embeddings")
    check_vectors(vectors, len(keys))
    return keys, vectors


def build(args, state):
    root = args.out
    config = settings(args.model)
    signature = fingerprint(config)
    catalogue = root / "index.json"
    index = dict(config=config, signature=signature, shards={})
    if catalogue.exists():
        index = json.loads(catalogue.read_bytes())
        if index["signature"] != signature or index["config"] != config:
            raise ValueError("Index settings changed. Use another --out directory.")
    state.update(phase="tokenizing", signature=signature, device=config["device"])
    report_progress(root, state)
    tok = tokenizer(args.model)
    start = perf_counter()
    items, empty = page_tokens(args.pages, tok)
    plan = list(batches(items))
    index.update(empty_pages=empty, total_pages=len(items)+len(empty), tokens=sum(map(len, items.values())),
                 batches=len(plan))
    state.update(tokenization_seconds=perf_counter()-start, total_vectors=len(items), saved_vectors=0)
    entries = index["shards"]
    todo = []
    for pos in range(0, len(plan), SHARD_BATCHES):
        name = f"{pos//SHARD_BATCHES:04d}.safetensors"
        groups = plan[pos:pos+SHARD_BATCHES]
        keys = [key for group in groups for key in group]
        if name in entries:
            existing, _ = read_shard(root, name, entries[name], signature)
            if existing != keys:
                raise ValueError(f"Inconsistent ordering in {name}")
            state["saved_vectors"] += len(keys)
        else:
            todo.append((name, keys, groups))
    if len(todo)+len(entries) != (len(plan)+SHARD_BATCHES-1)//SHARD_BATCHES:
        raise ValueError("Unexpected extra shard")
    state["resumed_vectors"] = state["saved_vectors"]
    log(f"Verified {len(entries)} shards | {len(todo)} pending | {len(items)} nonempty pages")
    if not todo:
        return "complete"
    write_json(catalogue, index)
    state.update(phase="loading")
    report_progress(root, state)
    model = encoder(args.model)
    torch.cuda.synchronize()
    started = perf_counter()
    for name, keys, groups in todo:
        if (root / "STOP").exists():
            return "stopped"
        tick = perf_counter()
        vectors = torch.cat([encode(model, tok, items, group) for group in groups])
        path = root / "shards" / name
        tmp = path.with_suffix(".partial")
        save_file({"embeddings": vectors}, tmp, metadata={"signature": signature, "pages": json.dumps(keys)})
        publish(tmp, path)
        entries[name] = dict(sha256=digest(path), pages=len(keys), order=fingerprint(keys),
                             bytes=path.stat().st_size, seconds=perf_counter()-tick)
        write_json(catalogue, index)
        state["saved_vectors"] += len(keys)
        done = state["saved_vectors"]
        elapsed = perf_counter()-started
        rate = (done-state["resumed_vectors"])/elapsed
        # The longest pages are processed first. Use batches rather than pages for ETA.
        remaining = (len(plan)-len(entries)*SHARD_BATCHES)
        eta = datetime.now().astimezone() + timedelta(seconds=max(0, remaining)*elapsed /
                                                     ((len(entries)-state["initial_shards"])*SHARD_BATCHES))
        state.update(phase="encoding", updated=now(), pages_per_sec=round(rate, 2),
                     eta=eta.isoformat(timespec="seconds"), peak_gib=torch.cuda.max_memory_allocated()/2**30,
                     encoding_seconds=elapsed)
        report_progress(root, state)
        log(f"{name} | {done}/{len(items)} | {rate:.2f} pages/s | ETA {state['eta']}")
    return "complete"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--pages", type=Path, default=PAGES)
    parser.add_argument("--out", type=Path, default=INDEX)
    args = parser.parse_args()
    (args.out / "shards").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    with run_lock(args.out):
        if (args.out / "STOP").exists():
            parser.error("Remove STOP before resuming")
        start = perf_counter()
        path = args.out / "index.json"
        initial = len(json.loads(path.read_bytes())["shards"]) if path.exists() else 0
        state = dict(phase="starting", started=now(), pid=os.getpid(), command=sys.argv,
                     script_sha256=digest(Path(__file__)), initial_shards=initial, python=sys.version.split()[0])
        try:
            state["phase"] = build(args, state)
            if state["phase"] == "complete" and state["saved_vectors"] != 96494:
                raise ValueError("Index is incomplete")
        except BaseException as exc:
            state.update(phase="error", error=repr(exc))
            raise
        finally:
            state.update(updated=now(), seconds=perf_counter()-start)
            report_progress(args.out, state)
            with (args.out / "history.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(state)+"\n")
            log(f"{state['phase']} after {state['seconds']:.1f}s")


if __name__ == "__main__":
    main()
