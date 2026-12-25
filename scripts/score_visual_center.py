"""Full-corpus visual-only 2x2 control: query-token selection and page centering."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from safetensors import safe_open

from build_colqwen2 import MANIFEST, MODEL, OUT, ROOT, digest, log, now, publish, run_lock, write_json
from run_colqwen2 import RUN as ORIGINAL, checked_index, fingerprint, load_report, pack_queries
from run_colqwen2 import read_questions, scan_id

RUN = ROOT / "data/runs/colqwen2-center-only-v1"
METHODS = ("original", "center", "body", "body_center")
PAGE_BATCH = 64
TOKEN_BUDGET = 2048


def read(path):
    return json.loads(path.read_bytes())


def inputs():
    index, rows = checked_index()
    questions = read_questions()
    meta = read(ORIGINAL / "encoding.json")
    scan = read(ORIGINAL / "scan.json")
    qpath = ORIGINAL / "queries.safetensors"
    if (index["config"]["manifest"] != MANIFEST or meta != scan["encoder"]
            or meta["sha256"] != digest(qpath) or meta["inputs"]["questions"] != fingerprint(questions)
            or meta["inputs"]["index"] != index["signature"] or scan["c2f"]
            or scan["method"] != "MaxSim FP32" or scan["page_batch"] != PAGE_BATCH
            or scan["signature"] != scan_id(questions, meta) or scan["pairs"] != len(questions)*96549):
        raise ValueError("Baseline and visual inputs do not match")
    with safe_open(str(qpath), framework="pt", device="cpu") as f:
        if set(f.keys()) != questions.keys() or f.metadata()["signature"] != fingerprint(meta["inputs"]):
            raise ValueError("Inconsistent query embeddings")
        vectors = [f.get_tensor(k) for k in questions]
    if any(len(q) <= 12 or q.shape[1] != 128 or q.dtype != torch.bfloat16 or
           not torch.all((q.float().norm(dim=1)-1).abs() < .02) for q in vectors):
        raise ValueError("Invalid query length, shape or norm")
    settings = dict(model=index["config"]["model"], weights=index["config"]["weights"],
                    index=digest(OUT/"index.json"), manifest=MANIFEST, queries=meta["sha256"],
                    question_sha=meta["inputs"]["questions"], source_scan=scan["signature"],
                    page_batch=PAGE_BATCH, token_budget=TOKEN_BUDGET, dtype="FP32",
                    version=digest(Path(__file__)), helpers=digest(ROOT/"scripts/run_colqwen2.py"),
                    torch=str(torch.__version__), numpy=np.__version__)
    return index, rows, questions, vectors, settings


def check_format(questions, vectors):
    # Body-only arms are secondary. Do not re-encode: mask positions in the original embeddings.
    from transformers import ColQwen2Processor

    processor = ColQwen2Processor.from_pretrained(MODEL, local_files_only=True, use_fast=True)
    for (k, text), q in zip(questions.items(), vectors, strict=True):
        ids = processor.process_queries([text]).input_ids[0].tolist()
        tokens = processor.tokenizer.convert_ids_to_tokens(ids)
        if len(ids) != len(q) or tokens[:2] != ["Query", ":"] or tokens[-10:] != ["<|endoftext|>"]*10:
            raise ValueError(f"Unexpected query layout: {k}")


def pack(vectors, device):
    blocks, inverse = pack_queries(vectors, device, TOKEN_BUDGET)
    result = []
    for block in blocks:
        lengths = block.ne(0).any(dim=2).sum(dim=1)
        pos = torch.arange(block.shape[1], device=device)
        body = (pos >= 2) & (pos < lengths[:, None]-10)
        result.append((block, body.unsqueeze(-1)))
    return result, inverse


def score_batch(packed, pages):
    """Compute all arms from a single dot-product tensor. Padding vectors are zero."""
    blocks, inverse = packed
    flat = pages.flatten(0, 1).T
    results = []
    for q, body in blocks:
        sim = (q.flatten(0, 1) @ flat).view(*q.shape[:2], *pages.shape[:2])
        best = sim.amax(dim=3)
        centered = best - sim.mean(dim=3)
        del sim
        results.append(torch.stack([best.sum(1), centered.sum(1),
                                    (best*body).sum(1), (centered*body).sum(1)]))
    return torch.cat(results, dim=1).index_select(1, inverse)


def valid_shard(path, signature, record):
    receipt = path.with_suffix(".json")
    if not path.exists() or not receipt.exists():
        return False
    meta = read(receipt)
    return (meta["signature"] == signature and meta["source"] == record["sha256"]
            and meta["sha256"] == digest(path))


@torch.inference_mode()
def score_all(root):
    started = perf_counter()
    index, rows, questions, vectors, settings = inputs()
    check_format(questions, vectors)
    settings["gpu"] = torch.cuda.get_device_name()
    signature = fingerprint(settings)
    path = root / "scores"
    path.mkdir(exist_ok=True)
    todo = []
    for row in rows:
        key = Path(row["filename"]).stem
        dest = path / f"{key}.npz"
        record = index["reports"][key]
        if not valid_shard(dest, signature, record):
            todo.append((row, record, dest))
    total = sum(row["pages"] for row, _, _ in todo)
    state = dict(start=now(), command=sys.argv, settings=settings, signature=signature,
                 methods=METHODS, phase="running", reused_pages=96549-total, saved_pages=96549-total)
    write_json(root/"progress.json", state)
    log(f"{len(questions)} queries, {len(todo)} reports left, {total:,} pages")
    if not total:
        if (root/"scan.json").is_file() and read(root/"scan.json")["signature"] == signature:
            state.update(phase="complete", finished=now())
            write_json(root/"progress.json", state)
            return
    torch.cuda.reset_peak_memory_stats()
    packed = pack(vectors, "cuda")
    tick = perf_counter()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(load_report, *todo[0][:2]) if todo else None
        for i, (row, record, dest) in enumerate(todo):
            pages = pending.result()
            if i+1 < len(todo):
                pending = pool.submit(load_report, *todo[i+1][:2])
            if pages.shape[1:] != (747, 128):
                raise ValueError(f"Unexpected page dimensions: {dest.stem}")
            chunks = [score_batch(packed, block.cuda().float()) for block in pages.split(PAGE_BATCH)]
            scores = torch.cat(chunks, dim=2).cpu().numpy()
            if scores.shape != (4, len(questions), row["pages"]) or not np.isfinite(scores).all():
                raise ValueError(f"Invalid scores: {dest.stem}")
            # Save one page mean for an independent check via the original score matrix.
            means = torch.cat([block.float().mean(1) for block in pages.split(PAGE_BATCH)]).numpy()
            tmp = dest.with_suffix(".partial")
            with tmp.open("wb") as f:
                np.savez(f, scores=scores, page_mean=means)
            publish(tmp, dest)
            write_json(dest.with_suffix(".json"), dict(signature=signature, source=record["sha256"],
                                                       sha256=digest(dest), pages=row["pages"]))
            state["saved_pages"] += row["pages"]
            if i == 0 or (i+1)%25 == 0 or i+1 == len(todo):
                elapsed = perf_counter()-tick
                done = state["saved_pages"]-state["reused_pages"]
                remaining = (total-done)*elapsed/done
                state.update(updated=now(), remaining_seconds=remaining)
                write_json(root/"progress.json", state)
                log(f"{i+1}/{len(todo)} reports | {state['saved_pages']}/96549 pages | {remaining/60:.1f} min left")
            if (root/"STOP").exists() and i+1 < len(todo):
                state.update(phase="stopped", finished=now())
                write_json(root/"progress.json", state)
                return
    state.update(phase="complete", finished=now(), elapsed=perf_counter()-started,
                 scan_seconds=perf_counter()-tick, peak_gib=torch.cuda.max_memory_allocated()/2**30)
    write_json(root/"scan.json", state)
    write_json(root/"progress.json", state)
    log(f"Completed {state['saved_pages']} pages in {state['elapsed']:.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.run.mkdir(parents=True, exist_ok=True)
    with run_lock(args.run):
        if (args.run/"STOP").exists():
            parser.error("Remove STOP before resuming")
        try:
            score_all(args.run)
        except Exception as exc:
            with (args.run/"failures.jsonl").open("a", encoding="utf8") as f:
                f.write(json.dumps(dict(at=now(), error=repr(exc), command=sys.argv))+"\n")
            raise
