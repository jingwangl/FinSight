"""Sensitivity check: one text query per forward pass, identical frozen calibrated image head."""
import argparse
from contextlib import redirect_stderr
import gzip
import io
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from build_colqwen2 import ROOT, digest, log, now, publish, run_lock, write_json
from build_text import MODEL, INDEX, encode, encoder, read_shard, settings, tokenizer
from correlation_retrieval import CONFIG, merge, ranked
from evaluate_colqwen2 import labels, official_scorer, score_task, PAPER
from score_visual_center import read
from run_colqwen2 import TASKS, fingerprint, read_questions
from benchmark_stats import windows, paired
from run_text import INSTRUCTION


@torch.inference_mode()
def predict(root, cfg, questions):
    receipt = read(root / "retrieval.json")
    reference = root / "predictions.jsonl"
    index = read(INDEX / "index.json")
    if (
        digest(reference) != receipt["predictions"]
        or receipt["inputs"]["config"] != cfg
        or fingerprint(questions) != receipt["inputs"]["indexes"]["questions"]
        or index["config"] != settings(MODEL)
        or fingerprint(index["config"]) != index["signature"]
        or index["signature"] != receipt["inputs"]["indexes"]["text_index"]
    ):
        raise ValueError("Prior predictions, model or corpus differ")
    docs, names = [], []
    for name, entry in sorted(index["shards"].items()):
        pages, data = read_shard(INDEX, name, entry, index["signature"])
        names.extend(pages)
        docs.append(data)
    if len(set(names)) != len(names) or len(names) != 96494:
        raise ValueError("Duplicate or missing text page")
    # Image-only pages remain eligible in the union even without a text vote.
    catalog = np.asarray(sorted(names + index["empty_pages"]))
    lookup = {p: i for i, p in enumerate(catalog)}
    if len(catalog) != 96549 or len(lookup) != len(catalog):
        raise ValueError("Invalid corpus")
    cols = np.array([lookup[p] for p in names])
    lexical = np.arange(len(catalog))
    torch.cuda.reset_peak_memory_stats()
    model, tok = encoder(MODEL), tokenizer(MODEL)
    path = root / "single_text.jsonl.gz"
    tmp = root / "single_text.partial"
    with reference.open(encoding="utf8") as source, gzip.open(
        tmp, "wt", encoding="utf8", compresslevel=1
    ) as f:
        for i, ((key, question), line) in enumerate(zip(questions.items(), source, strict=True), 1):
            prior = json.loads(line)
            if key != f"{prior['task']}/{prior['id']}":
                raise ValueError("Query misalignment")
            prompt = f"Instruct: {INSTRUCTION}\nQuery:{question}"
            ids = np.asarray(tok(prompt, truncation=False)["input_ids"], np.int32)
            q = encode(model, tok, {0: ids}, [0])[0]
            values = torch.cat([shard @ q for shard in docs]).numpy()
            if not np.isfinite(values).all():
                raise ValueError("Non-finite scores")
            h, s = ranked(values, cols, cfg["depth"])
            v = np.array([lookup[p] for p in prior["visual"]["pages"]])
            ids, score = merge(v, cols[h], lexical, cfg)["log"]
            row = dict(
                key=key,
                text=catalog[cols[h]].tolist(),
                text_scores=s.tolist(),
                fused=catalog[ids[:10]].tolist(),
                fused_scores=score[:10].tolist(),
            )
            f.write(json.dumps(row, allow_nan=False) + "\n")
            if i % 200 == 0:
                log(f"Independent text forwards: {i}/{len(questions)}")
    publish(tmp, path)
    return path, torch.cuda.max_memory_allocated() / 2 ** 30


def run(root, cfg):
    start = perf_counter()
    questions = read_questions()
    keys = list(questions)
    path, peak = predict(root, cfg, questions)
    gold = labels()
    groups, parts = windows(cfg, keys, gold)
    official = official_scorer()
    results = {}
    with gzip.open(path, "rt", encoding="utf8") as f:
        new = {r["key"]: r for r in map(json.loads, f)}
    old = {
        f"{r['task']}/{r['id']}": r
        for r in map(json.loads, (root / "predictions.jsonl").read_bytes().splitlines())
    }
    for method in ("text", "fused"):
        a = [old[k][method]["pages"][:10] for k in keys]
        b = [new[k][method][:10] for k in keys]
        changed = [k for k, x, y in zip(keys, a, b, strict=True) if set(x) != set(y)]
        by_task = {}
        for task in TASKS:
            pairs = [(gold[keys[i]], b[i]) for i in parts[task]]
            with redirect_stderr(io.StringIO()):
                metric = score_task(pairs, PAPER[task], official)
            by_task[task] = dict(recall=metric["recall_at_10"], complete=metric["complete"])
        delta = np.array(
            [
                (len(gold[k].intersection(y)) - len(gold[k].intersection(x))) / len(gold[k])
                for k, x, y in zip(keys, a, b, strict=True)
            ]
        )
        nr = parts["NR"]
        results[method] = dict(
            tasks=by_task,
            macro=float(np.mean([r["recall"] for r in by_task.values()])),
            changed_top10=changed,
            changed_NR=sum(k.startswith("NR/") for k in changed),
            NR_delta=paired(delta[nr], np.array([groups[keys[i]] for i in nr]), cfg["bootstrap"]),
        )
        log(
            f"{method}: NR {by_task['NR']['recall']:.2%}, {by_task['NR']['complete']} complete, {len(changed)} changed sets"
        )
    write_json(
        root / "single_text.json",
        dict(
            input=digest(root / "retrieval.json"),
            predictions=digest(path),
            results=results,
            device=torch.cuda.get_device_name(),
            peak_gpu_gib=peak,
            command=sys.argv,
            finished=now(),
            script=digest(Path(__file__)),
            seconds=perf_counter() - start,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    config = read(parser.parse_args().config)
    dest = ROOT / config["output"]
    torch.set_num_threads(4)
    with run_lock(dest):
        try:
            run(dest, config)
        except Exception as exc:
            with (dest / "failures.jsonl").open("a", encoding="utf8") as f:
                f.write(json.dumps(dict(at=now(), error=repr(exc), command=sys.argv)) + "\n")
            raise
