"""Replay original-query visual correction and an independent text search. Never loads labels."""
import argparse
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import torch

from build_colqwen2 import ROOT, digest, log, now, publish, run_lock, write_json
from correlation_retrieval import CONFIG, retrieve
from score_cache import atomic_arrays, input_identity, load_arrays, load_results, valid_part
from run_colqwen2 import fingerprint
from score_visual_center import inputs, read

BATCH = 32


def sources(cfg):
    index, reports, questions, vectors, settings = inputs()
    del vectors
    base = ROOT / cfg["visual_cache"]
    names, scores, checks = load_results(base, index, reports, settings, len(questions))
    if checks["raw_max_abs_error"] != 0.0:
        raise ValueError("Visual scores differ from the verified endpoints")
    identity = input_identity(cfg, settings["question_sha"])
    if identity["questions"] != fingerprint(questions) or identity["visual_index"] != settings["index"]:
        raise ValueError("Different questions or visual index")
    text = ROOT / cfg["text_cache"]
    with (text / "rankings.jsonl").open(encoding="utf8") as f:
        prior = {f"{r['task']}/{r['id']}": r for r in map(json.loads, f)}
    if questions.keys() != prior.keys():
        raise ValueError("Text ranking key mismatch")
    versions = {
        n: digest(ROOT / "scripts" / n)
        for n in (
            "correlation_retrieval.py",
            "run_correlation_fusion.py",
            "score_cache.py",
            "score_visual_center.py",
            "run_colqwen2.py",
            "build_colqwen2.py",
        )
    }
    record = dict(
        config=cfg,
        scripts=versions,
        visual=settings,
        checked=checks,
        indexes=identity,
        text_retrieval=digest(text / "retrieval.json"),
        python=platform.python_version(),
    )
    return names, scores, list(questions), prior, record


def replay(keys, raw, center, prior, lookup, lexical, cfg):
    """Pad after sorting. The -1 suffix does not vote or enter any evaluation."""
    out = dict(keys=keys)
    values = []
    for i, key in enumerate(keys):
        t = prior[key]["text"]
        text = np.array([lookup[p] for p in t["pages"]]), np.array(t["scores"])
        rho, strength, lists = retrieve(raw[i], center[i], text, lexical, cfg, controls=True)
        values.append([rho, strength])
        if i == 0:
            out["methods"] = list(lists)
            size = (len(keys), len(lists), cfg["depth"] * 2)
            out["ids"] = np.full(size, -1, dtype=np.int32)
            out["scores"] = np.zeros(size, dtype=float)
        for j, (_, (ids, scores)) in enumerate(lists.items()):
            out["ids"][i, j, : len(ids)] = ids
            out["scores"][i, j, : len(ids)] = scores
    out["coefficients"] = np.asarray(values)
    return out


def verify_controls(block, keys, prior, names):
    if list(block["keys"]) != keys:
        raise ValueError("Query order changed")
    for method, base, scale in (
        ("visual.original", "visual", 1.0),
        ("rrf.original", "rrf", 0.5),
        ("text", "text", 1.0),
    ):
        j = list(block["methods"]).index(method)
        for i, key in enumerate(keys):
            ids = block["ids"][i, j]
            valid = ids >= 0
            old = prior[key][base]
            if names[ids[valid]].tolist() != old["pages"] or not np.array_equal(
                block["scores"][i, j, valid], np.array(old["scores"]) * scale
            ):
                raise ValueError(f"Baseline changed: {key}/{method}")


def write_predictions(f, block, names, cfg):
    """Portable input for answer evaluation. Only predictions, no questions, labels or answers."""
    methods = list(block["methods"])
    label = cfg["primary"]
    n = cfg["top_k"]
    for i, key in enumerate(block["keys"]):
        task, qid = key.split("/")
        rho, strength = block["coefficients"][i]
        record = dict(task=task, id=int(qid), rho=rho, strength=strength, method=label)
        for name, method in (("text", "text"), ("visual", "visual.correlation"), ("fused", label)):
            j = methods.index(method)
            depth = n if name == "fused" else cfg["depth"]
            cols = block["ids"][i, j, :depth]
            record[name] = dict(pages=names[cols].tolist(), scores=block["scores"][i, j, :depth].tolist())
        f.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")


def run(root, cfg):
    start = perf_counter()
    names, scores, keys, prior, inputs_ = sources(cfg)
    lexical = np.argsort(np.argsort(names))
    lookup = {p: i for i, p in enumerate(names)}
    signature = fingerprint(inputs_)
    folder = root / "parts"
    folder.mkdir(exist_ok=True)
    atomic_arrays(root / "catalog.npz", dict(names=names))
    parts, reused = {}, 0
    log(f"Verified inputs for {len(keys)} questions, {len(names):,} visual pages")
    tick = perf_counter()
    with (root / "predictions.partial").open("w", encoding="utf8") as f:
        for start_ix in range(0, len(keys), BATCH):
            batch = keys[start_ix : start_ix + BATCH]
            path = folder / f"{start_ix:04}.npz"
            if valid_part(path, signature):
                block = load_arrays(path)
                reused += len(batch)
            else:
                a, c = scores[:2, start_ix : start_ix + len(batch)]
                block = replay(batch, a, c, prior, lookup, lexical, cfg)
                atomic_arrays(path, block)
                write_json(path.with_suffix(".json"), dict(signature=signature, sha256=digest(path)))
            verify_controls(block, batch, prior, names)
            write_predictions(f, block, names, cfg)
            parts[path.name] = digest(path)
    publish(root / "predictions.partial", root / "predictions.jsonl")
    receipt = dict(
        signature=signature,
        inputs=inputs_,
        keys=keys,
        methods=list(map(str, block["methods"])),
        parts=parts,
        catalog=digest(root / "catalog.npz"),
        predictions=digest(root / "predictions.jsonl"),
    )
    meta = root / "retrieval.json"
    if reused == len(keys) and meta.exists():
        previous = read(meta)
        if all(previous.get(k) == v for k, v in receipt.items()):
            write_json(
                root / "replay.json",
                dict(
                    reused=reused,
                    receipt=digest(meta),
                    finished=now(),
                    command=sys.argv,
                    seconds=perf_counter() - start,
                ),
            )
            log(f"Verified and reused all {reused} queries")
            return
    write_json(
        meta,
        dict(
            **receipt,
            command=sys.argv,
            finished=now(),
            reused=reused,
            device="CPU",
            source_matrix_gib=scores.nbytes / 2 ** 30,
            ranking_seconds=perf_counter() - tick,
            seconds=perf_counter() - start,
        ),
    )
    log(f"Saved {len(keys)} predictions, {len(receipt['methods'])} arms including controls")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    config = read(parser.parse_args().config)
    dest = ROOT / config["output"]
    dest.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    with run_lock(dest):
        try:
            run(dest, config)
        except Exception as exc:
            with (dest / "failures.jsonl").open("a", encoding="utf8") as f:
                f.write(json.dumps(dict(command=sys.argv, at=now(), error=repr(exc))) + "\n")
            raise
