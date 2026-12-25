"""Rank all pages and score FinMRAGBench after a completed vanilla ColQwen2 scan."""
import argparse
import csv
import importlib.util
import json
import math
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from build_colqwen2 import OUT, digest, now, publish, write_json
from run_colqwen2 import BENCH, RUN, TASKS, checked_index, fingerprint, read_questions, scan_id

# Table 3, ColQwen2 without C2F. Values in percent as printed by the authors.
PAPER = {"FV": 45.59, "NR": 36.42, "TG": 42.87, "CG": 53.80, "KR": 33.61}
SOURCE = "https://aclanthology.org/2026.findings-acl.187.pdf#page=8"
EVALUATOR = BENCH.parent / "FinMRAGAgent/utils/overall_evaluator.py"
EVALUATOR_SHA = "0ebbf4b2d8cbba0df7b3b3fa473770de52b176610a3889cc11806079430a1c95"


def official_scorer():
    if digest(EVALUATOR) != EVALUATOR_SHA:
        raise ValueError("Official evaluator differs from FinMRAGBench 4a474ce")
    spec = importlib.util.spec_from_file_location("finmrag_official", EVALUATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.eval_search2


def full_scores(run, idx, rows, queries, signature):
    n = sum(row["pages"] for row in rows)
    scores = np.empty((len(queries), n), dtype=np.float32)
    names = []
    for row in rows:
        key = Path(row["filename"]).stem
        path = run / "scores" / f"{key}.npy"
        receipt = json.loads(path.with_suffix(".json").read_bytes())
        if (
            receipt["signature"] != signature
            or receipt["sha256"] != digest(path)
            or receipt["shard"] != idx["reports"][key]["sha256"]
        ):
            raise ValueError(f"Inconsistent or corrupted score cache: {key}")
        block = np.load(path, allow_pickle=False)
        if (
            block.shape != (len(queries), row["pages"])
            or block.dtype != np.float32
            or not np.isfinite(block).all()
        ):
            raise ValueError(f"Incomplete or invalid scores: {key}")
        scores[:, len(names) : len(names) + row["pages"]] = block
        names.extend(f"{key}_{i}.jpg" for i in range(1, row["pages"] + 1))
    if len(set(names)) != n or n != 96549:
        raise ValueError("Wrong page coverage")
    return names, scores


def rank(values, alphabetical):
    # Match the single-question CLI: page ID ascending on a tied score.
    return alphabetical[np.argsort(-values[alphabetical], kind="stable")]


def labels():
    gold = {}
    for task, (name, _) in TASKS.items():
        for r in json.loads((BENCH / f"{name}.json").read_bytes())["result"]:
            key = f"{task}/{r['id']}"
            pages = set(r["evidence_pages"])
            if key in gold or not pages:
                raise ValueError(f"Duplicate sample or missing gold: {key}")
            gold[key] = pages
    return gold


def score_task(examples, paper, scorer):
    recalls = []
    formatted = []
    for gold, top in examples:
        if len(top) != 10 or len(set(top)) != 10 or not gold:
            raise ValueError("Expect ten distinct pages and at least one gold label")
        recalls.append(len(gold.intersection(top)) / len(gold))
        formatted.append(
            dict(evidence_pages=sorted(gold), recall_results=[{"metadata": {"file_path": p}} for p in top])
        )
    local = mean(recalls)
    official = scorer(formatted)["Recall@10"]
    if not math.isclose(local, official, rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"Local {local} vs official {official}")
    return dict(
        questions=len(recalls),
        recall_at_10=official,
        paper_pct=paper,
        delta_pp=local * 100 - paper,
        complete=sum(v == 1 for v in recalls),
        hit=sum(v > 0 for v in recalls),
    )


def evaluate(run):
    start = perf_counter()
    idx, rows = checked_index()
    queries = read_questions()
    meta = json.loads((run / "encoding.json").read_bytes())
    scan = json.loads((run / "scan.json").read_bytes())
    signature = scan_id(queries, meta)
    if (
        meta["inputs"]["questions"] != fingerprint(queries)
        or meta["inputs"]["index"] != idx["signature"]
        or meta["sha256"] != digest(run / "queries.safetensors")
        or scan["signature"] != signature
        or scan["c2f"]
        or scan["pairs"] != len(queries) * 96549
    ):
        raise ValueError("Stale or incomplete scan")
    names, scores = full_scores(run, idx, rows, queries, signature)
    alphabetical = np.argsort(names)
    lookup = {p: i for i, p in enumerate(names)}
    gold = labels()
    if gold.keys() != queries.keys() or not all(g.issubset(lookup) for g in gold.values()):
        raise ValueError("Annotation/manifest mismatch")
    examples = {task: [] for task in TASKS}
    per_query = run / "per_query.csv"
    top200 = run / "top200.jsonl"
    csv_tmp = per_query.with_suffix(".csv.tmp")
    jsonl_tmp = top200.with_suffix(".jsonl.tmp")
    with csv_tmp.open("w", encoding="utf-8-sig", newline="") as f, jsonl_tmp.open("w", encoding="utf-8") as g:
        writer = csv.writer(f)
        writer.writerow(
            [
                "task",
                "id",
                "question",
                "gold_count",
                "hits",
                "recall_at_10",
                "complete_at_10",
                "gold_ranks",
                "missed_pages",
                "top10",
            ]
        )
        positions = np.empty(len(names), dtype=np.int32)
        one_based = np.arange(1, len(names) + 1, dtype=np.int32)
        for (key, text), values in zip(queries.items(), scores, strict=True):
            task, qid = key.split("/")
            ordering = rank(values, alphabetical)
            pages = [names[i] for i in ordering[:200]]
            top = pages[:10]
            g.write(
                json.dumps(
                    dict(task=task, id=int(qid), pages=pages, scores=values[ordering[:200]].tolist()),
                    allow_nan=False,
                )
                + "\n"
            )
            positions[ordering] = one_based
            ranks = {p: int(positions[lookup[p]]) for p in sorted(gold[key])}
            missing = sorted(gold[key].difference(top))
            hits = len(ranks) - len(missing)
            writer.writerow(
                [
                    task,
                    qid,
                    text,
                    len(ranks),
                    hits,
                    hits / len(ranks),
                    int(not missing),
                    json.dumps(ranks),
                    json.dumps(missing),
                    json.dumps(top),
                ]
            )
            examples[task].append((gold[key], top))
    scorer = official_scorer()
    metrics = {t: score_task(examples[t], PAPER[t], scorer) for t in TASKS}
    macro = mean(m["recall_at_10"] for m in metrics.values())
    weighted = sum(m["recall_at_10"] * m["questions"] for m in metrics.values()) / len(queries)
    publish(csv_tmp, per_query)
    publish(jsonl_tmp, top200)
    summary = dict(
        created=now(),
        paper=SOURCE,
        reference_commit="4a474ce46014b03467ae3f9efbfacc4593092967",
        top200_sha256=digest(top200),
        model=idx["config"]["model"],
        index_signature=idx["signature"],
        index_sha256=digest(OUT / "index.json"),
        page_batch_at_encoding=idx["batch"],
        annotation_sha256={t: digest(BENCH / f"{file}.json") for t, (file, _) in TASKS.items()},
        scoring_script_sha256=digest(Path(__file__)),
        official_sha256=EVALUATOR_SHA,
        official_function="eval_search2",
        questions=len(queries),
        pages=len(names),
        retrieval=scan,
        tasks=metrics,
        macro_recall_at_10=macro,
        paper_macro_pct=mean(PAPER.values()),
        macro_delta_pp=macro * 100 - mean(PAPER.values()),
        per_question_recall_at_10=weighted,
        complete=sum(m["complete"] for m in metrics.values()),
        rank_score_seconds=perf_counter() - start,
    )
    write_json(run / "summary.json", summary)
    print(json.dumps(metrics, indent=2))
    print(f"Macro: {macro:.6%}, per question: {weighted:.6%}, complete: {summary['complete']}/{len(queries)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    evaluate(parser.parse_args().run)
