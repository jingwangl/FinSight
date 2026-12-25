"""After retrieval, audit predictions and compare ColQwen2, text and equal-weight RRF."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean
import sys
from time import perf_counter

import numpy as np

from build_colqwen2 import OUT, digest, log, now, publish, write_json
from evaluate_colqwen2 import EVALUATOR_SHA, PAPER, labels, official_scorer, score_task
from prepare_pages import fingerprint
from run_colqwen2 import BENCH, TASKS, read_questions
from run_text import CONSTANT, DEPTH, RUN, VISUAL, visual_checksum, rrf

METHODS = ("visual", "text", "rrf")


def diagnose(gold, rankings):
    hits = {m: gold.intersection(rankings[m][:10]) for m in METHODS}
    visual, text, fused = (hits[m] for m in METHODS)
    available = gold.intersection(rankings["visual"][:DEPTH] + rankings["text"][:DEPTH])
    result = dict(
        gold_count=len(gold),
        evidence_pages=sorted(gold),
        visual_only=sorted(visual - text),
        text_only=sorted(text - visual),
        missed_by_both_10=sorted(gold - visual - text),
        missed_by_both_200=sorted(gold - available),
        union_10_hits=len(visual | text),
        union_200_hits=len(available),
        visual_200_hits=len(gold.intersection(rankings["visual"][:DEPTH])),
        text_200_hits=len(gold.intersection(rankings["text"][:DEPTH])),
        fused_from_below_10=sorted(fused - visual - text),
    )
    for method in METHODS:
        hit = hits[method]
        result[method + "_hits"] = len(hit)
        result[method + "_recall"] = len(hit) / len(gold)
        result[method + "_complete"] = int(hit == gold)
        result[method + "_missed"] = sorted(gold - hit)
        result[method + "_top10"] = rankings[method][:10]
        if method != "rrf":
            result["added_vs_" + method] = sorted(fused - hit)
            result["lost_vs_" + method] = sorted(hit - fused)
    return result


def summarize(rows, task, scorer):
    methods = {}
    for method in METHODS:
        examples = [(set(r["evidence_pages"]), r[method + "_top10"]) for r in rows]
        values = score_task(examples, PAPER[task], scorer)
        if method != "visual":
            del values["paper_pct"], values["delta_pp"]
        values["complete_at_10"] = values["complete"] / len(rows)
        methods[method] = values
    comparisons = {}
    for base in ["visual", "text"]:
        delta = [r["rrf_hits"] - r[base + "_hits"] for r in rows]
        comparisons[base] = dict(
            delta_pp=100 * (methods["rrf"]["recall_at_10"] - methods[base]["recall_at_10"]),
            better=sum(v > 0 for v in delta),
            worse=sum(v < 0 for v in delta),
            same=delta.count(0),
            newly_complete=sum(r["rrf_complete"] > r[base + "_complete"] for r in rows),
            lost_complete=sum(r["rrf_complete"] < r[base + "_complete"] for r in rows),
            added=sum(len(r["added_vs_" + base]) for r in rows),
            lost=sum(len(r["lost_vs_" + base]) for r in rows),
        )
    coverage = {}
    for pool in ("visual_200", "text_200", "union_10", "union_200"):
        values = [r[pool + "_hits"] / r["gold_count"] for r in rows]
        coverage[pool] = dict(recall=mean(values), complete=values.count(1))
    counts = {
        field: sum(len(r[field]) for r in rows)
        for field in (
            "visual_only",
            "text_only",
            "missed_by_both_10",
            "missed_by_both_200",
            "fused_from_below_10",
        )
    }
    return dict(
        methods=methods,
        rrf_vs=comparisons,
        candidate_coverage=coverage,
        question_page_counts=counts,
        missing_from_union=sum(bool(r["missed_by_both_200"]) for r in rows),
        available_but_incomplete=sum(not r["missed_by_both_200"] and not r["rrf_complete"] for r in rows),
    )


def check_inputs(run):
    meta = json.loads((run / "retrieval.json").read_bytes())
    if (
        meta["visual_sha256"] != visual_checksum()
        or digest(VISUAL / "top200.jsonl") != meta["visual_sha256"]
        or not meta["validation"]["complete"]
        or meta["validation"]["vectors"] != 96494
        or meta["c2f"]
        or meta["filter"]
        or meta["rerank"]
        or meta["weights"] != [1, 1]
        or (meta["constant"], meta["depth"]) != (CONSTANT, DEPTH)
    ):
        raise ValueError("Wrong retrieval configuration")
    for name in ["queries.safetensors", "scores.npy", "order.json", "rankings.jsonl"]:
        if digest(run / name) != meta["files"][name]:
            raise ValueError(f"Changed prediction file: {name}")
    reference = json.loads((VISUAL / "summary.json").read_bytes())
    hashes = {t: digest(BENCH / f"{name}.json") for t, (name, _) in TASKS.items()}
    if hashes != reference["annotation_sha256"] or digest(OUT / "index.json") != reference["index_sha256"]:
        raise ValueError("Changed annotation or visual index")
    return meta, reference


def evaluate(run):
    start = perf_counter()
    meta, reference = check_inputs(run)
    questions, gold = read_questions(), labels()
    order = json.loads((run / "order.json").read_bytes())
    names = order["pages"]
    scores = np.load(run / "scores.npy", mmap_mode="r", allow_pickle=False)
    if (
        list(questions) != order["queries"]
        or questions.keys() != gold.keys()
        or fingerprint(questions) != meta["queries"]["inputs"]["questions"]
        or fingerprint(names) != meta["validation"]["page_order"]
        or scores.dtype != np.float32
        or scores.shape != (len(questions), len(names))
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Score input mismatch")
    with (VISUAL / "per_query.csv").open(encoding="utf-8-sig", newline="") as f:
        baseline = {r["task"] + "/" + r["id"]: r for r in csv.DictReader(f)}
    if baseline.keys() != gold.keys():
        raise ValueError("Visual run has different questions")
    predictions = {}
    for line in (run / "rankings.jsonl").read_bytes().splitlines():
        r = json.loads(line)
        key = f"{r['task']}/{r['id']}"
        if key in predictions:
            raise ValueError(f"Duplicate prediction for {key}")
        predictions[key] = r
    if predictions.keys() != gold.keys():
        raise ValueError("Incomplete or extra predictions")
    lookup = {p: i for i, p in enumerate(names)}
    alphabetical = np.argsort(names)
    positions = np.empty(len(names), dtype=np.int32)
    ranks = np.arange(1, len(names) + 1, dtype=np.int32)
    by_task = {t: [] for t in TASKS}
    for key, values in zip(questions, scores, strict=True):
        r, base, relevant = predictions[key], baseline[key], gold[key]
        rankings = {m: r[m]["pages"] for m in METHODS}
        visual_ranks = json.loads(base["gold_ranks"])
        if (
            base["question"] != questions[key]
            or set(visual_ranks) != relevant
            or json.loads(base["top10"]) != rankings["visual"][:10]
            or r["rrf"] != rrf(rankings["visual"], rankings["text"])
        ):
            raise ValueError(f"Visual baseline or RRF mismatch: {key}")
        ordered = alphabetical[np.argsort(-values[alphabetical], kind="stable")]
        top = ordered[:DEPTH]
        if [names[i] for i in top] != rankings["text"] or values[top].tolist() != r["text"]["scores"]:
            raise ValueError(f"Text top 200 mismatch: {key}")
        positions[ordered] = ranks
        text_ranks = {p: int(positions[lookup[p]]) if p in lookup else None for p in sorted(relevant)}
        fused = {p: i for i, p in enumerate(rankings["rrf"], 1)}
        row = dict(
            task=r["task"],
            id=r["id"],
            question=questions[key],
            **diagnose(relevant, rankings),
            visual_ranks=visual_ranks,
            text_ranks=text_ranks,
            rrf_ranks={p: fused.get(p) for p in sorted(relevant)},
        )
        by_task[r["task"]].append(row)
    scorer = official_scorer()
    tasks = {t: summarize(rows, t, scorer) for t, rows in by_task.items()}
    for t, result in tasks.items():
        prior, current = reference["tasks"][t], result["methods"]["visual"]
        if prior["complete"] != current["complete"] or not math.isclose(
            prior["recall_at_10"], current["recall_at_10"], abs_tol=1e-12
        ):
            raise ValueError(f"Visual score changed: {t}")
        log(
            f"{t}: "
            + ", ".join(
                f"{m} {v['recall_at_10']:.2%} ({v['complete']}/{v['questions']})"
                for m, v in result["methods"].items()
            )
        )
    rows = [r for group in by_task.values() for r in group]
    macro = {m: mean(t["methods"][m]["recall_at_10"] for t in tasks.values()) for m in METHODS}
    complete = {m: sum(t["methods"][m]["complete"] for t in tasks.values()) for m in METHODS}
    tmp = run / "per_query.tmp"
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()})
    publish(tmp, run / "per_query.csv")
    summary = dict(
        created=now(),
        command=sys.argv,
        official_sha256=EVALUATOR_SHA,
        script_sha256=digest(Path(__file__)),
        reference_commit=reference["reference_commit"],
        annotation_sha256=reference["annotation_sha256"],
        official_function="eval_search2",
        retrieval_sha256=digest(run / "retrieval.json"),
        per_query_sha256=digest(run / "per_query.csv"),
        questions=len(rows),
        tasks=tasks,
        macro_recall_at_10=macro,
        complete=complete,
        empty_text_gold=sorted(set().union(*gold.values()) - lookup.keys()),
        seconds=perf_counter() - start,
    )
    write_json(run / "summary.json", summary)
    log(f"Macro Recall@10: {macro} | Complete: {complete}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    evaluate(parser.parse_args().run)
