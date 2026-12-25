"""Evaluate the correlation-based visual branch and the extra contribution of full-page text."""
import argparse
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from benchmark_stats import paired, windows, write_table
from build_colqwen2 import ROOT, digest, log, now, run_lock, write_json
from correlation_retrieval import CONFIG
from evaluate_colqwen2 import EVALUATOR_SHA, labels, official_scorer
from evaluate_fusion import check_inputs
from run_colqwen2 import TASKS, fingerprint, read_questions
from score_cache import load_arrays, valid_part
from score_visual_center import read


def checked_rankings(root, cfg, keys):
    receipt = read(root / "retrieval.json")
    if (
        receipt["inputs"]["config"] != cfg
        or receipt["signature"] != fingerprint(receipt["inputs"])
        or receipt["keys"] != keys
        or digest(ROOT / cfg["text_cache"] / "retrieval.json") != receipt["inputs"]["text_retrieval"]
        or digest(root / "catalog.npz") != receipt["catalog"]
        or digest(root / "predictions.jsonl") != receipt["predictions"]
        or any(digest(ROOT / "scripts" / n) != sha for n, sha in receipt["inputs"]["scripts"].items())
    ):
        raise ValueError("Changed retrieval inputs or predictions")
    names = load_arrays(root / "catalog.npz")["names"]
    methods = receipt["methods"]
    rows = []
    for name, sha in receipt["parts"].items():
        path = root / "parts" / name
        if not valid_part(path, receipt["signature"]) or digest(path) != sha:
            raise ValueError("Damaged part: " + name)
        block = load_arrays(path)
        if block["methods"].tolist() != methods:
            raise ValueError("Wrong method order")
        rows.append(block)
    columns, scores, coef, ids = [
        np.concatenate([b[k] for b in rows]) for k in ("ids", "scores", "coefficients", "keys")
    ]
    if (
        ids.tolist() != keys
        or (columns[:, :, :10] < 0).any()
        or (columns >= len(names)).any()
        or not np.isfinite(coef).all()
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Invalid query order, scores or page IDs")
    orders = {m: columns[:, j] for j, m in enumerate(methods)}
    # Check the adaptive decision without relying on an earlier experiment directory.
    expected = np.clip(cfg["correlation_scale"] * (1 - coef[:, 0]), 0, cfg["max_strength"])
    # Zero variance yields no correction. A real correlation of zero still uses the configured scale.
    degenerate = (coef[:, 0] == 0) & (coef[:, 1] == 0)
    if not np.allclose(expected[~degenerate], coef[~degenerate, 1], atol=1e-12, rtol=0):
        raise ValueError("Strength does not match its correlation")
    for key in ("fixed_100", "fixed_070", "correlation"):
        if not np.array_equal(
            np.sort(orders["visual.locked_" + key], 1), np.sort(orders["visual.original"], 1)
        ):
            raise ValueError("Changed original visual membership")
    # Independent check via named dictionaries on the exact two heads, before reading evidence.
    depth = cfg["depth"]
    log_vote = np.log((depth + 1) / np.arange(1, depth + 1))
    with (root / "predictions.jsonl").open(encoding="utf8") as f:
        for i, (key, line) in enumerate(zip(keys, f, strict=True)):
            row = json.loads(line)
            if f"{row['task']}/{row['id']}" != key or row["method"] != cfg["primary"]:
                raise ValueError("Portable prediction mismatch")
            sums = {}
            for field, arm in (("visual", "visual.correlation"), ("text", "text")):
                pages = row[field]["pages"]
                if (
                    len(set(pages)) != depth
                    or pages != names[orders[arm][i, :depth]].tolist()
                    or row[field]["scores"] != scores[i, methods.index(arm), :depth].tolist()
                ):
                    raise ValueError(f"Head mismatch: {key}/{arm}")
                for p, v in zip(pages, log_vote, strict=True):
                    sums[p] = sums.get(p, 0.0) + v / 2
            rank = sorted(sums, key=lambda p: (-sums[p], p))
            union = orders[cfg["primary"]][i]
            if (
                rank != names[union[union >= 0]].tolist()
                or rank[:10] != row["fused"]["pages"]
                or [sums[p] for p in rank[:10]] != row["fused"]["scores"]
                or row["strength"] != coef[i, 1]
                or row["rho"] != coef[i, 0]
            ):
                raise ValueError("Independent log rank mismatch: " + key)
    return names, orders, coef, scores[:, :, 9] == scores[:, :, 10]


def summarize(keys, names, orders, gold, parts, ties):
    scorer = official_scorer()
    summary, rewards = [], {}
    for j, (method, cols) in enumerate(orders.items()):
        rows, recall, coverage = [], [], []
        for key, idx in zip(keys, cols, strict=True):
            pages = names[idx[idx >= 0]].tolist()
            if len(set(pages)) != len(pages):
                raise ValueError("Duplicate ranked page")
            g = gold[key]
            recall.append(len(g.intersection(pages[:10])) / len(g))
            coverage.append(len(g.intersection(pages)) / len(g))
            rows.append(
                dict(
                    evidence_pages=sorted(g),
                    recall_results=[dict(metadata=dict(file_path=p)) for p in pages[:10]],
                )
            )
        values = rewards[method] = np.array(recall)
        item = dict(method=method, mean_visual_candidate_pages=0 if method == "text" else len(names))
        for sample, ix in parts.items():
            with redirect_stderr(io.StringIO()):
                metric = scorer([rows[i] for i in ix])["Recall@10"]
            if abs(metric - values[ix].mean()) > 1e-12:
                raise ValueError(f"Official mismatch: {sample}/{method}")
            item[sample] = metric
        nr = parts["NR"]
        available = np.asarray(coverage)[nr]
        item.update(
            macro=float(np.mean([item[t] for t in TASKS])),
            NR_complete=int(sum(values[nr] == 1)),
            NR_candidate_recall=float(available.mean()),
            NR_candidate_complete=int(sum(available == 1)),
            NR_cutoff_ties=int(ties[nr, j].sum()),
        )
        summary.append(item)
        log(f"{method:29} NR {item['NR']:.2%} ({item['NR_complete']}) macro {item['macro']:.2%}")
    return summary, rewards


def paired_rows(keys, rewards, groups, parts, cfg):
    for sample in ("NR", "development", "confirmation", "outside_pilot"):
        ix = parts[sample]
        clusters = np.array([groups[keys[i]] for i in ix])
        for method, refs in (
            (
                cfg["primary"],
                [
                    "visual.correlation",
                    "text",
                    "log.original",
                    "log.fixed_070",
                    "log.fixed_100",
                    "rrf.correlation",
                    "log.locked_correlation",
                    "log.capped",
                ],
            ),
            (
                "visual.correlation",
                ["visual.original", "visual.fixed_070", "visual.fixed_100", "visual.capped"],
            ),
            (
                "log.locked_correlation",
                [
                    "log.original",
                    "log.locked_fixed_070",
                    "log.locked_fixed_100",
                    "visual.locked_correlation",
                    "text",
                ],
            ),
            ("rrf.correlation", ["rrf.original", "visual.correlation", "text"]),
        ):
            for base in refs:
                a, b = rewards[method][ix], rewards[base][ix]
                yield dict(
                    sample=sample,
                    method=method,
                    baseline=base,
                    new_complete=int(sum((a == 1) & (b != 1))),
                    lost_complete=int(sum((a != 1) & (b == 1))),
                    **paired(a - b, clusters, cfg["bootstrap"]),
                )


def review(keys, questions, gold, names, orders, coef, cfg, groups, parts):
    dev = set(parts["development"])
    for i, key in enumerate(keys):
        g = gold[key]
        item = dict(
            task=key.split("/")[0],
            id=key.split("/")[1],
            question=questions[key],
            group=groups.get(key, ""),
            split=("development" if i in dev else "confirmation") if key in groups else "",
            rho=coef[i, 0],
            strength=coef[i, 1],
            evidence_pages=sorted(g),
        )
        hits, pool = {}, {}
        for tag, arm in (("visual", "visual.correlation"), ("text", "text"), ("fused", cfg["primary"])):
            idx = orders[arm][i]
            pages = names[idx[idx >= 0]].tolist()
            pos = {p: j for j, p in enumerate(pages, 1)}
            pool[tag] = set(pages)
            hits[tag] = g.intersection(pages[:10])
            item[tag + "_ranks"] = [pos.get(p) for p in sorted(g)]
            item[tag + "_recall"] = len(hits[tag]) / len(g)
            item[tag + "_top10"] = pages[:10]
        v, t, f = hits["visual"], hits["text"], hits["fused"]
        if pool["fused"] != pool["visual"] | pool["text"]:
            raise ValueError("Changed candidate union")
        item.update(
            missing_union=sorted(g - pool["fused"]),
            missing_top10=sorted(g - f),
            visual_only=sorted(v - t),
            text_only=sorted(t - v),
            both=sorted(v & t),
            added_vs_visual=sorted(f - v),
            lost_vs_visual=sorted(v - f),
            added_vs_text=sorted(f - t),
            lost_vs_text=sorted(t - f),
            added_outside_visual_200=sorted(f - pool["visual"]),
            promoted_from_below_both=sorted(f - v - t),
        )
        yield item


def evaluate(root, cfg):
    start = perf_counter()
    questions = read_questions()
    keys = list(questions)
    text, reference = check_inputs(ROOT / cfg["text_cache"])
    if text["queries"]["inputs"]["questions"] != fingerprint(questions):
        raise ValueError("Question version changed")
    names, orders, coef, ties = checked_rankings(root, cfg, keys)
    gold = labels()
    if gold.keys() != questions.keys() or not set.union(*gold.values()).issubset(names.tolist()):
        raise ValueError("Misaligned labels")
    groups, parts = windows(cfg, keys, gold)
    summary, rewards = summarize(keys, names, orders, gold, parts, ties)
    write_table(root / "summary.csv", summary)
    write_table(root / "paired.csv", list(paired_rows(keys, rewards, groups, parts, cfg)))
    records = list(review(keys, questions, gold, names, orders, coef, cfg, groups, parts))
    nr = [records[i] for i in parts["NR"]]
    totals = {
        name: sum(len(row[name]) for row in nr)
        for name, v in nr[0].items()
        if isinstance(v, list) and not name.endswith(("_ranks", "_top10"))
    }
    for row in records:
        row.update({k: json.dumps(v) for k, v in row.items() if isinstance(v, list)})
    write_table(root / "per_query.csv", records)
    write_table(root / "nr_review.csv", nr)
    write_json(
        root / "evaluation.json",
        dict(
            command=sys.argv,
            finished=now(),
            seconds=perf_counter() - start,
            script=digest(Path(__file__)),
            retrieval=digest(root / "retrieval.json"),
            annotation_sha256=reference["annotation_sha256"],
            reference_commit=reference["reference_commit"],
            official="eval_search2",
            official_hash=EVALUATOR_SHA,
            official_checks=len(parts) * len(summary),
            split=cfg["split"],
            groups_sha256=fingerprint(groups),
            NR_counts=totals,
            NR_lambdas_above_one=int(sum(coef[parts["NR"], 1] > 1)),
            verified_locked_heads=3 * len(keys),
            verified_fusions=len(keys),
            files={
                n: digest(root / n) for n in ("summary.csv", "paired.csv", "per_query.csv", "nr_review.csv")
            },
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    config = read(parser.parse_args().config)
    dest = ROOT / config["output"]
    with run_lock(dest):
        try:
            evaluate(dest, config)
        except Exception as exc:
            with (dest / "failures.jsonl").open("a", encoding="utf8") as f:
                f.write(json.dumps(dict(at=now(), error=repr(exc), command=sys.argv)) + "\n")
            raise
