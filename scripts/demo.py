"""Offline replay of one real query. NumPy only, no PDFs, weights or labels."""
import argparse
import json
from pathlib import Path

import numpy as np

from correlation_retrieval import CONFIG, explain, merge, mix, ranked, strength_from_rho

SAMPLE = CONFIG.parents[1] / "examples/nr42.json"


def candidate_mask(raw, centered, depth, upper):
    """Keep all possible top-depth pages over [0, upper], including ties.

    For each interval, pick a fixed set of depth competitors at its midpoint.
    A page strictly below every one at both ends stays below all of them
    throughout: each score difference is affine in the strength.
    """
    keep = np.zeros(len(raw), dtype=bool)
    edges = np.linspace(0, upper, 33)
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        middle = mix(raw, centered, (lo + hi) / 2)
        anchor = np.argpartition(middle, -depth)[-depth:]
        for strength in (lo, hi):
            scores = mix(raw, centered, strength)
            keep |= scores >= scores[anchor].min() - 1e-9
    return keep


def export_sample(cfg, path):
    """Regenerate the small public fixture from the two verified full-corpus caches."""
    from run_correlation_fusion import sources

    names, scores, keys, text, _ = sources(cfg)
    key = "NR/42"
    raw, centered = scores[:, keys.index(key)].astype(float)
    response = raw - centered
    x = raw - raw.mean()
    y = response - response.mean()
    keep = candidate_mask(raw, centered, cfg["depth"], cfg["max_strength"])
    metadata = dict(
        key=key,
        corpus_pages=len(names),
        depth=cfg["depth"],
        max_strength=cfg["max_strength"],
        raw_variance=float(np.mean(x * x)),
        response_variance=float(np.mean(y * y)),
        covariance=float(np.mean(x * y)),
        columns=["page", "maxsim", "centered"],
    )
    visual = sorted(zip(names[keep].tolist(), raw[keep].tolist(), centered[keep].tolist(), strict=True))
    # Keep one score tuple per line so a changed candidate is easy to inspect in Git.
    def rows(data):
        return ",\n".join("    " + json.dumps(row, allow_nan=False) for row in data)

    content = json.dumps(metadata, indent=2)[:-2]
    content += ',\n  "visual": [\n' + rows(visual) + "\n  ],\n"
    content += '  "text": [\n' + rows(text[key]["text"]["pages"]) + "\n  ]\n}\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content.encode("utf8"))


def replay(example, cfg, strength=None):
    depth = cfg["depth"]
    if depth != example["depth"] or len(example["text"]) != depth:
        raise ValueError("The fixture requires the original candidate depth")
    rho = example["covariance"] / (np.sqrt(example["raw_variance"]) * np.sqrt(example["response_variance"]))
    if strength is None:
        strength = strength_from_rho(rho, cfg)
    if not 0 <= strength <= example["max_strength"]:
        raise ValueError(f"Strength must be in [0, {example['max_strength']}]")
    pages, raw, centered = zip(*example["visual"], strict=True)
    if len(set(pages)) != len(pages):
        raise ValueError("Duplicate visual page")
    names = np.asarray(sorted(set(pages) | set(example["text"])))
    lookup = {p: i for i, p in enumerate(names)}
    image = np.array([lookup[p] for p in pages])
    text = np.array([lookup[p] for p in example["text"]])
    cols, values = ranked(mix(raw, centered, strength), image, depth)
    visual = image[cols]
    fused = merge(visual, text, np.arange(len(names)), cfg)
    lists = {"text": (text, None), "visual.correlation": (visual, values), "log.correlation": fused["log"]}
    return dict(key=example["key"], rho=float(rho), strength=float(strength), top=explain(names, lists, cfg))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strength", type=float, help="Override adaptive strength with a value from 0 to 1.5"
    )
    parser.add_argument("--json", action="store_true", help="Print machine-readable results")
    parser.add_argument(
        "--export", type=Path, help="Build the fixture from local benchmark scores, then exit"
    )
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_bytes())
    if args.export:
        export_sample(cfg, args.export)
        return
    try:
        result = replay(json.loads(SAMPLE.read_bytes()), cfg, args.strength)
    except ValueError as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, indent=2))
        return
    print(f"FinMRAGBench {result['key']} | Tesla interest expense, FY 2020-2023 | score replay")
    print(
        f"rho = {result['rho']:.4f}   lambda = {result['strength']:.4f}   "
        f"({'adaptive' if args.strength is None else 'fixed'})"
    )
    print(f"\n{'Rank':>4}  {'Report':<21} {'PDF page':>8}  {'Visual':>6}  {'Text':>5}  {'Score':>7}")
    for hit in result["top"]:
        report = Path(hit["pdf"]).stem
        print(
            f"{hit['rank']:>4}  {report:<21} {hit['pdf_page']:>8}  "
            f"{hit['visual_rank'] or '-':>6}  {hit['text_rank'] or '-':>5}  {hit['score']:7.4f}"
        )


if __name__ == "__main__":
    main()
