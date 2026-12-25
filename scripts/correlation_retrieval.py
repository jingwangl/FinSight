"""All-token visual correction and late fusion for one query. No labels or task metadata."""
from pathlib import Path

import numpy as np

CONFIG = Path(__file__).resolve().parents[1] / "experiments/correlation-fusion.json"


def strength_from_rho(rho, cfg):
    """One subtraction coefficient per query, frozen before retrieval evaluation."""
    return float(np.clip(cfg["correlation_scale"] * (1 - rho), 0.0, cfg["max_strength"]))


def calibration(raw, centered, cfg):
    """B is the sum of patch means, *not* the centered score or a text signal."""
    a = np.asarray(raw, dtype=np.float64)
    c = np.asarray(centered, dtype=np.float64)
    if (
        a.ndim != 1
        or not len(a)
        or c.shape != a.shape
        or not np.isfinite(a).all()
        or not np.isfinite(c).all()
    ):
        raise ValueError("Expected a finite raw and centered score per page")
    b = a - c
    x, y = a - a.mean(), b - b.mean()
    sx, sy = np.sqrt(np.mean(x * x)), np.sqrt(np.mean(y * y))
    if min(sx, sy) <= 1e-12:
        return 0.0, 0.0
    rho = float(np.clip(np.mean(x * y) / (sx * sy), -1.0, 1.0))
    return rho, strength_from_rho(rho, cfg)


def ranked(scores, lexical, depth, candidates=None):
    """Return the exact head. lexical is a vector of page-ID sort keys."""
    if not 1 <= depth <= len(scores) or len(lexical) != len(scores):
        raise ValueError("Invalid depth or page sort keys")
    if candidates is None:
        cutoff = np.partition(scores, -depth)[-depth]
        candidates = np.flatnonzero(scores >= cutoff)
    order = np.lexsort((lexical[candidates], -scores[candidates]))
    cols = candidates[order[:depth]]
    return cols, scores[cols]


def merge(visual, text, lexical, cfg):
    """Two independent heads. A missing page gets zero contribution from that branch."""
    depth = cfg["depth"]
    if depth <= 0 or cfg["weights"] != [0.5, 0.5] or cfg["rrf_k"] < 0:
        raise ValueError("Expected two equal votes, a positive depth and non-negative RRF constant")
    if any(len(x) != depth or len(set(x)) != depth for x in (visual, text)):
        raise ValueError("Both heads need exactly depth unique pages")
    union, inverse = np.unique(np.concatenate([visual, text]), return_inverse=True)
    if union[0] < 0 or union[-1] >= len(lexical):
        raise ValueError("Page outside the shared catalog")
    ranks = np.full((2, len(union)), depth + 1, dtype=np.int32)
    ranks[0, inverse[:depth]] = ranks[1, inverse[depth:]] = np.arange(1, depth + 1)
    # The sentinel (depth + 1) contributes exactly zero to both scoring rules.
    votes = {
        "log": np.log((depth + 1) / ranks),
        "rrf": np.where(ranks <= depth, 1.0 / (cfg["rrf_k"] + ranks), 0.0),
    }
    output = {}
    for name, contribution in votes.items():
        values = 0.5 * (contribution[0] + contribution[1])
        order = np.lexsort((lexical[union], -values))
        output[name] = (union[order], values[order])
    return output


def mix(original, center, strength):
    """Affine interpolation of scores, never of ranks or truncated lists. Supports >1."""
    a = np.asarray(original, dtype=np.float64)
    b = np.asarray(center, dtype=np.float64)
    return a + np.asarray(strength, dtype=np.float64) * (b - a)


def retrieve(raw, centered, text, lexical, cfg, *, controls=False):
    """Score all pages before selecting the visual head. The text head is identical in all arms."""
    if cfg["weights"] != [0.5, 0.5] or cfg["top_k"] > cfg["depth"] or len(raw) != len(lexical):
        raise ValueError("Require aligned inputs, equal weights and a valid page budget")
    rho, strength = calibration(raw, centered, cfg)
    ranked_lists = {"text": text}
    variants = {"correlation": strength}
    if controls:
        variants.update(original=0.0, fixed_070=0.7, fixed_100=1.0, capped=min(1.0, strength))
        original = ranked(np.asarray(raw, dtype=float), lexical, cfg["depth"])[0]
    for method, value in variants.items():
        scores = mix(raw, centered, value)
        scopes = [(method, None)]
        if controls and method not in ("original", "capped"):
            scopes.append(("locked_" + method, original))
        for scope, pool in scopes:
            visual = ranked(scores, lexical, cfg["depth"], pool)
            ranked_lists["visual." + scope] = visual
            for algorithm, fused in merge(visual[0], text[0], lexical, cfg).items():
                ranked_lists[algorithm + "." + scope] = fused
    return rho, strength, ranked_lists


def explain(names, rankings, cfg):
    """A missing rank means absent from that head. PDF page one is the file's first page."""
    ranks = {
        tag: {col: rank for rank, col in enumerate(rankings[key][0], 1)}
        for tag, key in (("visual_rank", "visual.correlation"), ("text_rank", "text"))
    }
    cols, scores = rankings[cfg["primary"]]
    hits = []
    for i, col in enumerate(cols[: cfg["top_k"]]):
        name = str(names[col])
        report, page = name.rsplit("_", 1)
        pdf = Path("data/raw/finmragbench/pdf") / (report + ".pdf")
        hits.append(
            dict(
                rank=i + 1,
                page=name,
                score=float(scores[i]),
                pdf=pdf.as_posix(),
                pdf_page=int(page[:-4]),
                **{tag: r.get(col) for tag, r in ranks.items()},
            )
        )
    return hits
