"""Evaluation only: group non-overlapping issuers and estimate paired recall differences."""
import csv

import numpy as np

from build_colqwen2 import publish
from run_colqwen2 import TASKS

# Questions used in the original three-company pilot. Never passed to retrieval.
PILOT = {*range(1, 27), *range(28, 37), 82, 150, 157}


def components(gold):
    """Evaluation only: if two questions share any labeled issuer, never separate them."""
    sets = [{p.split("_10K_")[0] for p in g} for g in gold]
    ids = {c: c for cs in sets for c in cs}
    for cs in sets:
        merge = {ids[c] for c in cs}
        for c in ids:
            if ids[c] in merge:
                ids[c] = min(merge)
    return np.array([ids[min(cs)] for cs in sets])


def paired(differences, groups, settings):
    """Paired cluster bootstrap and exact two-sided group sign-flip sensitivity check."""
    indices = [np.flatnonzero(groups == k) for k in sorted(set(groups))]
    delta = np.asarray(differences, dtype=float)
    sums = np.array([delta[idx].sum() for idx in indices])
    counts = np.array([len(idx) for idx in indices])
    rng = np.random.default_rng(settings["seed"])
    ix = rng.integers(len(counts), size=(settings["replicates"], len(counts)))
    lo, hi = np.percentile(sums[ix].sum(1) / counts[ix].sum(1), [2.5, 97.5])
    # NR has 16 connected components, so exhaustive enumeration is inexpensive.
    if len(counts) > 20:
        raise ValueError("Too many groups for exact sign flips")
    flips = np.zeros(1)
    for s in sums:
        flips = np.r_[flips + s, flips - s]
    return dict(
        n=len(delta),
        groups=len(counts),
        delta_pp=100 * float(delta.mean()),
        ci95_pp=[100 * float(lo), 100 * float(hi)],
        sign_flip_p=float((abs(flips) >= abs(sums.sum()) - 1e-10).mean()),
        gain=int((delta > 0).sum()),
        loss=int((delta < 0).sum()),
        tie=int((delta == 0).sum()),
    )


def write_table(path, rows):
    tmp = path.with_suffix(".partial")
    with tmp.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    publish(tmp, path)


def windows(cfg, keys, gold):
    """Build the frozen NR split from the annotation graph without cached group files."""
    nr = [k for k in keys if k.startswith("NR/")]
    groups = dict(zip(nr, components([gold[k] for k in nr]).tolist(), strict=True))
    dev, test = (set(cfg["split"][s]) for s in ("development", "confirmation"))
    if dev & test or dev | test != set(groups.values()):
        raise ValueError("Issuer components or frozen assignment changed")
    development = {k for k, g in groups.items() if g in dev}
    confirmation = set(nr) - development
    pilot = {f"NR/{i}" for i in PILOT}
    if (len(development), len(confirmation)) != (107, 106) or not pilot <= development:
        raise ValueError("Unexpected split or pilot coverage")
    scopes = dict(
        development=development, confirmation=confirmation, NR=set(nr), outside_pilot=set(nr) - pilot
    )
    for task, (_, count) in TASKS.items():
        selected = {key for key in keys if key.startswith(task + "/")}
        if len(selected) != count:
            raise ValueError(f"Missing queries in {task}")
        scopes[task] = selected
    return groups, {s: np.array([i for i, k in enumerate(keys) if k in part]) for s, part in scopes.items()}
