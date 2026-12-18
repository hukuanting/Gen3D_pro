"""Cross-material comparison of bibliography-only reporting models."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .study import HERE, ROUNDS, SOURCE, digest, evaluate, exact_bootstrap, fit, prepare, summarize
else:
    from study import HERE, ROUNDS, SOURCE, digest, evaluate, exact_bootstrap, fit, prepare, summarize


SEED = 20261212
MATERIALS = ("ssDNA", "ssRNA")


def material_partitions(frame):
    rows = frame.loc[frame.material.isin(MATERIALS)].copy()
    mixed = rows.groupby("pub").material.transform("nunique").gt(1)
    out = {}
    for group in MATERIALS:
        selected = rows.loc[~mixed & rows.material.eq(group)].copy()
        if selected.empty:
            raise ValueError("No eligible material group")
        selected["weight"] = 1 / selected.groupby("pub").pub.transform("size")
        out[group] = selected
    return out, int(rows.loc[mixed, "pub"].nunique())


def paired_interval(series, draws=20000):
    values = series.sort_index().to_numpy(dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Pairing requires identical publication IDs")
    rng = np.random.default_rng(SEED)
    means = rng.choice(values, size=(draws, len(values)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"difference": float(values.mean()), "lower": float(lo), "upper": float(hi)}


def run():
    parts, _ = prepare(SOURCE)
    train, mixed_train = material_partitions(parts["train"])
    evaluation, mixed_evaluation = material_partitions(parts["validation"])
    fitted = {(m, key): fit(train[m], ROUNDS[key]) for m in MATERIALS for key in ("R1", "R5")}
    report = {}
    for src, dest in [MATERIALS, MATERIALS[::-1]]:
        test = evaluation[dest]
        if set(test.pub) & (set(train[src].pub) | set(train[dest].pub)):
            raise ValueError("Evaluation publications overlap with development data")
        errors = {}
        for role, group in [("source", src), ("destination", dest)]:
            for key in ("R1", "R5"):
                _, errors[role + "_" + key] = evaluate(test, fitted[group, key](test))
        report[f"{src}_to_{dest}"] = {
            "test": summarize(test),
            "macro_brier": {k: float(v.mean()) for k, v in errors.items()},
            "paired_source_R5_minus": {
                k: paired_interval(errors["source_R5"] - v)
                for k, v in errors.items() if k != "source_R5"
            },
        }
    # Post-hoc contrasts on the original target cohort, separate from the transfer test.
    scores = {}
    for key, terms in ROUNDS.items():
        pred = fit(parts["train"], terms)(parts["test"])
        _, scores[key] = evaluate(parts["test"], pred)
    return {
        "exploratory": True,
        "endpoint": "availability of a positive numeric database field only",
        "source_sha256": digest(SOURCE.read_bytes()),
        "study_sha256": digest((HERE / "study.py").read_bytes()),
        "code_sha256": digest(Path(__file__).read_bytes()),
        "protocol_sha256": digest((HERE / "extension.md").read_bytes()),
        "seed": SEED, "bootstrap_draws_transfer": 20000,
        "mixed_publications_excluded": {"train": mixed_train, "validation": mixed_evaluation},
        "train": {k: summarize(v) for k, v in train.items()},
        "transfer": report,
        "post_hoc_thrombin_contrasts_minus_R1": {
            k: exact_bootstrap((v - scores["R1"]).to_numpy())
            for k, v in scores.items() if k != "R1"
        },
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False, sort_keys=True))
