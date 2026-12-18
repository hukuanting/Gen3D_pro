"""Publication-level negative controls for the presence of a numeric database field.

No molecular features, biological predictions or individual records are exported.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import warnings
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "01_raw_data/finetune/raw/utexas_aptamers.csv"
SALT = "reporting-v1-20261212"
FIELDS = {
    "Year of Paper": "year", "Link to PubMed Entry": "link",
    "Journal DOI": "doi", "Journals": "journal", "Target ": "target",
    "Kd (nM)": "value", "Serial Number": "serial",
    "Type of Nucleic Acid": "material",
}
ROUNDS = {
    "R1": (), "R2": ("year",), "R3": ("journal",), "R4": ("volume",),
    "R5": ("year", "journal", "volume"),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def ids(link, doi):
    pm = re.search(r"(?:pubmed/|pubmed\.ncbi\.nlm\.nih\.gov/)([0-9]+)", link, re.I)
    ref = re.search(r"10\.\d{4,9}/[^\s?#]+", unquote(doi).casefold())
    result = []
    if pm:
        result.append("pmid:" + pm[1])
    if ref:
        result.append("doi:" + ref[0])
    return result


def publications(keys):
    """Take the transitive closure of co-reported public identifiers."""
    parent = {}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for row in keys:
        for k in row:
            parent.setdefault(k, k)
            left, right = find(row[0]), find(k)
            parent[max(left, right)] = min(left, right)
    return [find(row[0]) if row else None for row in keys]


def prepare(source):
    raw = pd.read_csv(source, dtype=str, keep_default_na=False, encoding="utf-8-sig",
                      usecols=list(FIELDS)).rename(columns=FIELDS)
    raw = raw.apply(lambda x: x.str.strip())
    raw["pub"] = publications([ids(a, b) for a, b in zip(raw.link, raw.doi)])
    n_original = len(raw)
    raw = raw.dropna(subset=["pub"]).copy()
    numeric = pd.to_numeric(raw["value"], errors="coerce")
    raw["observed"] = (np.isfinite(numeric) & numeric.gt(0)).astype(float)
    raw["year"] = pd.to_numeric(raw.year, errors="raise")
    raw["journal"] = raw.journal.str.casefold().str.replace(r"\s+", " ", regex=True)
    raw["volume"] = np.log1p(raw.groupby("pub").pub.transform("size"))
    target = raw.target.str.casefold()
    all_related = target.str.contains("thrombin", regex=False)
    human = target.str.contains(r"(?<![a-z])thrombin(?![a-z])") & target.str.endswith(", human")
    blocked = raw.pub.isin(raw.loc[all_related, "pub"])
    val = raw.pub.map(lambda k: int(digest(f"{SALT}|{k}".encode()), 16) % 5 == 0)
    raw["set"] = np.select([human, blocked, val], ["test", "excluded", "validation"], default="train")
    repeated = raw.groupby(["pub", "serial"])["observed"].agg(["size", "nunique"])
    audit = {
        "source_rows": n_original, "no_identifier": n_original - len(raw),
        "related_or_copublished_excluded": int((blocked & ~human).sum()),
        "repeated_publication_serial_groups": int((repeated["size"] > 1).sum()),
        "discordant_repeated_groups": int((repeated["nunique"] > 1).sum()),
        "nonempty_but_not_positive_numeric": int((raw["value"].ne("") & raw.observed.eq(0)).sum()),
    }
    keep = ["year", "journal", "volume", "pub", "observed", "material"]
    parts = {s: raw.loc[raw["set"].eq(s), keep].copy().reset_index(drop=True)
             for s in ("train", "validation", "test")}
    if any(df.empty for df in parts.values()):
        raise ValueError("Empty partition")
    if sum(df.pub.nunique() for df in parts.values()) != pd.concat(parts.values()).pub.nunique():
        raise ValueError("Publication overlap")
    for df in parts.values():
        df["weight"] = 1 / df.groupby("pub").pub.transform("size")
    return parts, audit


def summarize(df):
    return {"rows": len(df), "publications": df.pub.nunique(),
            "positive_numeric_rows": int(df.observed.sum()),
            "row_rate": float(df.observed.mean()),
            "publication_mean_rate": float(df.groupby("pub")["observed"].mean().mean())}


def build_matrix(train, other, terms):
    """Fit all centering and category definitions on development training rows only."""
    blocks = []
    for term in terms:
        if term == "journal":
            levels = sorted(train.journal.unique())
            block = pd.get_dummies(pd.Categorical(other.journal, categories=levels), dtype=float)
            blocks.append(block.to_numpy())
        elif term in {"year", "volume"}:
            avg = np.average(train[term], weights=train.weight)
            sd = np.sqrt(np.average((train[term] - avg) ** 2, weights=train.weight))
            blocks.append(((other[term].to_numpy() - avg) / (sd or 1.0))[:, None])
        else:
            raise ValueError("Unapproved feature")
    return np.column_stack(blocks)


def fit(train, terms):
    if not terms:
        p = float(np.average(train.observed, weights=train.weight))
        return lambda other: np.full(len(other), p)
    estimator = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, tol=1e-9)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        estimator.fit(build_matrix(train, train, terms), train.observed, sample_weight=train.weight)
    return lambda other: estimator.predict_proba(build_matrix(train, other, terms))[:, 1]


def evaluate(frame, pred):
    y = frame.observed.to_numpy()
    if pred.shape != y.shape or not np.isfinite(pred).all() or ((pred < 0) | (pred > 1)).any():
        raise ValueError("Invalid reporting probabilities")
    p = np.clip(pred, 1e-12, 1 - 1e-12)
    table = pd.DataFrame({"pub": frame.pub.to_numpy(), "brier": (y - pred)**2,
                          "log_loss": -y*np.log(p) - (1-y)*np.log1p(-p),
                          "predicted_rate": pred})
    macro = table.groupby("pub", sort=True).mean()
    scores = macro.mean().to_dict()
    scores["row_brier"] = float(table.brier.mean())
    return scores, macro.brier


def exact_bootstrap(delta):
    """Percentiles over all n^n ordered publication resamples, counting multiplicities."""
    n = len(delta)
    if not 1 <= n <= 10:
        raise ValueError("Expected 1 to 10 held-out publications")
    if not np.isfinite(delta).all():
        raise ValueError("Unmatched or invalid paired results")

    def multiplicities(left, slots):
        if slots == 1:
            yield (left,)
            return
        for count in range(left + 1):
            for suffix in multiplicities(left - count, slots - 1):
                yield (count,) + suffix

    pairs = []
    for counts in multiplicities(n, n):
        mass = math.factorial(n) // math.prod(math.factorial(k) for k in counts)
        pairs.append((float(np.dot(counts, delta) / n), mass))
    pairs.sort()
    if sum(mass for _, mass in pairs) != n**n:
        raise RuntimeError("Resample mass mismatch")

    def quantile(numerator):
        total = 0
        for value, mass in pairs:
            total += mass
            if total * 40 >= numerator * n**n:
                return value
        raise RuntimeError("Invalid mass")

    return {"mean_difference": float(np.mean(delta)), "lower": quantile(1), "upper": quantile(39),
            "resamples": n**n, "distinct_count_patterns": len(pairs)}


def run(source=SOURCE):
    frames, audit = prepare(source)
    train, val, test = frames["train"], frames["validation"], frames["test"]
    models = {name: fit(train, terms) for name, terms in ROUNDS.items()}
    val_scores = {k: evaluate(val, model(val))[0] for k, model in models.items()}
    chosen = min(ROUNDS, key=lambda key: (val_scores[key]["brier"], key))
    test_scores = {k: evaluate(test, model(test)) for k, model in models.items()}
    delta = test_scores[chosen][1] - test_scores["R1"][1]
    ss = test[test.material.eq("ssDNA")].copy()
    ss_summary = summarize(ss) if len(ss) else None
    return {
        "protocol_sha256": digest((HERE / "protocol.md").read_bytes()),
        "source_sha256": digest(source.read_bytes()),
        "code_sha256": digest(Path(__file__).read_bytes()),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
        "endpoint": "positive numeric field recorded, not affinity or site identity",
        "salt": SALT, "audit": audit, "split": {k: summarize(f) for k, f in frames.items()},
        "test_ssDNA": ss_summary,
        "test_unseen_journal_rows": int((~test.journal.isin(train.journal)).sum()),
        "rounds": {key: {"terms": list(terms), "validation": val_scores[key],
                         "test": test_scores[key][0]} for key, terms in ROUNDS.items()},
        "validation_choice": chosen, "held_out_minus_constant_brier": exact_bootstrap(delta.to_numpy()),
        "test_publications_better_tied_worse": [int((delta < 0).sum()), int((delta == 0).sum()),
                                                int((delta > 0).sum())],
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False, sort_keys=True))
