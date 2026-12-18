"""Invariant checks for the publication-only exploratory analysis."""
import itertools
import json

import numpy as np
import pandas as pd
import pytest

from scripts.reporting_bias import study
from scripts.reporting_bias.transfer import material_partitions, paired_interval


def test_publications_join_different_links_and_are_order_independent():
    keys = [
        study.ids("https://pubmed.ncbi.nlm.nih.gov/111/", ""),
        study.ids("https://www.ncbi.nlm.nih.gov/pubmed/111", "https://doi.org/10.1111/AB"),
        study.ids("", "doi:10.1111/ab"),
        study.ids("https://pubmed.ncbi.nlm.nih.gov/112/", ""),
        study.ids("", ""),
    ]
    pubs = study.publications(keys)
    assert pubs[0] == pubs[1] == pubs[2] != pubs[3]
    assert pubs[4] is None
    assert study.publications(keys[::-1])[::-1] == pubs


def test_brier_weights_and_repeated_rows():
    frame = pd.DataFrame({"pub": ["one", "two", "two", "two"], "observed": [1, 0, 0, 0]})
    scores, _ = study.evaluate(frame, np.zeros(4))
    assert scores["brier"] == .5
    assert scores["row_brier"] == .25
    with pytest.raises(ValueError):
        study.evaluate(frame, np.full(4, np.nan))


def test_unknown_journal_and_centering_use_train_only():
    train = pd.DataFrame({"journal": ["a", "b"], "weight": [1, 1], "year": [1998, 2000]})
    held = pd.DataFrame({"journal": ["z"], "year": [2001]})
    assert np.allclose(study.build_matrix(train, held, ["journal", "year"]), [[0, 0, 2]])
    with pytest.raises(ValueError):
        study.build_matrix(train, held, ["observed"])


def test_bootstrap_matches_ordered_enumeration():
    x = np.array([-0.2, 0.1, 0.3, 0.5])
    observed = study.exact_bootstrap(x)
    ordered = [np.mean(t) for t in itertools.product(x, repeat=len(x))]
    q = np.quantile(ordered, [.025, .975], method="inverted_cdf")
    assert np.allclose([observed["lower"], observed["upper"]], q)
    assert observed["resamples"] == len(ordered)
    with pytest.raises(ValueError):
        study.exact_bootstrap([])


def test_mixed_papers_excluded_and_weights_recomputed():
    sample = pd.DataFrame({"pub": list("aabbcd"), "material": ["ssDNA", "ssRNA", "ssDNA", "ssDNA", "ssRNA", "other"]})
    out, mixed = material_partitions(sample)
    assert mixed == 1
    assert out["ssDNA"].pub.tolist() == ["b", "b"]
    assert out["ssDNA"].weight.tolist() == [.5, .5]
    assert set(out["ssRNA"].pub) == {"c"}
    assert paired_interval(pd.Series([0.0, 0.0]), 10)["upper"] == 0


@pytest.mark.skipif(not study.SOURCE.exists(), reason="Local UTexas table unavailable")
def test_actual_split_reconciliation_and_input_privacy():
    parts, audit = study.prepare(study.SOURCE)
    total = sum(map(len, parts.values())) + audit["related_or_copublished_excluded"] + audit["no_identifier"]
    assert total == audit["source_rows"]
    for left, right in itertools.combinations(parts.values(), 2):
        assert set(left.pub).isdisjoint(right.pub)
    for frame in parts.values():
        assert np.allclose(frame.groupby("pub").weight.sum(), 1.0)
        assert set(frame) == {"pub", "year", "journal", "volume", "observed", "material", "weight"}
    assert not set(study.FIELDS) & {"Aptamer Sequence", "Binding Buffer/Conditions", "Citation"}
    # Selection uses only validation Brier and the declared tie breaker.
    run = study.run()
    assert run["validation_choice"] == min(
        run["rounds"], key=lambda k: (run["rounds"][k]["validation"]["brier"], k))
    assert not any(key in json.dumps(run) for key in ["pmid:", "doi:", "@"])
