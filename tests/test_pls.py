"""Tests for :mod:`semsim.analysis.pls`.

Each indicator is checked against the identity that defines it, computed here
by hand from the same data, so a slip in the vectorised code shows up as a
numeric mismatch rather than as a plausible-looking table.

Identities used
---------------
* **rho_C and AVE** (Fornell & Larcker, 1981) from the outer loadings:
  ``rho_C = (sum l)^2 / ((sum l)^2 + sum(1 - l^2))``, ``AVE = mean(l^2)``.
* **Alpha** on standardised items: ``k rbar / (1 + (k - 1) rbar)``.
* **HTMT** (Henseler, Ringle & Sarstedt, 2015): the mean heterotrait
  correlation over the geometric mean of the two mean monotrait correlations.
* **f^2 with one predictor** is ``R^2 / (1 - R^2)``; its inner VIF is 1.
* **Adjusted R^2** ``1 - (1 - R^2)(n - 1)/(n - k - 1)``.
* **Effects**: indirect is the product of the chain's paths and the total
  effect is direct plus indirect.
* **GoF** (Tenenhaus et al., 2005) ``sqrt(mean AVE * mean R^2)``.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from semsim.core import examples
from semsim.core.spec import ConstructRole, ModelSpec
from semsim.generation.engine import generate_dataset
from semsim.analysis import pls


N = 400


@pytest.fixture(scope="module")
def mediation():
    spec = examples.build("simple_mediation")
    data = generate_dataset(spec, n=N, seed=11).model_frame
    report = pls.analyse(spec, data, bootstrap=200, seed=3,
                         predict_repetitions=2)
    return spec, data, report


def _items(report, construct):
    outer = report.outer
    return outer[outer["construct"] == construct]


def test_every_indicator_table_is_filled(mediation):
    _spec, _data, report = mediation
    for key, frame in report.tables().items():
        assert isinstance(frame, pd.DataFrame) and not frame.empty, key
    assert report.converged
    assert report.bootstrap_samples == 200


def test_composite_reliability_and_ave_follow_from_the_loadings(mediation):
    _spec, _data, report = mediation
    for _i, row in report.reliability.iterrows():
        lam = _items(report, row["construct"])["loading"].to_numpy()
        s = lam.sum()
        assert row["rho_c"] == pytest.approx(s * s / (s * s + np.sum(1 - lam ** 2)),
                                             abs=1e-9)
        assert row["ave"] == pytest.approx(np.mean(lam ** 2), abs=1e-9)
        assert row["sqrt_ave"] == pytest.approx(math.sqrt(row["ave"]), abs=1e-9)
        fornell = report.fornell_larcker
        assert fornell.loc[row["construct"], row["construct"]] == pytest.approx(
            row["sqrt_ave"], abs=1e-9)


def test_alpha_is_the_standardised_alpha_of_the_items(mediation):
    spec, data, report = mediation
    frame = pls.prepare_frame(spec, data)
    for _i, row in report.reliability.iterrows():
        names = _items(report, row["construct"])["indicator"].tolist()
        R = frame[names].corr().to_numpy()
        k = len(names)
        rbar = (R.sum() - k) / (k * (k - 1))
        assert row["alpha"] == pytest.approx(k * rbar / (1 + (k - 1) * rbar),
                                             abs=1e-9)


def test_htmt_matches_the_hand_formula(mediation):
    spec, data, report = mediation
    frame = pls.prepare_frame(spec, data)
    R = frame.corr()
    names = {c: _items(report, c)["indicator"].tolist()
             for c in report.reliability["construct"]}

    def mono(cols):
        block = R.loc[cols, cols].to_numpy()
        return block[np.triu_indices(len(cols), 1)].mean()

    for a in names:
        for b in names:
            if a >= b:
                continue
            hetero = R.loc[names[a], names[b]].to_numpy().mean()
            expected = hetero / math.sqrt(mono(names[a]) * mono(names[b]))
            assert abs(report.htmt.loc[a, b]) == pytest.approx(abs(expected),
                                                               abs=1e-9)


def test_structural_identities(mediation):
    _spec, _data, report = mediation
    paths = report.paths.set_index(["source", "target"])
    r2 = report.r_squared.set_index("construct")
    # ENG has one predictor: f2 = R2 / (1 - R2) and its inner VIF is 1.
    eng = r2.loc["ENG", "r2"]
    assert paths.loc[("SAT", "ENG"), "f2"] == pytest.approx(eng / (1 - eng), rel=1e-6)
    vif = report.inner_vif.set_index(["source", "target"])
    assert vif.loc[("SAT", "ENG"), "vif"] == pytest.approx(1.0, abs=1e-9)
    # Adjusted R2 for PERF, two predictors.
    perf = r2.loc["PERF", "r2"]
    assert r2.loc["PERF", "r2_adj"] == pytest.approx(
        1 - (1 - perf) * (N - 1) / (N - 2 - 1), abs=1e-9)
    # Indirect is the product, total is direct plus indirect.
    a = paths.loc[("SAT", "ENG"), "beta"]
    b = paths.loc[("ENG", "PERF"), "beta"]
    c = paths.loc[("SAT", "PERF"), "beta"]
    assert report.indirect["indirect"].iloc[0] == pytest.approx(a * b, abs=1e-9)
    total = report.total_effects.set_index(["source", "target"])
    assert total.loc[("SAT", "PERF"), "total"] == pytest.approx(c + a * b, abs=1e-9)
    # GoF.
    aves = report.reliability["ave"].to_numpy()
    r2s = report.r_squared["r2"].to_numpy()
    assert report.gof == pytest.approx(math.sqrt(aves.mean() * r2s.mean()), abs=1e-9)


def test_predictive_relevance_is_reported_and_sensible(mediation):
    _spec, _data, report = mediation
    r2 = report.r_squared.set_index("construct")
    for construct in ("ENG", "PERF"):
        assert 0 < r2.loc[construct, "q2"] < r2.loc[construct, "r2"] + 0.05
    fit = report.model_fit.set_index("index")
    assert {"srmr", "d_uls", "d_g", "nfi", "rms_theta"} <= set(fit.index)


def test_the_bootstrap_is_reproducible_and_the_estimates_are_not_resampled(mediation):
    spec, data, report = mediation
    again = pls.analyse(spec, data, bootstrap=200, seed=3, predict_repetitions=0,
                        blindfolding_distance=0, fit_bootstrap=0)
    other = pls.analyse(spec, data, bootstrap=200, seed=4, predict_repetitions=0,
                        blindfolding_distance=0, fit_bootstrap=0)
    pd.testing.assert_series_equal(report.paths["sd"], again.paths["sd"])
    pd.testing.assert_series_equal(report.paths["beta"], other.paths["beta"])
    assert not np.allclose(report.paths["sd"], other.paths["sd"])


def test_the_point_estimate_matches_the_reported_paths(mediation):
    spec, data, report = mediation
    point = pls.point_estimate(spec, data)
    table = pls.path_pvalues(point).set_index(["source", "target"])
    paths = report.paths.set_index(["source", "target"])
    for key in paths.index:
        assert table.loc[key, "estimate" if "estimate" in table.columns else "beta"] \
            == pytest.approx(paths.loc[key, "beta"], abs=1e-9)


def test_a_single_item_construct_is_not_tested():
    spec = ModelSpec()
    spec.add_construct("A", label_ar="أ", label_en="A",
                       role=ConstructRole.INDEPENDENT, n_items=4, loading=0.8)
    spec.add_construct("S", label_ar="س", label_en="S",
                       role=ConstructRole.INDEPENDENT, n_items=1, loading=0.8)
    spec.add_construct("Y", label_ar="ص", label_en="Y",
                       role=ConstructRole.DEPENDENT, n_items=4, loading=0.8)
    spec.add_path("A", "Y", coefficient=0.4)
    spec.add_path("S", "Y", coefficient=0.3)
    spec.ensure_unique_item_names()
    data = generate_dataset(spec, n=250, seed=5).model_frame
    report = pls.analyse(spec, data, bootstrap=50, seed=1, predict_repetitions=0)
    single = _items(report, "S")
    assert len(single) == 1
    assert single["loading"].iloc[0] == pytest.approx(1.0, abs=1e-9)
    assert single[["t", "p", "ci_lo", "ci_hi"]].isna().all(axis=None)
    tested = _items(report, "A")
    assert tested["p"].notna().all()
