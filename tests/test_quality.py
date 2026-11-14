"""Tests for quality targeting (:mod:`semsim.targeting.quality`) and for the
AI template's ``quality_target`` and ``project.seed`` fields.

The loop may move measurement (loadings), never the planned structure: a
failure the planned paths decide is reported with what would fix it, and the
delivered data must still look collected (no ceiling loadings, no identical
items).
"""

from __future__ import annotations

import numpy as np
import pytest

from semsim.analysis import pls
from semsim.core import examples
from semsim.core.spec import ConstructRole, ModelSpec, QualityLevel, QualityTargetSpec
from semsim.generation.engine import generate_dataset
from semsim.io import ai_template as ai
from semsim.io import project
from semsim.targeting import quality as q
from semsim.targeting.calibration import calibrate


def filled():
    document = ai.build_template()
    document["filled"] = True
    return document


def problems_of(document):
    with pytest.raises(ai.AiTemplateError) as caught:
        ai.from_payload(document)
    return {p.where: p for p in caught.value.problems}


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #


def test_quality_target_is_off_by_default():
    target = QualityTargetSpec()
    assert target.cb is QualityLevel.OFF and target.pls is QualityLevel.OFF
    assert not target.enabled
    assert not ModelSpec().quality_target.enabled


@pytest.mark.parametrize("approach", [q.CB, q.PLS])
def test_criteria_tighten_with_the_level(approach):
    acceptable = q.criteria(approach, QualityLevel.ACCEPTABLE)
    good = q.criteria(approach, QualityLevel.GOOD)
    excellent = q.criteria(approach, QualityLevel.EXCELLENT)
    for key in ("loading", "alpha", "ave"):
        assert acceptable[key] <= good[key] <= excellent[key], key
    assert excellent["htmt"] <= acceptable["htmt"]
    assert excellent["srmr"] <= acceptable["srmr"]


def test_published_cut_offs():
    # Hair et al. (2019): an outer loading of .708 explains half the variance.
    assert q.criteria(q.PLS, QualityLevel.GOOD)["loading"] == pytest.approx(0.708)
    # Hu & Bentler (1999): RMSEA .06 and CFI .95.
    good = q.criteria(q.CB, QualityLevel.GOOD)
    assert good["rmsea"] == pytest.approx(0.06) and good["cfi"] == pytest.approx(0.95)


def test_quality_target_survives_save_and_reopen():
    spec = examples.build("simple_mediation")
    spec.quality_target.cb = QualityLevel.EXCELLENT
    spec.quality_target.pls = QualityLevel.ACCEPTABLE
    spec.quality_target.pls_significance = False
    back = project.from_dict(project.to_dict(spec))
    assert back.quality_target.cb is QualityLevel.EXCELLENT
    assert back.quality_target.pls is QualityLevel.ACCEPTABLE
    assert back.quality_target.pls_significance is False


# --------------------------------------------------------------------------- #
# The AI template
# --------------------------------------------------------------------------- #


def test_template_reads_quality_and_seed():
    document = filled()
    document["project"]["seed"] = 123
    document["quality_target"] = {"cb": "excellent", "pls": "acceptable",
                                  "pls_significance": False}
    spec = ai.from_payload(document).spec
    assert spec.seed == 123
    assert spec.quality_target.cb is QualityLevel.EXCELLENT
    assert spec.quality_target.pls is QualityLevel.ACCEPTABLE
    assert spec.quality_target.pls_significance is False


def test_template_without_quality_section_leaves_it_off():
    document = filled()
    del document["quality_target"]
    assert not ai.from_payload(document).spec.quality_target.enabled


def test_template_refuses_an_unknown_level_and_a_bad_seed():
    document = filled()
    document["quality_target"]["cb"] = "perfect"
    document["project"]["seed"] = -5
    where = " ".join(problems_of(document))
    assert "quality_target" in where
    assert "seed" in where


def test_template_lists_the_choices_for_the_assistant():
    allowed = ai.build_template()["allowed_values"]
    assert allowed["quality_target.cb"] == ["off", "acceptable", "good", "excellent"]
    assert allowed["quality_target.pls"] == allowed["quality_target.cb"]
    assert "project.seed" in allowed


def test_the_same_seed_gives_the_same_data():
    document = filled()
    document["project"]["seed"] = 99
    spec = ai.from_payload(document).spec
    first = generate_dataset(spec, n=60).model_frame
    second = generate_dataset(spec, n=60).model_frame
    assert first.equals(second)
    spec.seed = 100
    assert not generate_dataset(spec, n=60).model_frame.equals(first)


# --------------------------------------------------------------------------- #
# The loop
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def template_run():
    spec = ai.from_payload(filled()).spec
    assert spec.quality_target.cb is QualityLevel.GOOD
    assert spec.quality_target.pls is QualityLevel.GOOD
    result = calibrate(spec, seed=7)
    return spec, result


def test_the_template_example_meets_good_quality_on_both_sides(template_run):
    _spec, result = template_run
    report = result.quality
    assert report is not None
    failed = report.table().query("verdict == 'fail'")
    assert report.passed(), failed.to_string()
    summary = report.summary()
    assert set(summary["approach"]) == {"CB-SEM", "PLS-SEM"}
    assert set(summary["verdict"]) == {"pass"}


def test_quality_keeps_the_planned_paths(template_run):
    _spec, result = template_run
    assert result.significance_ok
    table = result.pls_significance_table
    if not table.empty:
        assert set(table["verdict"]) == {"pass"}


def test_quality_data_still_look_collected(template_run):
    spec, result = template_run
    frame = result.dataset.model_frame
    report = pls.analyse(spec, frame, bootstrap=0, predict_repetitions=0,
                         blindfolding_distance=0, fit_bootstrap=0)
    # Survey items only: single-item controls load 1 by definition, and a
    # second-order block's indicators are its dimensions' scores.
    sizes = report.outer.groupby("construct")["indicator"].transform("size")
    outer = report.outer[(sizes > 1) & report.outer["indicator"].isin(frame.columns)]
    loadings = outer["loading"].abs().to_numpy()
    assert loadings.max() < 0.95
    assert loadings.std() > 0.02
    assert len(np.unique(np.round(loadings, 3))) > len(loadings) // 2
    items = frame[outer["indicator"].unique()]
    assert (items.nunique() > 2).all()
    assert (items.std() > 0.3).all()


def test_a_structural_failure_is_reported_not_forced():
    spec = ModelSpec(seed=3)
    spec.add_construct("A", label_ar="أ", label_en="A",
                       role=ConstructRole.INDEPENDENT, n_items=4, loading=0.78)
    spec.add_construct("B", label_ar="ب", label_en="B",
                       role=ConstructRole.DEPENDENT, n_items=4, loading=0.78)
    spec.add_path("A", "B", coefficient=0.95)
    spec.ensure_unique_item_names()
    spec.quality_target.pls = QualityLevel.GOOD
    result = calibrate(spec, n=300, seed=3)
    report = result.quality
    htmt = [c for c in report.failures() if c.criterion == "htmt"]
    assert htmt, report.table().to_string()
    assert not any(c.adjustable for c in htmt)
    assert any("HTMT_STRUCTURAL" in note for note in q.structural_notes(report))
    # The path the user planned is left where it was.
    assert spec.paths[0].coefficient == pytest.approx(0.95)
