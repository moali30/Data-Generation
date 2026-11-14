"""
Rules on combinations of demographic categories, and scattered shares.

A sample drawn from independent shares has respondents under 20 with a
doctorate, teenagers on an embassy's staff, and people who never travelled
needing an embassy abroad as often as those who did.  These tests pin down
that an impossible combination never appears, whatever the sampling scheme
or the regrouping by answers; that a rare one is rare and a common one
common; that every variable keeps its shares and every association its
strength; that the analysis counts the impossible cases; and that the
population's shares scatter around the round ones planned, unless quotas
are exact.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy import stats

from semsim.analysis.demographics import analyse
from semsim.core import examples
from semsim.core.associations import (
    FEASIBLE_GAP, chi_square, cramers_v, joint_model, rule_weights,
)
from semsim.core.spec import (
    AssociationStrength, DemographicKind, DemographicRole, GroupEffect,
    ModelSpec, RuleKind,
)
from semsim.core.validation import validate
from semsim.generation.demographics import draw_demographics
from semsim.generation.engine import generate_dataset
from semsim.generation.heterogeneity import realise_population
from semsim.io import ai_template, project

AGE = [("<20", 0.12), ("20-29", 0.30), ("30-39", 0.28), ("40-49", 0.18),
       ("50+", 0.12)]
EDUCATION = [("Secondary", 0.15), ("Diploma", 0.20), ("Bachelor", 0.40),
             ("Master", 0.17), ("PhD", 0.08)]
KIND = [("Citizen", 0.55), ("Embassy", 0.20), ("Ministry", 0.15),
        ("Other", 0.10)]
TRAVEL = [("Never", 0.30), ("Once", 0.25), ("2-3", 0.25), ("4+", 0.20)]
CONTACT = [("No", 0.70), ("Yes", 0.30)]


def model(*, rules: bool = True, exact: bool = False,
          significance: bool = False, variation: bool = False) -> ModelSpec:
    spec = examples.simple_mediation()
    spec.fit_target.enabled = False
    spec.noise.enabled = False
    spec.heterogeneity.enabled = variation
    spec.significance_target.enabled = significance
    spec.quota_exact = exact
    spec.add_demographic("Age", AGE, kind=DemographicKind.ORDINAL)
    spec.add_demographic("Education", EDUCATION, kind=DemographicKind.ORDINAL)
    spec.add_demographic("Kind", KIND)
    spec.add_demographic("Travel", TRAVEL, kind=DemographicKind.ORDINAL)
    spec.add_demographic("Contact", CONTACT)
    spec.add_demographic("Gender", [("Male", 0.6), ("Female", 0.4)])
    if rules:
        spec.add_demographic_rule("Age", ["<20"], "Education", ["Master", "PhD"])
        spec.add_demographic_rule("Kind", ["Embassy", "Ministry"], "Age", ["<20"])
        spec.add_demographic_rule("Travel", ["Never"], "Contact", ["Yes"],
                                  kind=RuleKind.RARE)
    return spec


def variable(spec: ModelSpec, name: str):
    return next(v for v in spec.demographics if v.name == name)


def code(spec: ModelSpec, name: str, label: str) -> int:
    labels = [c.label.en for c in variable(spec, name).categories]
    return labels.index(label) + 1


def impossible(spec: ModelSpec, frame) -> int:
    young = frame["Age"] == code(spec, "Age", "<20")
    degree = frame["Education"].isin([code(spec, "Education", "Master"),
                                      code(spec, "Education", "PhD")])
    staff = frame["Kind"].isin([code(spec, "Kind", "Embassy"),
                                code(spec, "Kind", "Ministry")])
    return int((young & degree).sum() + (young & staff).sum())


# --------------------------------------------------------------------------- #
# The population table
# --------------------------------------------------------------------------- #


def test_impossible_cells_are_empty_and_shares_hold():
    spec = model()
    joint = joint_model(spec)
    age, education, kind = (variable(spec, n) for n in ("Age", "Education", "Kind"))
    cells = joint.pair_table(age.id, education.id)
    assert cells[0, 3:].sum() == 0.0
    assert joint.pair_table(kind.id, age.id)[1:3, 0].sum() == 0.0
    assert cells.sum(axis=1) == pytest.approx([s for _c, s in AGE], abs=1e-8)
    assert cells.sum(axis=0) == pytest.approx([s for _c, s in EDUCATION], abs=1e-8)
    assert all(c.gap < FEASIBLE_GAP for c in joint.components)


def test_a_rare_combination_keeps_its_odds():
    spec = model()
    travel, contact = variable(spec, "Travel"), variable(spec, "Contact")
    cells = joint_model(spec).pair_table(travel.id, contact.id)
    # Never travelled against everyone else: the odds of contact fall by
    # the rare weight, the shares stay.
    never = cells[0]
    rest = cells[1:].sum(axis=0)
    ratio = (never[1] / never[0]) / (rest[1] / rest[0])
    assert ratio == pytest.approx(0.15, rel=0.05)
    assert cells.sum(axis=0) == pytest.approx([0.7, 0.3], abs=1e-8)


def test_a_common_combination_is_more_frequent():
    spec = model(rules=False)
    spec.add_demographic_rule("Travel", ["4+"], "Contact", ["Yes"],
                              kind=RuleKind.COMMON)
    travel, contact = variable(spec, "Travel"), variable(spec, "Contact")
    cells = joint_model(spec).pair_table(travel.id, contact.id)
    assert cells[3, 1] / cells[3].sum() > 0.45


def test_an_association_keeps_its_strength_beside_a_rule():
    spec = model()
    spec.add_demographic_association("Age", "Education",
                                     strength=AssociationStrength.MODERATE)
    age, education = variable(spec, "Age"), variable(spec, "Education")
    cells = joint_model(spec).pair_table(age.id, education.id)
    assert cells[0, 3:].sum() == 0.0
    assert cramers_v(cells) == pytest.approx(0.30, abs=0.03)


def test_rule_weights_follow_the_order_asked_for():
    spec = model()
    age, kind = variable(spec, "Age"), variable(spec, "Kind")
    forward = rule_weights(spec, kind.id, age.id)
    backward = rule_weights(spec, age.id, kind.id)
    assert np.array_equal(forward, backward.T)
    assert forward[1, 0] == 0.0 and forward[0, 0] == 1.0
    assert rule_weights(spec, kind.id, variable(spec, "Gender").id) is None


# --------------------------------------------------------------------------- #
# Generated data
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("exact", [False, True])
def test_no_respondent_holds_an_impossible_combination(exact):
    spec = model(exact=exact)
    for seed in range(6):
        frame = draw_demographics(spec, 500, seed)
        assert impossible(spec, frame) == 0, seed


def test_without_rules_the_impossible_happens():
    spec = model(rules=False)
    frame = draw_demographics(spec, 500, 1)
    assert impossible(spec, frame) > 0


def test_exact_quotas_are_met_with_rules():
    spec = model(exact=True)
    n = 400
    frame = draw_demographics(spec, n, 4)
    for name, categories in (("Age", AGE), ("Education", EDUCATION),
                             ("Kind", KIND), ("Travel", TRAVEL)):
        counts = np.bincount(frame[name], minlength=len(categories) + 1)[1:]
        shares = np.array([s for _c, s in categories])
        assert counts.sum() == n
        assert np.abs(counts - shares * n).max() <= 1, name


def test_the_critiques_checks_now_find_links():
    spec = model()
    frame = draw_demographics(spec, 600, 2)

    def p_value(a, b):
        return chi_square(frame[a].to_numpy(), frame[b].to_numpy(),
                          len(variable(spec, a).categories),
                          len(variable(spec, b).categories))[2]

    assert p_value("Age", "Education") < 0.05
    assert p_value("Age", "Kind") < 0.05
    never = frame["Travel"] == 1
    assert (frame["Contact"][never] == 2).mean() \
        < (frame["Contact"][~never] == 2).mean() / 2


def test_unlinked_columns_and_the_answers_do_not_move():
    plain = model(rules=False)
    ruled = model(rules=False)
    ruled.add_demographic_rule("Age", ["<20"], "Education", ["Master", "PhD"])
    before = generate_dataset(plain, n=300, seed=3)
    after = generate_dataset(ruled, n=300, seed=3)
    assert before.data.equals(after.data)
    for name in ("Kind", "Travel", "Contact", "Gender"):
        assert before.demographics[name].equals(after.demographics[name])


def test_regrouping_by_answers_never_makes_an_impossible_combination():
    spec = model(significance=True)
    kind = variable(spec, "Kind")
    kind.role = DemographicRole.COMPARISON
    spec.add_group_difference(kind, spec.constructs[0].id, size=GroupEffect.MEDIUM)
    age = variable(spec, "Age")
    for seed in range(4):
        dataset = generate_dataset(spec, n=400, seed=seed)
        frame = dataset.demographics
        assert impossible(spec, frame) == 0, seed
        table = analyse(spec, dataset).comparisons
        row = table[table["variable"] == "Kind"].iloc[0]
        assert row["p"] < 0.05, seed
    # The cross-table with age is exactly as drawn.
    drawn = draw_demographics(spec, 400, 3)
    final = generate_dataset(spec, n=400, seed=3).demographics
    assert np.array_equal(
        np.histogram2d(drawn["Kind"], drawn["Age"], bins=[4, 5])[0],
        np.histogram2d(final["Kind"], final["Age"], bins=[4, 5])[0])
    assert age.name in final.columns


def test_a_linked_comparison_variable_still_reaches_its_difference():
    spec = model()
    contact = variable(spec, "Contact")
    contact.role = DemographicRole.COMPARISON
    spec.add_group_difference(contact, spec.constructs[0].id, value=0.5,
                              size=GroupEffect.CUSTOM)
    ds = []
    for seed in range(8):
        dataset = generate_dataset(spec, n=800, seed=seed)
        row = analyse(spec, dataset).comparisons.iloc[0]
        ds.append(abs(row["effect_size"]))
    assert np.mean(ds) == pytest.approx(0.5, abs=0.12)


def test_the_model_knows_how_ruled_controls_correlate():
    spec = model(rules=False)
    age, kind = variable(spec, "Age"), variable(spec, "Kind")
    spec.add_demographic_rule("Kind", ["Embassy", "Ministry"], "Age", ["<20", "20-29"])
    for control in (age, kind):
        control.role = DemographicRole.CONTROL
        for term in control.terms():
            spec.add_control_path(control, spec.constructs[-1].id,
                                  term=term.key, coefficient=0.05)
    expanded = spec.expanded()
    names = {c.id: c.name for c in expanded.constructs if c.covariate}
    d = generate_dataset(spec, n=20000, seed=3).demographics
    checked = 0
    for covariance in expanded.latent_covariances:
        a, b = covariance.construct_a, covariance.construct_b
        if a in names and b in names and names[a].split("_")[0] != names[b].split("_")[0]:
            sample = np.corrcoef(d[names[a]], d[names[b]])[0, 1]
            assert covariance.correlation == pytest.approx(sample, abs=0.03)
            checked += 1
    assert checked == 3


def test_draws_are_reproducible_from_the_seed():
    spec = model(significance=True)
    spec.add_demographic_association("Age", "Education")
    one = draw_demographics(spec, 300, 9)
    two = draw_demographics(spec, 300, 9)
    assert one.equals(two)


def test_the_analysis_counts_impossible_cases():
    spec = model()
    dataset = generate_dataset(spec, n=400, seed=5)
    table = analyse(spec, dataset).associations
    pairs = {(a, b): n for a, b, n in table[["variable_a", "variable_b",
                                             "impossible_n"]].values}
    assert pairs[("Age", "Education")] == 0
    assert pairs[("Kind", "Age")] == 0
    assert np.isnan(pairs[("Travel", "Contact")])


# --------------------------------------------------------------------------- #
# Scattered shares
# --------------------------------------------------------------------------- #


def test_population_shares_scatter_around_the_plan():
    spec = model(rules=False, variation=True)
    moved = []
    for seed in range(40):
        population = realise_population(spec, seed)
        shares = np.array(variable(population, "Age").normalised_proportions())
        assert shares.sum() == pytest.approx(1.0)
        moved.append(shares[1] - 0.30)
    # A planned 30% share: SD sqrt(0.21 / 0.25) * 0.03, about 0.0275.
    assert np.std(moved) == pytest.approx(0.0275, rel=0.35)
    assert abs(np.mean(moved)) < 0.015


def test_exact_quotas_and_no_variation_leave_the_shares_alone():
    for spec in (model(rules=False, variation=True, exact=True),
                 model(rules=False, variation=False)):
        population = realise_population(spec, 3)
        assert variable(population, "Age").normalised_proportions() \
            == pytest.approx([s for _c, s in AGE])


def test_a_sample_no_longer_matches_the_round_shares_by_construction():
    spec = model(rules=False, variation=True)
    statistics = []
    for seed in range(30):
        frame = generate_dataset(spec, n=600, seed=seed).demographics
        counts = np.bincount(frame["Kind"], minlength=5)[1:]
        expected = np.array([s for _c, s in KIND]) * counts.sum()
        statistics.append(stats.chisquare(counts, expected)[0])
    # Under pure sampling the statistic averages its df (3); the scattered
    # population adds about n / (c + 1) times as much again.
    assert np.mean(statistics) > 5.0


def test_presets_carry_the_share_scatter():
    spec = ModelSpec()
    spec.heterogeneity.apply_preset("strong")
    assert spec.heterogeneity.share_sd == pytest.approx(0.05)
    assert spec.heterogeneity.preset_name() == "strong"
    spec.heterogeneity.share_sd = 0.07
    assert spec.heterogeneity.preset_name() == "custom"


# --------------------------------------------------------------------------- #
# Validation, files and the template
# --------------------------------------------------------------------------- #


def test_validation_catches_bad_and_empty_rules():
    spec = model(rules=False)
    spec.add_demographic_rule("Age", ["<20"], "Age", ["50+"])
    spec.add_demographic_rule("Age", [], "Education", ["PhD"])
    codes = {d.code for d in validate(spec)}
    assert {"RULE_BAD_VARIABLE", "RULE_NO_CATEGORIES"} <= codes


def test_validation_catches_a_category_nobody_can_be_in():
    spec = model(rules=False)
    spec.add_demographic_rule("Contact", ["Yes"], "Travel",
                              ["Never", "Once", "2-3", "4+"])
    assert "RULE_EMPTIES_CATEGORY" in {d.code for d in validate(spec)}


def test_validation_says_when_rules_cannot_hold():
    spec = model(rules=False)
    # Under 20 is 12% of the sample but may only hold secondary education,
    # which is 15%: fine.  Restrict it to a 5% category instead.
    spec.add_demographic("Tiny", [("Small", 0.05), ("Large", 0.95)])
    spec.add_demographic_rule("Age", ["<20"], "Tiny", ["Large"])
    codes = {d.code for d in validate(spec)}
    assert "RULES_CANNOT_HOLD" in codes
    frame = draw_demographics(spec, 400, 1)
    young = frame["Age"] == 1
    assert (frame["Tiny"][young] == 2).sum() == 0


def test_a_valid_model_with_rules_has_no_rule_problems():
    codes = {d.code for d in validate(model())}
    assert not {c for c in codes if c.startswith("RULE")}


def test_pruning_drops_rules_on_removed_variables_and_categories():
    spec = model()
    education = variable(spec, "Education")
    education.categories = education.categories[:4]          # PhD gone
    spec.demographics = [v for v in spec.demographics if v.name != "Kind"]
    spec.prune_demographic_rules()
    assert len(spec.demographic_rules) == 2
    first = spec.demographic_rules[0]
    assert first.second_categories == [education.categories[3].id]


def test_project_file_keeps_the_rules(tmp_path):
    spec = model()
    again = project.load(project.save(spec, tmp_path / "rules"))
    assert [(r.first, r.first_categories, r.second, r.second_categories, r.kind)
            for r in again.demographic_rules] \
        == [(r.first, r.first_categories, r.second, r.second_categories, r.kind)
            for r in spec.demographic_rules]
    assert again.heterogeneity.share_sd == spec.heterogeneity.share_sd


def filled(rules):
    payload = ai_template.build_template()
    payload["filled"] = True
    payload["demographics"]["rules"] = rules
    return payload


def test_template_reads_rules_by_either_label():
    spec = ai_template.from_payload(filled([
        {"between": ["Age", "Education"],
         "categories": [["Under 25"], ["دراسات عليا"]], "kind": "impossible"},
        {"between": ["Gender", "Sector"],
         "categories": [["female"], ["Public", "Mixed"]], "kind": "common"},
    ])).spec
    first, second = spec.demographic_rules
    assert first.kind is RuleKind.IMPOSSIBLE
    assert first.second_categories == [variable(spec, "Education").categories[1].id]
    assert second.kind is RuleKind.COMMON
    sector = variable(spec, "Sector")
    assert second.second_categories == [sector.categories[0].id,
                                        sector.categories[2].id]


@pytest.mark.parametrize("rules", [
    [{"between": ["Age"], "categories": [["Under 25"], []]}],
    [{"between": ["Age", "Nobody"], "categories": [["Under 25"], ["x"]]}],
    [{"between": ["Age", "Education"], "categories": [["Under 25"]]}],
    [{"between": ["Age", "Education"], "categories": [["Under 25"], ["PhD"]]}],
    [{"between": ["Age", "Education"],
      "categories": [["Under 25"], ["Postgraduate"]], "kind": "never"}],
])
def test_template_rejects_a_bad_rule(rules):
    with pytest.raises(ai_template.AiTemplateError) as info:
        ai_template.from_text(json.dumps(filled(rules)))
    assert any("rules" in p.where for p in info.value.problems)


def test_template_example_runs_with_its_rule():
    spec = ai_template.from_payload(ai_template.build_template()).spec
    assert spec.demographic_rules[0].kind is RuleKind.RARE
    dataset = generate_dataset(spec, n=300, seed=1)
    assert len(dataset.demographics) == 300


# --------------------------------------------------------------------------- #
# The screen
# --------------------------------------------------------------------------- #


@pytest.fixture
def window():
    from PySide6.QtWidgets import QApplication
    from semsim.ui import theme
    from semsim.ui.app import MainWindow
    from semsim.ui.i18n import translator
    app = QApplication.instance() or QApplication(["semsim-test"])
    translator.set_language("en")
    spec = model(rules=False)
    win = MainWindow(spec)
    theme.apply(app, theme.LIGHT, rtl=False)
    win.show()
    app.processEvents()
    yield win
    win.state._dirty = False
    win.close()
    app.processEvents()


def test_the_rules_card_adds_and_edits_a_rule(window):
    from PySide6.QtWidgets import QApplication
    from semsim.ui.pages.demographics import CategoryPicker
    page = window._pages[0]._demographics
    page._rule_list.add_button.click()
    QApplication.instance().processEvents()
    spec = window.state.spec
    assert len(spec.demographic_rules) == 1
    rule = spec.demographic_rules[0]
    assert rule.kind is RuleKind.IMPOSSIBLE
    pickers = page._rule_list.findChildren(CategoryPicker)
    assert len(pickers) == 2
    second = pickers[1]
    actions = second.menu().actions()
    actions[3].trigger()
    assert len(rule.second_categories) == 2
    assert "Master" in second.text()
    window.state.spec.demographics = [v for v in spec.demographics
                                      if v.name != "Education"]
    spec.prune_demographic_rules()
    assert not spec.demographic_rules
