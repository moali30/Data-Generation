"""
semsim.targeting.quality
========================
Quality targets: the generated data should pass the checks a reviewer applies
to a CB-SEM analysis (AMOS, lavaan) or a PLS-SEM one (SmartPLS), at the level
the researcher chose.

Three levers do the work, all inside the calibration loop
(:mod:`semsim.targeting.calibration`):

* the **population loadings** of the items, and of the dimensions of a
  second-order construct, move by the ratio between the cut-off and what the
  sample showed -- each item by its own ratio, so the spread of the loadings
  survives and no two items end up alike;
* the **reliability ceiling** pulls a block back when its items have become
  redundant (alpha, rho or composite reliability above .95, an outer VIF
  above its limit);
* the **injected misfit** is capped where every fit index of the level holds:
  analytically for CMIN/DF, CFI, TLI, IFI, NFI, GFI and AGFI, each of which
  is a function of the RMSEA, the sample size and the baseline chi-square,
  and empirically for SRMR and the PLS fit measures.

What only the planned paths decide -- HTMT, the inner VIF, Q2 -- is checked
and reported, never forced: making it pass would mean changing the
hypotheses.  The researcher is told which pair or which path is responsible.

References
----------
Fornell, C., & Larcker, D. F. (1981). Evaluating structural equation models
    with unobservable variables and measurement error. *Journal of Marketing
    Research*, 18(1), 39-50.
Hair, J. F., Black, W. C., Babin, B. J., & Anderson, R. E. (2019).
    *Multivariate Data Analysis* (8th ed.). Cengage.
Hair, J. F., Hult, G. T. M., Ringle, C. M., & Sarstedt, M. (2022). *A Primer
    on Partial Least Squares Structural Equation Modeling* (3rd ed.). Sage.
Henseler, J., Ringle, C. M., & Sarstedt, M. (2015). A new criterion for
    assessing discriminant validity in variance-based structural equation
    modeling. *Journal of the Academy of Marketing Science*, 43(1), 115-135.
Hu, L., & Bentler, P. M. (1999). Cutoff criteria for fit indexes in
    covariance structure analysis. *Structural Equation Modeling*, 6(1), 1-55.
Maiti, S. S., & Mukherjee, B. N. (1990). A note on distributional properties
    of the Joreskog-Sorbom fit indices. *Psychometrika*, 55(4), 721-726.
"""

from __future__ import annotations

import copy
import dataclasses
import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from semsim.core.spec import ModelSpec, QualityLevel, QualityTargetSpec

# --------------------------------------------------------------------------- #
# The cut-offs
# --------------------------------------------------------------------------- #

CB = "cb"
PLS = "pls"

#: CB-SEM cut-offs per level.  Loadings and second-order loadings are
#: completely standardised; ``reliability_max`` is the redundancy ceiling.
CB_CRITERIA: Dict[QualityLevel, Dict[str, float]] = {
    QualityLevel.ACCEPTABLE: dict(
        loading=0.50, second_order=0.50, alpha=0.70, cr=0.70, ave=0.50,
        reliability_max=0.95, htmt=0.90, cmin_df=5.0, cfi=0.90, tli=0.90,
        ifi=0.90, nfi=0.80, gfi=0.80, agfi=0.80, rmsea=0.08, srmr=0.10),
    QualityLevel.GOOD: dict(
        loading=0.60, second_order=0.60, alpha=0.70, cr=0.70, ave=0.50,
        reliability_max=0.95, htmt=0.85, cmin_df=3.0, cfi=0.95, tli=0.95,
        ifi=0.95, nfi=0.90, gfi=0.90, agfi=0.85, rmsea=0.06, srmr=0.08),
    QualityLevel.EXCELLENT: dict(
        loading=0.70, second_order=0.70, alpha=0.80, cr=0.80, ave=0.55,
        reliability_max=0.95, htmt=0.85, cmin_df=2.0, cfi=0.97, tli=0.97,
        ifi=0.97, nfi=0.95, gfi=0.93, agfi=0.90, rmsea=0.05, srmr=0.05),
}

#: PLS-SEM cut-offs per level (Hair et al., 2022).
PLS_CRITERIA: Dict[QualityLevel, Dict[str, float]] = {
    QualityLevel.ACCEPTABLE: dict(
        loading=0.60, alpha=0.60, rho_a=0.70, rho_c=0.70, ave=0.50,
        reliability_max=0.95, htmt=0.90, outer_vif=5.0, inner_vif=5.0,
        srmr=0.10, nfi=0.80, rms_theta=0.12, q2=0.0),
    QualityLevel.GOOD: dict(
        loading=0.708, alpha=0.70, rho_a=0.70, rho_c=0.70, ave=0.50,
        reliability_max=0.95, htmt=0.85, outer_vif=5.0, inner_vif=5.0,
        srmr=0.08, nfi=0.90, rms_theta=0.12, q2=0.0),
    QualityLevel.EXCELLENT: dict(
        loading=0.75, alpha=0.80, rho_a=0.80, rho_c=0.80, ave=0.60,
        reliability_max=0.95, htmt=0.85, outer_vif=3.0, inner_vif=3.0,
        srmr=0.06, nfi=0.90, rms_theta=0.12, q2=0.0),
}

#: criterion -> (comparison, family).  ">=" and ">" are floors, "<=" and "<"
#: ceilings.
_RULES: Dict[str, Tuple[str, str]] = {
    "loading": (">=", "indicator"),
    "second_order": (">=", "indicator"),
    "outer_vif": ("<", "indicator"),
    "alpha": (">=", "reliability"),
    "cr": (">=", "reliability"),
    "rho_a": (">=", "reliability"),
    "rho_c": (">=", "reliability"),
    "ave": (">=", "reliability"),
    "alpha_max": ("<=", "reliability"),
    "cr_max": ("<=", "reliability"),
    "rho_a_max": ("<=", "reliability"),
    "rho_c_max": ("<=", "reliability"),
    "fornell_larcker": (">", "validity"),
    "htmt": ("<", "validity"),
    "inner_vif": ("<", "structural"),
    "q2": (">", "structural"),
    "significance": ("=", "structural"),
    "cmin_df": ("<=", "fit"),
    "cfi": (">=", "fit"),
    "tli": (">=", "fit"),
    "ifi": (">=", "fit"),
    "nfi": (">=", "fit"),
    "gfi": (">=", "fit"),
    "agfi": (">=", "fit"),
    "rmsea": ("<=", "fit"),
    "srmr": ("<", "fit"),
    "srmr_saturated": ("<", "fit"),
    "rms_theta": ("<", "fit"),
}

#: What the planned paths alone decide; checked, never forced.
_STRUCTURAL = frozenset({"htmt", "inner_vif", "q2", "significance"})
#: Fit criteria the injected misfit controls.
_FIT = frozenset(k for k, (_c, family) in _RULES.items() if family == "fit")

#: Bounds on a population loading the loop may set.  Collected data seldom
#: show an item loading above .92.
LOADING_CAP = 0.92
LOADING_MIN = 0.30
#: Cap on a second-order loading: two dimensions of one construct correlate
#: at the product of their loadings, and above about .78 they stop passing
#: HTMT and Fornell-Larcker against each other.
SECOND_ORDER_CAP = 0.88
#: Largest move of one loading in one round, either way.
MAX_STEP_UP = 1.20
MAX_STEP_DOWN = 0.85
#: Each item aims this far beyond its cut-off, drawn per item so the items
#: do not all land on the same value.
MARGIN_RANGE = (0.025, 0.075)
#: Margin kept under a ceiling.
CEILING_MARGIN = 0.015
#: An AVE above this is not a plausible way to win a Fornell-Larcker
#: comparison; the correlation is then too strong for the constructs to be
#: told apart.
AVE_REACH = 0.80
#: Share of the analytic RMSEA bound the target may use; the realised RMSEA
#: scatters around its target.
RMSEA_SAFETY = 0.85
#: Below this the misfit is effectively zero.
RMSEA_FLOOR = 0.004


def criteria(approach: str, level: QualityLevel) -> Dict[str, float]:
    """The cut-offs of ``level`` for ``approach`` ("cb" or "pls")."""
    table = CB_CRITERIA if approach == CB else PLS_CRITERIA
    return dict(table.get(level, {}))


def _bilingual(en: str, ar: str) -> str:
    return f"{en} | {ar}"


# --------------------------------------------------------------------------- #
# Checks
# --------------------------------------------------------------------------- #


@dataclass
class Check:
    """One cut-off applied to one value."""

    approach: str
    criterion: str
    subject: str
    value: float
    threshold: float
    #: The construct an indicator belongs to, or the partner of a pair.
    owner: str = ""
    #: Spec ids the check speaks for: an item, a dimension or a block's items.
    ids: Tuple[str, ...] = ()
    #: Whether the loop may act on a failure.
    adjustable: bool = True
    note: str = ""

    @property
    def comparison(self) -> str:
        return _RULES.get(self.criterion, (">=", ""))[0]

    @property
    def family(self) -> str:
        return _RULES.get(self.criterion, (">=", ""))[1]

    @property
    def passed(self) -> bool:
        value, threshold = self.value, self.threshold
        if not (isinstance(value, (int, float)) and math.isfinite(value)):
            return True
        comparison = self.comparison
        if comparison == ">=":
            return value >= threshold - 1e-12
        if comparison == ">":
            return value > threshold
        if comparison == "<=":
            return value <= threshold + 1e-12
        if comparison == "<":
            return value < threshold
        return bool(value)


@dataclass
class QualityReport:
    """Every check of one dataset, for one or both approaches."""

    checks: List[Check] = field(default_factory=list)
    levels: Dict[str, QualityLevel] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    def failures(self, approach: Optional[str] = None,
                 adjustable_only: bool = False) -> List[Check]:
        return [c for c in self.checks
                if not c.passed
                and (approach is None or c.approach == approach)
                and (c.adjustable or not adjustable_only)]

    def passed(self, approach: Optional[str] = None) -> bool:
        return not self.failures(approach)

    @property
    def hard_failures(self) -> int:
        """Failures the loop can still do something about."""
        return len(self.failures(adjustable_only=True))

    def table(self) -> pd.DataFrame:
        rows = []
        for c in self.checks:
            rows.append({
                "approach": "CB-SEM" if c.approach == CB else "PLS-SEM",
                "family": c.family,
                "criterion": c.criterion,
                "subject": c.subject,
                "owner": c.owner,
                "value": c.value,
                "rule": f"{c.comparison} {_format(c.threshold)}"
                        if c.criterion != "significance" else c.note,
                "verdict": "pass" if c.passed else "fail",
                "adjusted": "yes" if c.adjustable else "no",
            })
        return pd.DataFrame(rows)

    def summary(self) -> pd.DataFrame:
        """Pass counts per approach and family."""
        rows = []
        for approach, level in self.levels.items():
            for family in ("indicator", "reliability", "validity",
                           "structural", "fit"):
                checks = [c for c in self.checks
                          if c.approach == approach and c.family == family]
                if not checks:
                    continue
                failed = sum(not c.passed for c in checks)
                rows.append({
                    "approach": "CB-SEM" if approach == CB else "PLS-SEM",
                    "level": level.value, "family": family,
                    "checks": len(checks), "failed": failed,
                    "verdict": "pass" if not failed else "fail",
                })
        return pd.DataFrame(rows)


def _format(value: float) -> str:
    if not math.isfinite(value):
        return ""
    return f"{value:g}"


# --------------------------------------------------------------------------- #
# Where things live in the spec
# --------------------------------------------------------------------------- #


@dataclass
class _Index:
    """Names and ids of the measured parts of a model."""

    item_id: Dict[str, str]                 # item name -> id
    block_items: Dict[str, List[str]]       # factor name -> item ids
    block_name: Dict[str, str]              # factor id -> name
    dimension_id: Dict[str, str]            # dimension name -> id
    hoc_dimensions: Dict[str, List[str]]    # HOC name -> dimension ids
    item_owner: Dict[str, str]              # item id -> factor name

    @classmethod
    def of(cls, spec: ModelSpec) -> "_Index":
        item_id: Dict[str, str] = {}
        block_items: Dict[str, List[str]] = {}
        block_name: Dict[str, str] = {}
        dimension_id: Dict[str, str] = {}
        hoc: Dict[str, List[str]] = {}
        owner: Dict[str, str] = {}
        for construct in spec.constructs:
            if construct.covariate:
                continue
            if construct.is_second_order:
                hoc[construct.name] = [d.id for d in construct.dimensions]
                block_name[construct.id] = construct.name
                for dimension in construct.dimensions:
                    dimension_id[dimension.name] = dimension.id
                    block_name[dimension.id] = dimension.name
                    block_items[dimension.name] = [it.id for it in dimension.items]
                    for it in dimension.items:
                        item_id[it.name] = it.id
                        owner[it.id] = dimension.name
            else:
                block_name[construct.id] = construct.name
                block_items[construct.name] = [it.id for it in construct.items]
                for it in construct.items:
                    item_id[it.name] = it.id
                    owner[it.id] = construct.name
        return cls(item_id, block_items, block_name, dimension_id, hoc, owner)

    def ids_of_block(self, name: str) -> Tuple[str, ...]:
        """Item ids of a first-order block, or dimension ids of a HOC."""
        if name in self.hoc_dimensions:
            return tuple(self.hoc_dimensions[name])
        return tuple(self.block_items.get(name, ()))


def measurement_view(spec: ModelSpec) -> ModelSpec:
    """The spec without the constructs that stand for control columns."""
    if not any(c.covariate for c in spec.constructs):
        return spec
    return dataclasses.replace(
        spec, constructs=[c for c in spec.constructs if not c.covariate])


class _AbsoluteLoadings:
    """An estimation's loadings with the sign of reverse-worded items removed.

    The model is fitted on the raw responses, where a reverse-worded item
    loads negatively; reliability and validity are read after recoding, where
    it loads positively.  Duck-typed for :func:`reliability.analyse`.
    """

    def __init__(self, estimation: Any) -> None:
        table = getattr(estimation, "loadings", None)
        if isinstance(table, pd.DataFrame) and "std" in table.columns:
            table = table.copy()
            table["std"] = pd.to_numeric(table["std"], errors="coerce").abs()
        self.loadings = table


def cb_validity(spec: ModelSpec, frame: pd.DataFrame, estimation: Any,
                *, htmt_threshold: float = 0.85,
                use_polychoric: bool = False) -> Any:
    """Reliability and validity of the data as a researcher would report them.

    Reverse-worded items are recoded first, as they are before alpha is
    computed in practice, and the model's loadings enter without their sign.
    """
    from semsim.analysis import reliability
    from semsim.analysis.pls import recode_reversed
    view = measurement_view(spec)
    recoded = recode_reversed(view, frame)
    return reliability.analyse(recoded, view, _AbsoluteLoadings(estimation),
                               use_polychoric=use_polychoric,
                               htmt_threshold=htmt_threshold)


# --------------------------------------------------------------------------- #
# CB-SEM
# --------------------------------------------------------------------------- #


def assess_cb(spec: ModelSpec, level: QualityLevel, *, estimation: Any,
              fit: Any, validity: Any,
              unreachable: Iterable[str] = ()) -> List[Check]:
    """CB-SEM checks of one fitted dataset.

    Parameters
    ----------
    spec : ModelSpec
        The model; control columns are ignored.
    level : QualityLevel
        The cut-offs to apply.
    estimation : EstimationResult
        The fitted model, for the standardised loadings.
    fit : FitIndices
        The fit indices of that model.
    validity : ValidityReport
        Alpha, composite reliability, AVE, Fornell-Larcker and HTMT, from
        :func:`cb_validity`.
    unreachable : iterable of str
        Fit criteria no misfit can satisfy at this sample size; they are
        reported but not acted on.
    """
    if level is QualityLevel.OFF:
        return []
    t = criteria(CB, level)
    index = _Index.of(spec)
    blocked = set(unreachable)
    checks: List[Check] = []

    # -- indicators -------------------------------------------------------- #
    table = getattr(estimation, "loadings", None)
    if isinstance(table, pd.DataFrame) and not table.empty:
        for _i, row in table.iterrows():
            item = str(row.get("lhs_id", ""))
            if item not in index.item_owner:
                continue
            value = abs(float(row.get("std", np.nan)))
            checks.append(Check(CB, "loading", str(row.get("item", item)), value,
                                t["loading"], owner=index.item_owner[item],
                                ids=(item,)))
    second = getattr(estimation, "second_order_loadings", None)
    hoc_loadings: Dict[str, List[float]] = {}
    if isinstance(second, pd.DataFrame) and not second.empty:
        for _i, row in second.iterrows():
            dimension = str(row.get("lhs_id", ""))
            hoc = str(row.get("source", ""))
            if hoc not in index.hoc_dimensions:
                continue
            value = abs(float(row.get("std", np.nan)))
            hoc_loadings.setdefault(hoc, []).append(value)
            checks.append(Check(CB, "second_order", str(row.get("target", "")),
                                value, t["second_order"], owner=hoc,
                                ids=(dimension,)))

    # -- reliability ------------------------------------------------------- #
    per_factor = list(getattr(validity, "per_factor", []) or [])
    for entry in per_factor:
        name = index.block_name.get(str(entry.factor_id))
        if name is None or name in index.hoc_dimensions:
            continue
        ids = index.ids_of_block(name)
        if entry.n_items < 2:
            continue
        for criterion, value in (("alpha", entry.cronbach_alpha),
                                 ("cr", entry.composite_reliability),
                                 ("ave", entry.ave)):
            checks.append(Check(CB, criterion, name, float(value), t[criterion],
                                ids=ids))
        for criterion, value in (("alpha_max", entry.cronbach_alpha),
                                 ("cr_max", entry.composite_reliability)):
            checks.append(Check(CB, criterion, name, float(value),
                                t["reliability_max"], ids=ids))
    for hoc, values in hoc_loadings.items():
        lam = np.clip(np.asarray(values, dtype=float), 0.0, 0.999)
        if lam.size < 2:
            continue
        cr = float(lam.sum() ** 2 / (lam.sum() ** 2 + np.sum(1.0 - lam ** 2)))
        ave = float(np.mean(lam ** 2))
        ids = index.ids_of_block(hoc)
        checks.append(Check(CB, "cr", hoc, cr, t["cr"], ids=ids))
        checks.append(Check(CB, "ave", hoc, ave, t["ave"], ids=ids))
        checks.append(Check(CB, "cr_max", hoc, cr, t["reliability_max"], ids=ids))

    # -- discriminant validity --------------------------------------------- #
    checks.extend(_cb_discriminant(validity, index, t))

    # -- global fit -------------------------------------------------------- #
    if fit is not None:
        for criterion, attribute in (("cmin_df", "chi_square_df_ratio"),
                                     ("cfi", "cfi"), ("tli", "tli"),
                                     ("ifi", "ifi"), ("nfi", "nfi"),
                                     ("gfi", "gfi"), ("agfi", "agfi"),
                                     ("rmsea", "rmsea"), ("srmr", "srmr")):
            value = float(getattr(fit, attribute, np.nan))
            checks.append(Check(CB, criterion, "model", value, t[criterion],
                                adjustable=criterion not in blocked,
                                note="unreachable" if criterion in blocked else ""))
    return checks


def _cb_discriminant(validity: Any, index: _Index,
                     t: Dict[str, float]) -> List[Check]:
    out: List[Check] = []
    per_factor = list(getattr(validity, "per_factor", []) or [])
    label_to_name: Dict[str, str] = {}
    sqrt_ave: Dict[str, float] = {}
    for entry in per_factor:
        name = index.block_name.get(str(entry.factor_id))
        if name is None:
            continue
        label_to_name[str(entry.factor_name)] = name
        sqrt_ave[name] = float(entry.sqrt_ave)
    phi = getattr(validity, "factor_correlations", None)
    if isinstance(phi, pd.DataFrame) and not phi.empty:
        labels = [str(x) for x in phi.index]
        values = phi.to_numpy(dtype=float)
        for a, label in enumerate(labels):
            name = label_to_name.get(label)
            if name is None or name not in sqrt_ave:
                continue
            best, partner = -1.0, ""
            for b, other in enumerate(labels):
                if b == a or not np.isfinite(values[a, b]):
                    continue
                if abs(values[a, b]) > best:
                    best, partner = abs(values[a, b]), label_to_name.get(other, other)
            if best < 0:
                continue
            out.append(Check(CB, "fornell_larcker", name, sqrt_ave[name], best,
                             owner=partner, ids=index.ids_of_block(name)))
    htmt = getattr(validity, "htmt", None)
    if isinstance(htmt, pd.DataFrame) and not htmt.empty:
        labels = [str(x) for x in htmt.index]
        values = htmt.to_numpy(dtype=float)
        for a in range(len(labels)):
            for b in range(a + 1, len(labels)):
                if not np.isfinite(values[a, b]):
                    continue
                first = label_to_name.get(labels[a], labels[a])
                second = label_to_name.get(labels[b], labels[b])
                out.append(Check(CB, "htmt", f"{first} ~ {second}",
                                 abs(float(values[a, b])), t["htmt"],
                                 owner=second, adjustable=False))
    return out


# --------------------------------------------------------------------------- #
# PLS-SEM
# --------------------------------------------------------------------------- #


def assess_pls(spec: ModelSpec, level: QualityLevel, report: Any, *,
               significance: Optional[pd.DataFrame] = None,
               unreachable: Iterable[str] = ()) -> List[Check]:
    """PLS-SEM checks of one analysed dataset.

    Parameters
    ----------
    spec : ModelSpec
        The model.
    level : QualityLevel
        The cut-offs to apply.
    report : PlsReport
        :func:`semsim.analysis.pls.analyse` of the data (the bootstrap is not
        needed for the checks).
    significance : pandas.DataFrame, optional
        Requested against realised significance of the paths
        (:func:`pls_significance`); one check per path.
    unreachable : iterable of str
        Fit criteria the misfit cannot satisfy; reported, not acted on.
    """
    if level is QualityLevel.OFF or report is None:
        return []
    from semsim.analysis import pls as pls_module
    t = criteria(PLS, level)
    index = _Index.of(spec)
    blocked = set(unreachable)
    design = report.point.design
    loc_of_column = {column: key for key, column in design.loc_column.items()}
    checks: List[Check] = []

    def kind_of(key: str) -> str:
        block = design.block(key)
        return block.kind if block is not None else ""

    measured = (pls_module.KIND_REFLECTIVE, pls_module.KIND_LOC,
                pls_module.KIND_HOC)

    # -- indicators -------------------------------------------------------- #
    outer = report.outer
    if isinstance(outer, pd.DataFrame) and not outer.empty:
        sizes = outer.groupby("construct")["indicator"].transform("size")
        for (_i, row), size in zip(outer.iterrows(), sizes):
            key = str(row["construct"])
            kind = kind_of(key)
            if kind not in measured or size < 2:
                continue
            column = str(row["indicator"])
            if kind == pls_module.KIND_HOC:
                dimension = loc_of_column.get(column, column)
                ids = ((index.dimension_id[dimension],)
                       if dimension in index.dimension_id else ())
                subject = dimension
            else:
                ids = ((index.item_id[column],) if column in index.item_id else ())
                subject = column
            checks.append(Check(PLS, "loading", subject, float(row["loading"]),
                                t["loading"], owner=key, ids=ids))
            checks.append(Check(PLS, "outer_vif", subject, float(row["vif"]),
                                t["outer_vif"], owner=key,
                                ids=index.ids_of_block(key)))

    # -- reliability ------------------------------------------------------- #
    rel = report.reliability
    if isinstance(rel, pd.DataFrame) and not rel.empty:
        for _i, row in rel.iterrows():
            key = str(row["construct"])
            if int(row.get("n_items", 0)) < 2:
                continue
            ids = index.ids_of_block(key)
            for criterion in ("alpha", "rho_a", "rho_c", "ave"):
                checks.append(Check(PLS, criterion, key, float(row[criterion]),
                                    t[criterion], ids=ids))
            for criterion in ("alpha", "rho_a", "rho_c"):
                checks.append(Check(PLS, f"{criterion}_max", key,
                                    float(row[criterion]), t["reliability_max"],
                                    ids=ids))

    # -- discriminant validity --------------------------------------------- #
    fl = report.fornell_larcker
    if isinstance(fl, pd.DataFrame) and not fl.empty:
        keys = [str(k) for k in fl.index]
        values = fl.to_numpy(dtype=float)
        for a, key in enumerate(keys):
            others = [(abs(values[a, b]), keys[b]) for b in range(len(keys))
                      if b != a and np.isfinite(values[a, b])]
            if not others or not np.isfinite(values[a, a]):
                continue
            best, partner = max(others)
            checks.append(Check(PLS, "fornell_larcker", key, float(values[a, a]),
                                float(best), owner=partner,
                                ids=index.ids_of_block(key)))
    htmt = report.htmt
    if isinstance(htmt, pd.DataFrame) and not htmt.empty:
        keys = [str(k) for k in htmt.index]
        values = htmt.to_numpy(dtype=float)
        for a in range(len(keys)):
            for b in range(a + 1, len(keys)):
                if np.isfinite(values[a, b]):
                    checks.append(Check(PLS, "htmt", f"{keys[a]} ~ {keys[b]}",
                                        abs(float(values[a, b])), t["htmt"],
                                        owner=keys[b], adjustable=False))

    # -- structural model -------------------------------------------------- #
    inner = report.inner_vif
    if isinstance(inner, pd.DataFrame) and not inner.empty:
        for _i, row in inner.iterrows():
            checks.append(Check(PLS, "inner_vif",
                                f"{row['source']} -> {row['target']}",
                                float(row["vif"]), t["inner_vif"],
                                owner=str(row["target"]), adjustable=False))
    r2 = report.r_squared
    if isinstance(r2, pd.DataFrame) and not r2.empty and "q2" in r2.columns:
        for _i, row in r2.iterrows():
            checks.append(Check(PLS, "q2", str(row["construct"]),
                                float(row["q2"]), t["q2"], adjustable=False))
    if significance is not None and not significance.empty:
        for _i, row in significance.iterrows():
            ok = row.get("requested") == row.get("realised")
            checks.append(Check(
                PLS, "significance", f"{row['source']} -> {row['target']}",
                float(row.get("p", np.nan)) if not ok else float("nan"),
                float("nan"), adjustable=False,
                note=f"requested {row.get('requested')}, "
                     f"p = {float(row.get('p', np.nan)):.4f}"))
            if not ok:
                # A finite value with no threshold fails by construction.
                checks[-1].value = 0.0

    # -- model fit --------------------------------------------------------- #
    fit = report.model_fit
    if isinstance(fit, pd.DataFrame) and not fit.empty:
        by_index = {str(r["index"]): r for _i, r in fit.iterrows()}
        if "srmr" in by_index:
            row = by_index["srmr"]
            checks.append(Check(PLS, "srmr_saturated", "saturated model",
                                float(row["saturated"]), t["srmr"],
                                adjustable="srmr" not in blocked))
            checks.append(Check(PLS, "srmr", "estimated model",
                                float(row["estimated"]), t["srmr"],
                                adjustable="srmr" not in blocked))
        if "nfi" in by_index:
            checks.append(Check(PLS, "nfi", "estimated model",
                                float(by_index["nfi"]["estimated"]), t["nfi"],
                                adjustable="nfi" not in blocked))
        if "rms_theta" in by_index:
            checks.append(Check(PLS, "rms_theta", "model",
                                float(by_index["rms_theta"]["saturated"]),
                                t["rms_theta"],
                                adjustable="rms_theta" not in blocked))
    for c in checks:
        if c.criterion in blocked and c.family == "fit":
            c.note = "unreachable"
    return checks


def pls_significance(point: Any, alpha: float) -> pd.DataFrame:
    """Requested against realised significance of every PLS path.

    The p-values come from :func:`semsim.analysis.pls.path_pvalues`, the
    regression standard errors on the construct scores, which track the
    bootstrap closely and cost nothing inside a loop.
    """
    from semsim.analysis import pls as pls_module
    table = pls_module.path_pvalues(point)
    requested = point.design.requested
    rows = []
    for _i, row in table.iterrows():
        key = (str(row["source"]), str(row["target"]))
        if key not in requested:
            continue
        p_value = float(row["p"])
        realised = ("significant" if np.isfinite(p_value) and p_value < alpha
                    else "not significant")
        wanted = "significant" if requested[key] else "not significant"
        rows.append({"source": key[0], "target": key[1],
                     "estimate": float(row["beta"]), "p": p_value,
                     "requested": wanted, "realised": realised,
                     "verdict": "pass" if wanted == realised else "fail"})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# One draw, both approaches
# --------------------------------------------------------------------------- #


def assess(spec: ModelSpec, target: QualityTargetSpec, *,
           estimation: Any = None, fit: Any = None, validity: Any = None,
           pls_report: Any = None, pls_paths: Optional[pd.DataFrame] = None,
           unreachable: Iterable[str] = ()) -> QualityReport:
    """Every check the chosen levels ask for."""
    report = QualityReport()
    blocked = set(unreachable)
    if target.cb is not QualityLevel.OFF and estimation is not None:
        report.levels[CB] = target.cb
        report.checks.extend(assess_cb(spec, target.cb, estimation=estimation,
                                       fit=fit, validity=validity,
                                       unreachable={k[3:] for k in blocked
                                                    if k.startswith("cb:")}))
    if target.pls is not QualityLevel.OFF and pls_report is not None:
        report.levels[PLS] = target.pls
        report.checks.extend(assess_pls(
            spec, target.pls, pls_report,
            significance=pls_paths if target.pls_significance else None,
            unreachable={k[4:] for k in blocked if k.startswith("pls:")}))
    return report


def assess_draw(spec: ModelSpec, target: QualityTargetSpec, frame: pd.DataFrame,
                estimation: Any, fit: Any, *, alpha: float = 0.05,
                htmt_threshold: float = 0.85,
                unreachable: Iterable[str] = ()) -> Tuple[QualityReport, Any]:
    """The checks of one draw inside the calibration loop.

    Returns the report and the PLS point estimate (``None`` when PLS is not
    targeted).  The PLS side runs without a bootstrap.
    """
    validity = None
    if target.cb is not QualityLevel.OFF and estimation is not None:
        try:
            validity = cb_validity(spec, frame, estimation,
                                   htmt_threshold=htmt_threshold)
        except Exception:
            validity = None
    pls_report = None
    pls_paths = None
    if target.pls is not QualityLevel.OFF:
        from semsim.analysis import pls as pls_module
        try:
            pls_report = pls_module.analyse(
                spec, frame, bootstrap=0, predict_repetitions=0,
                fit_bootstrap=0, htmt_threshold=htmt_threshold, alpha=alpha)
            pls_paths = pls_significance(pls_report.point, alpha)
        except Exception:
            pls_report = None
    report = assess(spec, target, estimation=estimation, fit=fit,
                    validity=validity, pls_report=pls_report,
                    pls_paths=pls_paths, unreachable=unreachable)
    return report, (pls_report.point if pls_report is not None else None)


def pls_paths_from_report(report: Any) -> pd.DataFrame:
    """Requested against realised significance from a bootstrapped report."""
    paths = getattr(report, "paths", None)
    if not isinstance(paths, pd.DataFrame) or paths.empty:
        return pd.DataFrame()
    rows = []
    for _i, row in paths.iterrows():
        requested = str(row.get("requested", "") or "")
        if not requested:
            continue
        realised = str(row.get("realised", "") or "")
        rows.append({"source": row["source"], "target": row["target"],
                     "estimate": float(row.get("beta", np.nan)),
                     "p": float(row.get("p", np.nan)),
                     "requested": requested, "realised": realised,
                     "verdict": "pass" if requested == realised else "fail"})
    return pd.DataFrame(rows)


def final_report(spec: ModelSpec, estimation: Any, fit: Any, validity: Any,
                 pls_report: Any) -> QualityReport:
    """The quality checks of the delivered data, with the full analyses.

    PLS significance is read from the bootstrap here, as SmartPLS reports it;
    criteria the sample size puts out of reach are reported as such.
    """
    target = spec.quality_target
    unreachable: Set[str] = set()
    if target.cb is not QualityLevel.OFF and fit is not None:
        _ceiling, unreachable = rmsea_ceiling(target.cb, fit)
    report = assess(spec, target, estimation=estimation, fit=fit,
                    validity=validity, pls_report=pls_report,
                    pls_paths=(pls_paths_from_report(pls_report)
                               if pls_report is not None else None),
                    unreachable=unreachable)
    report.notes = unreachable_notes(unreachable) + structural_notes(report)
    return report


# --------------------------------------------------------------------------- #
# The levers
# --------------------------------------------------------------------------- #


@dataclass
class Adjustment:
    """One change to the population, for the record."""

    kind: str          # "item_loading" | "second_order_loading" | "rmsea"
    subject: str
    before: float
    after: float
    reason: str


@dataclass
class QualityState:
    """What the loop has learned so far; carried across populations."""

    seed: int = 0
    #: Cumulative multipliers of population loadings, by item or dimension id.
    scale: Dict[str, float] = field(default_factory=dict)
    #: Direction of each id's last move and how often it reversed; a loading
    #: that keeps reversing is caught between two cut-offs and moves less.
    direction: Dict[str, int] = field(default_factory=dict)
    flips: Dict[str, int] = field(default_factory=dict)
    #: Per-id margin beyond a cut-off.
    margins: Dict[str, float] = field(default_factory=dict)
    #: Cap on the target RMSEA learned from SRMR and the PLS fit measures.
    misfit_cap: float = float("inf")
    #: Criteria no misfit can satisfy here, as "cb:gfi" / "pls:nfi".
    unreachable: Set[str] = field(default_factory=set)
    history: List[Adjustment] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def margin(self, key: str) -> float:
        if key not in self.margins:
            rng = np.random.default_rng(
                (self.seed * 1_000_003 + _stable_hash(key)) % (2 ** 32))
            self.margins[key] = float(rng.uniform(*MARGIN_RANGE))
        return self.margins[key]

    def cap(self, key: str, base: float) -> float:
        """This id's own ceiling, a little under ``base``, so that loadings
        pushed to their ceilings still differ."""
        spread = self.margin("cap:" + key) - MARGIN_RANGE[0]
        return base - 0.8 * spread

    def note(self, message: str) -> None:
        if message not in self.notes:
            self.notes.append(message)


def _stable_hash(text: str) -> int:
    value = 0
    for ch in text:
        value = (value * 131 + ord(ch)) % 2_147_483_647
    return value


def _rbar(value: float, k: int) -> float:
    """Mean inter-item correlation behind a reliability of ``value``."""
    value = min(max(value, 1e-4), 0.9999)
    return value / (k - (k - 1) * value) if k > 1 else value


def _reliability_factor(value: float, goal: float, k: int) -> float:
    """Loading multiplier that moves a reliability from ``value`` to ``goal``.

    Treats the block as tau-equivalent: reliability ``k r / (1 + (k-1) r)``
    with ``r`` the mean squared loading, so loadings scale with ``sqrt(r)``.
    """
    current, wanted = _rbar(value, max(k, 2)), _rbar(goal, max(k, 2))
    if current <= 0:
        return MAX_STEP_UP
    return math.sqrt(wanted / current)


def _vif_factor(value: float, goal: float, k: int) -> float:
    """Loading multiplier that brings the largest outer VIF to ``goal``."""
    k = max(k, 2)

    def vif(r: float) -> float:
        r2 = (k - 1) * r * r / (1.0 + (k - 2) * r)
        return 1.0 / max(1.0 - r2, 1e-6)

    def solve(target: float) -> float:
        lo, hi = 0.0, 0.999
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if vif(mid) < target:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    current, wanted = solve(value), solve(goal)
    if current <= 0:
        return 1.0
    return math.sqrt(wanted / current)


def plan_adjustments(report: QualityReport, state: QualityState,
                     block_sizes: Dict[str, int],
                     current: Optional[Dict[str, Tuple[str, float]]] = None
                     ) -> Dict[str, float]:
    """Loading multipliers for this round, by item or dimension id.

    Floors raise, ceilings lower.  A block-wide move is shared unevenly: the
    weakest items rise most and the strongest fall most, the way better and
    worse worded items differ, which keeps the loadings apart.  An item that
    fails its own floor is raised even when its block is too reliable as a
    whole, and every move is bounded so one unlucky sample cannot overturn
    the population.

    ``current`` maps ids to their present loadings (:func:`loadings_by_id`).
    """
    up: Dict[str, float] = {}
    down: Dict[str, float] = {}
    own_floor: Set[str] = set()
    current = current or {}

    def level(key: str) -> float:
        return abs(current.get(key, ("", 0.7))[1])

    def shares(ids: Sequence[str], weak_first: bool) -> List[float]:
        values = np.array([level(k) for k in ids], dtype=float)
        raw = (1.0 - values) if weak_first else values
        mean = float(np.mean(raw)) if raw.size else 1.0
        if mean <= 1e-9:
            return [1.0] * len(ids)
        return list(np.clip(raw / mean, 0.3, 2.5))

    def raise_(ids: Sequence[str], factor: float, single: bool = False) -> None:
        factor = min(max(factor, 1.0), MAX_STEP_UP)
        weights = [1.0] if single else shares(ids, weak_first=True)
        for key, w in zip(ids, weights):
            f = min(1.0 + (factor - 1.0) * w, MAX_STEP_UP)
            up[key] = max(up.get(key, 1.0), f)

    def lower(ids: Sequence[str], factor: float) -> None:
        factor = max(min(factor, 1.0), MAX_STEP_DOWN)
        for key, w in zip(ids, shares(ids, weak_first=False)):
            f = max(1.0 - (1.0 - factor) * w, MAX_STEP_DOWN)
            down[key] = min(down.get(key, 1.0), f)

    for check in report.failures(adjustable_only=True):
        if check.family == "fit" or not check.ids:
            continue
        criterion = check.criterion
        value, threshold = check.value, check.threshold
        if criterion in ("loading", "second_order"):
            key = check.ids[0]
            goal = threshold + state.margin(key)
            raise_(check.ids, goal / max(value, 0.15), single=True)
            own_floor.add(key)
        elif criterion in ("alpha", "cr", "rho_a", "rho_c"):
            k = block_sizes.get(check.subject, len(check.ids))
            goal = min(threshold + state.margin(check.subject), 0.93)
            raise_(check.ids, _reliability_factor(value, goal, k))
        elif criterion == "ave":
            goal = threshold + state.margin(check.subject)
            raise_(check.ids, math.sqrt(goal / max(value, 0.05)))
        elif criterion.endswith("_max"):
            k = block_sizes.get(check.subject, len(check.ids))
            goal = threshold - CEILING_MARGIN
            lower(check.ids, _reliability_factor(value, goal, k))
        elif criterion == "outer_vif":
            k = block_sizes.get(check.owner, len(check.ids))
            lower(check.ids, _vif_factor(value, threshold * 0.9, k))
        elif criterion == "fornell_larcker":
            goal_ave = (threshold + 0.03) ** 2
            if goal_ave > AVE_REACH:
                state.note(_bilingual(
                    f"FORNELL_LARCKER_STRUCTURAL: {check.subject} and "
                    f"{check.owner} correlate at {threshold:.2f}, so "
                    f"{check.subject} would need an AVE above {AVE_REACH} to "
                    "pass Fornell-Larcker. Weaken the path between them.",
                    f"معيار فورنيل-لاركر بنيوي: يرتبط {check.subject} و "
                    f"{check.owner} بمقدار {threshold:.2f}، فيحتاج "
                    f"{check.subject} إلى متوسط تباين مستخلص يتجاوز "
                    f"{AVE_REACH} لاجتياز المعيار. أضعف المسار بينهما."))
                continue
            ave = value ** 2
            raise_(check.ids, math.sqrt(goal_ave / max(ave, 0.05)))

    out: Dict[str, float] = {}
    for key in sorted(set(up) | set(down)):
        if key in own_floor or (up.get(key, 1.0) > 1.0
                                and down.get(key, 1.0) >= 1.0):
            factor = up.get(key, 1.0)
        elif key in down and key in up:
            # The block is both too weak somewhere and too strong as a
            # whole: hold it, and let the next sample decide.
            factor = 1.0
        else:
            factor = down.get(key, 1.0)
        if abs(factor - 1.0) <= 1e-4:
            continue
        sign = 1 if factor > 1.0 else -1
        if state.direction.get(key, sign) != sign:
            state.flips[key] = state.flips.get(key, 0) + 1
        state.direction[key] = sign
        # Halve the step each time this loading has reversed.
        factor = 1.0 + (factor - 1.0) * 0.5 ** state.flips.get(key, 0)
        out[key] = factor
    return {k: v for k, v in out.items() if abs(v - 1.0) > 1e-4}


def block_sizes(spec: ModelSpec) -> Dict[str, int]:
    index = _Index.of(spec)
    sizes = {name: len(ids) for name, ids in index.block_items.items()}
    sizes.update({name: len(ids) for name, ids in index.hoc_dimensions.items()})
    return sizes


def record_moves(spec: ModelSpec, moves: Dict[str, float], state: QualityState,
                 reasons: Dict[str, str]) -> List[Adjustment]:
    """Fold this round's multipliers into the state and log them."""
    current = loadings_by_id(spec)
    out: List[Adjustment] = []
    for key, factor in moves.items():
        before = current.get(key)
        if before is None:
            continue
        name, value = before
        cap = state.cap(key, SECOND_ORDER_CAP if name.startswith("dimension:")
                        else LOADING_CAP)
        after = abs(_scaled(value, factor, cap))
        if abs(after - abs(value)) < 1e-4:
            continue
        state.scale[key] = state.scale.get(key, 1.0) * (after / max(abs(value), 1e-6))
        kind = ("second_order_loading" if name.startswith("dimension:")
                else "item_loading")
        out.append(Adjustment(kind, name.split(":", 1)[1], abs(value), after,
                              reasons.get(key, "")))
    state.history.extend(out)
    return out


def loadings_by_id(spec: ModelSpec) -> Dict[str, Tuple[str, float]]:
    """id -> ("item:<name>" or "dimension:<name>", population loading)."""
    out: Dict[str, Tuple[str, float]] = {}
    for construct in spec.constructs:
        if construct.covariate:
            continue
        if construct.is_second_order:
            for dimension in construct.dimensions:
                out[dimension.id] = (f"dimension:{dimension.name}",
                                     float(dimension.second_order_loading))
                for it in dimension.items:
                    out[it.id] = (f"item:{it.name}", float(it.loading))
        else:
            for it in construct.items:
                out[it.id] = (f"item:{it.name}", float(it.loading))
    return out


def apply_scales(spec: ModelSpec, state: QualityState) -> ModelSpec:
    """A copy of ``spec`` with the learned loading multipliers applied."""
    if not state.scale:
        return spec
    out = copy.deepcopy(spec)
    for construct in out.constructs:
        if construct.covariate:
            continue
        dimensions = construct.dimensions if construct.is_second_order else []
        for dimension in dimensions:
            factor = state.scale.get(dimension.id)
            if factor is not None:
                dimension.second_order_loading = _scaled(
                    dimension.second_order_loading, factor,
                    state.cap(dimension.id, SECOND_ORDER_CAP))
        items = construct.all_items()
        for it in items:
            factor = state.scale.get(it.id)
            if factor is not None:
                it.loading = _scaled(it.loading, factor,
                                     state.cap(it.id, LOADING_CAP))
    return out


def _scaled(value: float, factor: float, cap: float = LOADING_CAP) -> float:
    """``value`` scaled within bounds; one already above the cap stays put
    when asked to rise and may only fall."""
    sign = -1.0 if value < 0 else 1.0
    size = abs(value)
    if factor > 1.0:
        if size >= cap:
            return value
        return sign * float(min(size * factor, cap))
    return sign * float(max(size * factor, LOADING_MIN))


def reasons_for(report: QualityReport) -> Dict[str, str]:
    """Which criteria moved each id, for the adjustment log."""
    out: Dict[str, List[str]] = {}
    for check in report.failures(adjustable_only=True):
        for key in check.ids:
            label = f"{'CB' if check.approach == CB else 'PLS'} {check.criterion}"
            out.setdefault(key, [])
            if label not in out[key]:
                out[key].append(label)
    return {k: ", ".join(v) for k, v in out.items()}


# --------------------------------------------------------------------------- #
# How much misfit the level allows
# --------------------------------------------------------------------------- #


def rmsea_ceiling(level: QualityLevel, fit: Any) -> Tuple[float, Set[str]]:
    """The largest RMSEA at which every CB fit cut-off of ``level`` holds.

    With ``chi2 = df (1 + (n - 1) RMSEA^2)`` the incremental indices become
    functions of the RMSEA: CMIN/DF ``<= r`` needs ``RMSEA^2 <= (r-1)/(n-1)``,
    CFI ``>= c`` needs ``RMSEA^2 <= (1-c)(chi2_b - df_b) / (df (n-1))``, and
    likewise for TLI, IFI and NFI.  GFI is approximately
    ``p / (p + 2 df (RMSEA^2 + 1/(n-1)))`` (Maiti & Mukherjee, 1990).

    Returns
    -------
    (ceiling, unreachable)
        ``unreachable`` names the indices no RMSEA satisfies at this sample
        size -- NFI and GFI are biased by ``n`` -- as "cb:nfi", "cb:gfi".
    """
    if level is QualityLevel.OFF or fit is None:
        return float("inf"), set()
    t = criteria(CB, level)
    try:
        n = float(fit.n)
        df = float(fit.df)
        chib = float(fit.baseline_chi_square)
        dfb = float(fit.baseline_df)
        p = float(getattr(fit, "n_items", 0) or getattr(fit, "p", 0))
    except (AttributeError, TypeError, ValueError):
        return float("inf"), set()
    if not (n > 2 and df > 0):
        return float("inf"), set()
    m = n - 1.0
    bounds: Dict[str, float] = {"rmsea": t["rmsea"] ** 2}
    bounds["cmin_df"] = (t["cmin_df"] - 1.0) / m
    if math.isfinite(chib) and chib > dfb > 0:
        bounds["cfi"] = (1.0 - t["cfi"]) * (chib - dfb) / (df * m)
        bounds["tli"] = (1.0 - t["tli"]) * (chib / dfb - 1.0) / m
        if chib > df:
            bounds["ifi"] = (1.0 - t["ifi"]) * (chib - df) / (df * m)
        bounds["nfi"] = ((1.0 - t["nfi"]) * chib / df - 1.0) / m
    if p > 0:
        moments = p * (p + 1.0) / 2.0
        g = t["gfi"]
        bounds["gfi"] = p * (1.0 - g) / (2.0 * g * df) - 1.0 / m
        g_from_agfi = 1.0 - (1.0 - t["agfi"]) * df / moments
        if 0 < g_from_agfi < 1:
            bounds["agfi"] = (p * (1.0 - g_from_agfi) / (2.0 * g_from_agfi * df)
                              - 1.0 / m)
    unreachable = {f"cb:{k}" for k, v in bounds.items() if v <= 0}
    reachable = [v for v in bounds.values() if v > 0]
    ceiling = math.sqrt(min(reachable)) if reachable else 0.0
    return ceiling, unreachable


def learn_misfit(report: QualityReport, realised_rmsea: float,
                 state: QualityState) -> None:
    """Tighten the RMSEA cap from the fit measures that failed empirically.

    SRMR, rms_theta and the PLS NFI have no closed form in the RMSEA; the
    cap moves down by the share of the misfit they would have to lose.  When
    the misfit is already nil and they still fail, sampling alone is
    responsible and the criterion is marked unreachable.
    """
    factors: List[float] = []
    for check in report.failures(adjustable_only=True):
        if check.family != "fit":
            continue
        prefix = f"{check.approach}:"
        name = "srmr" if check.criterion == "srmr_saturated" else check.criterion
        if check.criterion in ("srmr", "srmr_saturated", "rms_theta", "rmsea"):
            factor = 0.9 * check.threshold / max(check.value, 1e-6)
        elif check.criterion in ("cmin_df",):
            continue    # analytic
        else:
            factor = 0.9 * (1.0 - check.threshold) / max(1.0 - check.value, 1e-6)
        if (check.approach == CB and check.criterion in
                ("cfi", "tli", "ifi", "nfi", "gfi", "agfi")):
            # Analytic, but the approximation can be off; nudge as well.
            factor = max(factor, 0.85)
        if not math.isfinite(realised_rmsea) or realised_rmsea <= RMSEA_FLOOR:
            state.unreachable.add(prefix + name)
            continue
        factors.append(float(np.clip(factor, 0.4, 0.92)))
    if factors and math.isfinite(realised_rmsea):
        cap = realised_rmsea * min(factors)
        state.misfit_cap = min(state.misfit_cap, cap)


def unreachable_notes(unreachable: Iterable[str]) -> List[str]:
    """One sentence per criterion the sample size puts out of reach."""
    out = []
    for key in sorted(set(unreachable)):
        approach, criterion = key.split(":", 1)
        name = criterion.upper()
        side = "CB-SEM" if approach == CB else "PLS-SEM"
        out.append(_bilingual(
            f"QUALITY_UNREACHABLE: {side} {name} cannot reach the chosen level "
            "at this sample size and model size even with no misfit at all; "
            "it is reported, not forced.",
            f"جودة غير قابلة للتحقيق: مؤشر {name} في {side} لا يبلغ المستوى "
            "المختار مع هذا الحجم من العينة والنموذج حتى دون أي سوء مطابقة؛ "
            "يُعرض كما هو دون فرضه."))
    return out


def structural_notes(report: QualityReport) -> List[str]:
    """Failures the planned paths decide, with what would fix them."""
    out = []
    for check in report.failures():
        if check.adjustable:
            continue
        side = "CB-SEM" if check.approach == CB else "PLS-SEM"
        if check.criterion == "htmt":
            out.append(_bilingual(
                f"HTMT_STRUCTURAL: {side} HTMT of {check.subject} is "
                f"{check.value:.3f} (cut-off {check.threshold:g}). It follows "
                "the planned correlation between the two constructs; weaken "
                "the path or correlation between them to pass.",
                f"HTMT بنيوي: قيمة HTMT في {side} للزوج {check.subject} تساوي "
                f"{check.value:.3f} (الحد {check.threshold:g}). وهي ناتجة عن "
                "الارتباط المخطط بين المتغيرين؛ أضعف المسار أو الارتباط "
                "بينهما لاجتياز المعيار."))
        elif check.criterion == "inner_vif":
            out.append(_bilingual(
                f"INNER_VIF_STRUCTURAL: {side} inner VIF of {check.subject} is "
                f"{check.value:.2f} (cut-off {check.threshold:g}); the "
                "predictors of this construct are planned to correlate too "
                "strongly.",
                f"VIF داخلي بنيوي: قيمة VIF الداخلية في {side} للمسار "
                f"{check.subject} تساوي {check.value:.2f} (الحد "
                f"{check.threshold:g})؛ أي أن منبئات هذا المتغير مخطط لها أن "
                "ترتبط بقوة زائدة."))
        elif check.criterion == "q2":
            out.append(_bilingual(
                f"Q2_STRUCTURAL: {side} Q2 of {check.subject} is "
                f"{check.value:.3f}; its predictors explain too little of it.",
                f"Q2 بنيوي: قيمة Q2 في {side} للمتغير {check.subject} تساوي "
                f"{check.value:.3f}؛ أي أن منبئاته تفسر القليل منه."))
    return out


__all__ = [
    "CB", "PLS", "CB_CRITERIA", "PLS_CRITERIA", "criteria", "Check",
    "QualityReport", "QualityState", "Adjustment", "measurement_view",
    "cb_validity", "assess_cb", "assess_pls", "pls_significance", "assess",
    "assess_draw", "plan_adjustments", "record_moves", "apply_scales",
    "rmsea_ceiling", "learn_misfit", "unreachable_notes", "structural_notes",
    "block_sizes", "reasons_for", "loadings_by_id", "final_report",
    "pls_paths_from_report",
]
