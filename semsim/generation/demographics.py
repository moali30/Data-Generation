"""
semsim.generation.demographics
==============================
Assign demographic categories to simulated respondents.

Two sampling schemes are offered, because they answer different questions.
*Quota sampling* fills every category to its exact share, so a 60/40 design at
``n = 300`` yields 180 and 120 cases, which is what a researcher running a
quota design reports.  *Weighted random sampling* draws each respondent
independently with the shares as weights, so the realised split varies from
sample to sample the way it does under probability sampling.

Assignments for different variables are independent unless the researcher
links them, by an association or by a rule on their categories.  Each group
of linked variables is drawn together from its population joint table (see
:func:`semsim.core.associations.joint_model`), so age goes with experience
the way it does in a real sample and nobody under 20 holds a doctorate.
When significance targeting is on, the group is redrawn until each
chi-square test is significant or not as asked.  With exact quotas, the draw
is then brought onto every variable's quota by moving the fewest respondents
to the categories their other answers make most likely, never into an
impossible combination.  Every draw comes from a stream of its own, so adding
a demographic variable never changes the questionnaire answers of a model
that gains no control path, and linking two variables never changes the
others.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from semsim.core.associations import (
    JointComponent, JointModel, chi_square, joint_model, valid_associations,
)
from semsim.core.errors import SpecificationError
from semsim.core.spec import DemographicRole, DemographicVariable, ModelSpec

#: Mixed into the seed so demographics draw from their own random stream.
_STREAM = 104729

#: Most redraws spent on making the associations' significance match.
MAX_ATTEMPTS = 200

__all__ = ["allocate_quota", "draw_categories", "draw_demographics",
           "demographic_stream", "DemographicDraw", "draw_demographics_jointly",
           "MAX_ATTEMPTS"]


@dataclass
class DemographicDraw:
    """Drawn demographic columns and the joint tables behind linked ones.

    Attributes
    ----------
    frame : pandas.DataFrame
        The columns :func:`draw_demographics` returns.
    joint : JointModel
        The population joint table of every group of linked variables.
    notes : list of str
        Bilingual remarks for the run's warnings.
    """

    frame: pd.DataFrame
    joint: JointModel = field(default_factory=JointModel)
    notes: List[str] = field(default_factory=list)


def demographic_stream(seed: int) -> np.random.Generator:
    """The random stream demographics use for a given run seed.

    Parameters
    ----------
    seed : int
        The run's seed.

    Returns
    -------
    numpy.random.Generator
        A generator independent of the one that draws the item responses.

    References
    ----------
    O'Neill, M. E. (2014). PCG: A family of simple fast space-efficient
        statistically good algorithms for random number generation. Harvey
        Mudd College Technical Report HMC-CS-2014-0905.
    """
    return np.random.default_rng([abs(int(seed)), _STREAM])


def allocate_quota(shares: List[float], n: int) -> np.ndarray:
    """Whole-number category counts closest to the requested shares.

    Uses the largest-remainder method: every category gets the integer part of
    its quota, and the cases left over go to the largest fractional parts.

    Parameters
    ----------
    shares : list of float
        Category shares, summing to one.
    n : int
        Sample size.

    Returns
    -------
    numpy.ndarray
        Integer counts summing to ``n``.

    References
    ----------
    Balinski, M. L., & Young, H. P. (2001). *Fair Representation: Meeting the
        Ideal of One Man, One Vote* (2nd ed.). Brookings Institution Press.
    """
    quotas = np.asarray(shares, dtype=float) * int(n)
    # Rounding first keeps 0.07 * 100 == 7.000000000000001 from counting as a
    # fractional part that competes for a leftover case.
    quotas = np.round(quotas, 9)
    counts = np.floor(quotas).astype(int)
    leftover = int(n) - int(counts.sum())
    if leftover > 0:
        order = np.argsort(-(quotas - counts), kind="stable")
        counts[order[:leftover]] += 1
    return counts


def draw_categories(variable: DemographicVariable, n: int,
                    rng: np.random.Generator, *, exact: bool) -> np.ndarray:
    """Category codes ``1..k`` for ``n`` respondents.

    Parameters
    ----------
    variable : DemographicVariable
        The variable to assign.
    n : int
        Sample size.
    rng : numpy.random.Generator
        Source of randomness.
    exact : bool
        Fill exact quotas when ``True``; draw with weights when ``False``.

    Returns
    -------
    numpy.ndarray
        Length-``n`` integer codes in random order.

    References
    ----------
    Moser, C. A. (1952). Quota sampling. *Journal of the Royal Statistical
        Society, Series A*, 115(3), 411-423.
    """
    shares = variable.normalised_proportions()
    k = len(shares)
    if exact:
        counts = allocate_quota(shares, n)
        codes = np.repeat(np.arange(1, k + 1), counts)
        return rng.permutation(codes)
    return rng.choice(np.arange(1, k + 1), size=int(n), p=shares)


def _fit_quotas(codes: np.ndarray, table: np.ndarray,
                quotas: Sequence[np.ndarray], rng: np.random.Generator) -> bool:
    """Move respondents between categories until every quota is filled.

    Only one column changes at a time, so filling one variable's quota never
    unsettles another's.  Each move takes a respondent from a category over
    its quota to one under it, chosen with weights given by how much more
    likely the new combination is than the old, and never into a combination
    the table rules out.

    Parameters
    ----------
    codes : numpy.ndarray
        ``n x m`` codes ``1..k`` of the group's variables; changed in place.
    table : numpy.ndarray
        The group's joint table.
    quotas : sequence of numpy.ndarray
        Each variable's category counts.
    rng : numpy.random.Generator
        Picks among the possible moves.

    Returns
    -------
    bool
        ``False`` when some quota cannot be filled without an impossible
        combination.
    """
    met = True
    n, m = codes.shape
    for j in range(m):
        target = np.asarray(quotas[j], dtype=int)
        k = target.size
        for _ in range(n * k + 1):
            counts = np.bincount(codes[:, j] - 1, minlength=k)
            surplus = counts - target
            if not surplus.any():
                break
            over = np.flatnonzero(surplus > 0)
            under = np.flatnonzero(surplus < 0)
            rows = np.flatnonzero(np.isin(codes[:, j] - 1, over))
            index = [codes[rows, a] - 1 for a in range(m)]
            own = table[tuple(index)]
            weights = np.empty((rows.size, under.size))
            for position, category in enumerate(under):
                moved = list(index)
                moved[j] = np.full(rows.size, category)
                weights[:, position] = table[tuple(moved)]
            weights /= np.maximum(own, 1e-300)[:, None]
            total = float(weights.sum())
            if total <= 0.0:
                met = False
                break
            pick = int(rng.choice(weights.size, p=(weights / total).ravel()))
            row, position = divmod(pick, under.size)
            codes[rows[row], j] = under[position] + 1
    return met


def _draw_component(spec: ModelSpec, component: JointComponent, n: int,
                    seed: int, position: int
                    ) -> "tuple[Dict[str, np.ndarray], List[str]]":
    """Codes of one group of linked variables, drawn from its joint table."""
    variables = {v.id: v for v in spec.demographics}
    group = [variables[vid] for vid in component.ids]
    rng = np.random.default_rng([abs(int(seed)), _STREAM, 1, int(position)])
    flat = component.table.ravel()
    flat = flat / flat.sum()
    associations = [a for a in valid_associations(spec)
                    if a.first in component.ids and a.second in component.ids]
    quotas = ([allocate_quota(v.normalised_proportions(), n) for v in group]
              if spec.quota_exact else None)
    attempts = (MAX_ATTEMPTS if spec.significance_target.enabled and associations
                else 1)
    alpha = float(spec.significance_target.alpha)
    notes: List[str] = []
    best = None
    quotas_met = True
    for _ in range(attempts):
        cells = rng.choice(flat.size, size=int(n), p=flat)
        codes = np.column_stack(np.unravel_index(cells, component.table.shape)) + 1
        if quotas is not None:
            quotas_met = _fit_quotas(codes, component.table, quotas, rng)
        hits = 0
        for association in associations:
            first = component.ids.index(association.first)
            second = component.ids.index(association.second)
            test = chi_square(codes[:, first], codes[:, second],
                              len(group[first].categories),
                              len(group[second].categories))
            if test is None or (test[2] < alpha) == association.wants_significance:
                hits += 1
        if best is None or hits > best[0]:
            best = (hits, codes, quotas_met)
        if hits == len(associations):
            break
    hits, codes, quotas_met = best
    names = ", ".join(v.name for v in group)
    if attempts > 1 and hits < len(associations):
        notes.append(
            "ASSOCIATION_SIGNIFICANCE: not every association between the "
            "demographic variables reached the significance asked of it in "
            "this sample; a larger sample or a stronger association would. | "
            "لم تصل كل الارتباطات بين المتغيرات الديموغرافية إلى الدلالة "
            "المطلوبة في هذه العينة؛ عينة أكبر أو ارتباط أقوى يحقق ذلك.")
    if not quotas_met:
        notes.append(
            f"QUOTAS_AND_RULES: the exact quotas of {names} cannot all be "
            "filled without an impossible combination, so some are off by a "
            "few cases. | لا يمكن ملء الحصص الدقيقة للمتغيرات "
            f"({names}) كلها دون تركيبة مستحيلة، فبعضها يختلف ببضع حالات.")
    return ({vid: codes[:, j].astype(int) for j, vid in enumerate(component.ids)},
            notes)


def draw_demographics_jointly(spec: ModelSpec, n: int, seed: int
                              ) -> DemographicDraw:
    """Draw every demographic variable, linked ones together.

    Parameters
    ----------
    spec : ModelSpec
        The model; only its demographic section is read.
    n : int
        Sample size.
    seed : int
        The run's seed.

    Returns
    -------
    DemographicDraw
        The columns, and the joint tables they were drawn from.

    Raises
    ------
    semsim.core.errors.SpecificationError
        If a variable has no categories.

    References
    ----------
    Cohen, J., Cohen, P., West, S. G., & Aiken, L. S. (2003). *Applied
        Multiple Regression/Correlation Analysis* (3rd ed.), chapter 8.
        Erlbaum.
    Deming, W. E., & Stephan, F. F. (1940). On a least squares adjustment of
        a sampled frequency table when the expected marginal totals are
        known. *Annals of Mathematical Statistics*, 11(4), 427-444.
    """
    rng = demographic_stream(seed)
    drawn: Dict[str, np.ndarray] = {}
    for variable in spec.demographics:
        if not variable.categories:
            raise SpecificationError(
                f"The demographic variable {variable.name!r} has no categories.",
                f"المتغير الديموغرافي «{variable.name}» ليس له فئات.",
                variable=variable.name)
        # Every variable consumes its draw, linked or not, so linking two
        # variables leaves the others exactly as they were.
        drawn[variable.id] = draw_categories(variable, n, rng,
                                             exact=spec.quota_exact)
    joint = joint_model(spec)
    notes = list(joint.notes)
    for position, component in enumerate(joint.components):
        linked, extra = _draw_component(spec, component, n, seed, position)
        drawn.update(linked)
        notes.extend(extra)

    columns = {}
    for variable in spec.demographics:
        codes = drawn[variable.id]
        columns[variable.name] = codes
        if variable.role is DemographicRole.CONTROL and variable.is_dummy_coded:
            for term in variable.terms():
                columns[term.column] = (codes == term.category + 1).astype(int)
    frame = pd.DataFrame(columns, index=range(int(n)))
    return DemographicDraw(frame=frame, joint=joint, notes=notes)


def draw_demographics(spec: ModelSpec, n: int, seed: int) -> pd.DataFrame:
    """Draw every demographic variable for one simulated sample.

    Parameters
    ----------
    spec : ModelSpec
        The model; only its demographic section is read.
    n : int
        Sample size.
    seed : int
        The run's seed.

    Returns
    -------
    pandas.DataFrame
        One integer column per variable holding the codes ``1..k``, and, for
        a dummy-coded control, one 0/1 column per dummy term.

    Raises
    ------
    semsim.core.errors.SpecificationError
        If a variable has no categories.

    References
    ----------
    Cohen, J., Cohen, P., West, S. G., & Aiken, L. S. (2003). *Applied
        Multiple Regression/Correlation Analysis* (3rd ed.), chapter 8.
        Erlbaum.
    """
    return draw_demographics_jointly(spec, n, seed).frame
