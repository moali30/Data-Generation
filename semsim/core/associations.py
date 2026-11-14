"""
semsim.core.associations
========================
How two demographic variables go together.

In a real sample older respondents have more years of experience and
postgraduates hold more senior posts, so a chi-square test between such
variables is significant.  Drawn one at a time, demographics are independent
and every such test is null.

Each associated variable is given a standard normal latent score, and its
categories are slices of that score at its shares, in list order.  The latent
scores of linked variables correlate, which is a Gaussian copula: each
variable keeps its shares exactly, and the cross-table of two variables is the
bivariate normal mass of each pair of slices.  The strength a researcher asks
for is Cramér's V, the effect size a chi-square test reports, and the latent
correlation that gives it is found by bisection.

Pairs nobody linked are filled in by the maximum-determinant completion of the
latent correlation matrix, the least committal one: a variable linked to two
others carries an implied link between them (age to experience to job grade
makes age go with job grade), as it would in a real population.

A copula only orders categories, so it cannot say that nobody under 20 holds
a doctorate while the rest of the age-by-education table stays moderate: to
empty that corner it has to push the whole table to an extreme.  It also has
nothing to say about unordered categories, such as embassy staff against
citizens.  So the population is finally written as one joint table of every
group of linked variables (:func:`joint_model`).  Its seed carries the
category rules (:class:`~semsim.core.spec.CategoryRule`): zeros for
impossible combinations, small and large odds for rare and common ones.
Iterative proportional fitting then rakes it to every variable's shares and
to the copula's cross-table of every associated pair, adjusted by that
pair's rules.  Raking keeps a zero at zero and keeps the odds the seed gives
pairs nobody linked, so every share, every requested V and every rule hold
together, and pairs linked only through others go together as the links
imply.

References
----------
Cramér, H. (1946). *Mathematical Methods of Statistics*, section 21.9.
    Princeton University Press.
Nelsen, R. B. (2006). *An Introduction to Copulas* (2nd ed.). Springer.
Grone, R., Johnson, C. R., Sá, E. M., & Wolkowicz, H. (1984). Positive
    definite completions of partial Hermitian matrices. *Linear Algebra and
    its Applications*, 58, 109-124.
Deming, W. E., & Stephan, F. F. (1940). On a least squares adjustment of a
    sampled frequency table when the expected marginal totals are known.
    *Annals of Mathematical Statistics*, 11(4), 427-444.
Bishop, Y. M. M., Fienberg, S. E., & Holland, P. W. (1975). *Discrete
    Multivariate Analysis*, chapter 5 (structural zeros). MIT Press.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats as _stats

if TYPE_CHECKING:  # pragma: no cover
    from semsim.core.spec import (
        CategoryRule, DemographicAssociation, DemographicTerm,
        DemographicVariable, ModelSpec,
    )

#: Largest latent correlation used; beyond it the cross-table barely changes.
LATENT_MAX = 0.99

#: Bounds standing in for infinity in the bivariate normal distribution.
_EDGE = 9.0

#: Most cells the joint table of one group of linked variables may have.
MAX_JOINT_CELLS = 4_000_000

#: Raking stops once every margin is within this of its target.
_RAKE_TOLERANCE = 1e-10
_RAKE_ITERATIONS = 3000

#: Largest gap between a margin and its target that still counts as met.
FEASIBLE_GAP = 1e-4

__all__ = ["cell_probabilities", "chi_square", "cramers_v", "latent_correlation",
           "reachable_v", "LatentStructure", "latent_structure",
           "term_correlation", "valid_associations", "LATENT_MAX",
           "valid_rules", "rule_weights", "linked_pairs", "rake",
           "JointComponent", "JointModel", "joint_model", "MAX_JOINT_CELLS",
           "FEASIBLE_GAP"]


def _cuts(shares: Sequence[float]) -> np.ndarray:
    """Slice edges of a standard normal for these shares, ends included."""
    p = np.asarray(shares, dtype=float)
    p = p / p.sum()
    inner = _stats.norm.ppf(np.clip(np.cumsum(p)[:-1], 1e-12, 1 - 1e-12))
    return np.concatenate([[-_EDGE], np.clip(inner, -_EDGE, _EDGE), [_EDGE]])


def cell_probabilities(shares_a: Sequence[float], shares_b: Sequence[float],
                       r: float) -> np.ndarray:
    """The population cross-table of two variables linked by latent ``r``.

    Parameters
    ----------
    shares_a, shares_b : sequence of float
        Category shares of the row and the column variable.
    r : float
        Correlation of their latent scores.

    Returns
    -------
    numpy.ndarray
        ``k x m`` cell probabilities summing to one.
    """
    a, b = _cuts(shares_a), _cuts(shares_b)
    if abs(r) < 1e-12:
        pa = np.diff(_stats.norm.cdf(a))
        pb = np.diff(_stats.norm.cdf(b))
        return np.outer(pa, pb)
    grid = np.array([[x, y] for x in a for y in b])
    dist = _stats.multivariate_normal(mean=[0.0, 0.0],
                                      cov=[[1.0, r], [r, 1.0]])
    cdf = np.asarray(dist.cdf(grid)).reshape(a.size, b.size)
    cells = cdf[1:, 1:] - cdf[:-1, 1:] - cdf[1:, :-1] + cdf[:-1, :-1]
    cells = np.clip(cells, 0.0, None)
    return cells / cells.sum()


def cramers_v(table: np.ndarray) -> float:
    """Cramér's V of a cross-table of counts or probabilities.

    Rows and columns that are entirely empty are dropped first, as a
    statistics package does.
    """
    t = np.asarray(table, dtype=float)
    t = t[t.sum(axis=1) > 0][:, t.sum(axis=0) > 0]
    if t.shape[0] < 2 or t.shape[1] < 2:
        return 0.0
    p = t / t.sum()
    expected = np.outer(p.sum(axis=1), p.sum(axis=0))
    phi2 = float(np.sum((p - expected) ** 2 / expected))
    return float(np.sqrt(phi2 / (min(p.shape) - 1)))


def reachable_v(shares_a: Sequence[float], shares_b: Sequence[float]) -> float:
    """The strongest V these shares allow, at the largest latent correlation."""
    return cramers_v(cell_probabilities(shares_a, shares_b, LATENT_MAX))


def latent_correlation(shares_a: Sequence[float], shares_b: Sequence[float],
                       v: float) -> float:
    """The non-negative latent correlation whose cross-table has Cramér's V ``v``.

    Returns :data:`LATENT_MAX` when ``v`` is beyond reach for these shares.
    """
    if v <= 0.0:
        return 0.0
    if v >= reachable_v(shares_a, shares_b):
        return LATENT_MAX
    low, high = 0.0, LATENT_MAX
    for _ in range(40):
        middle = 0.5 * (low + high)
        if cramers_v(cell_probabilities(shares_a, shares_b, middle)) < v:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def valid_associations(spec: "ModelSpec") -> List["DemographicAssociation"]:
    """Associations between two distinct variables that exist, once per pair."""
    usable = {v.id for v in spec.demographics if len(v.categories) >= 2}
    seen, out = set(), []
    for association in spec.demographic_associations:
        pair = frozenset((association.first, association.second))
        if (len(pair) == 2 and pair <= usable and pair not in seen):
            seen.add(pair)
            out.append(association)
    return out


@dataclass
class LatentStructure:
    """The latent correlation matrix of every associated variable.

    Attributes
    ----------
    ids : list of str
        Variable ids, in the spec's order, naming the rows and columns.
    matrix : numpy.ndarray
        Their latent correlations, positive definite.
    notes : list of str
        Bilingual remarks, such as links that could not all hold together.
    """

    ids: List[str] = field(default_factory=list)
    matrix: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    notes: List[str] = field(default_factory=list)

    def index(self, vid: str) -> Optional[int]:
        return self.ids.index(vid) if vid in self.ids else None


def _complete(matrix: np.ndarray, fixed: np.ndarray) -> np.ndarray:
    """Maximum-determinant completion of the entries not ``fixed``.

    The determinant is quadratic in any one off-diagonal entry, so each free
    entry is set to its maximiser in turn until the matrix settles.
    """
    out = matrix.copy()
    free = [(i, j) for i in range(out.shape[0]) for j in range(i + 1, out.shape[0])
            if not fixed[i, j]]
    if not free:
        return out

    def det_at(i: int, j: int, x: float) -> float:
        out[i, j] = out[j, i] = x
        return float(np.linalg.det(out))

    for _ in range(50):
        moved = 0.0
        for i, j in free:
            old = out[i, j]
            low, mid, high = det_at(i, j, -1.0), det_at(i, j, 0.0), det_at(i, j, 1.0)
            curvature = 0.5 * (high + low) - mid
            slope = 0.5 * (high - low)
            best = (-slope / (2.0 * curvature) if curvature < -1e-15 else old)
            best = float(np.clip(best, -LATENT_MAX, LATENT_MAX))
            out[i, j] = out[j, i] = best
            moved = max(moved, abs(best - old))
        if moved < 1e-10:
            break
    return out


def latent_structure(spec: "ModelSpec") -> LatentStructure:
    """The latent correlations that give every association its Cramér's V.

    Parameters
    ----------
    spec : ModelSpec
        Supplies the demographic variables and their associations.

    Returns
    -------
    LatentStructure
        Empty when the model has no usable association.
    """
    from semsim.core.spec import AssociationDirection

    associations = valid_associations(spec)
    if not associations:
        return LatentStructure()
    linked = {vid for a in associations for vid in (a.first, a.second)}
    variables = [v for v in spec.demographics if v.id in linked]
    ids = [v.id for v in variables]
    shares = {v.id: v.normalised_proportions() for v in variables}
    m = len(ids)
    matrix = np.eye(m)
    fixed = np.eye(m, dtype=bool)
    for association in associations:
        i, j = ids.index(association.first), ids.index(association.second)
        r = latent_correlation(shares[association.first],
                               shares[association.second],
                               association.resolved_value())
        if association.direction is AssociationDirection.NEGATIVE:
            r = -r
        matrix[i, j] = matrix[j, i] = r
        fixed[i, j] = fixed[j, i] = True
    matrix = _complete(matrix, fixed)

    notes: List[str] = []
    values, vectors = np.linalg.eigh(matrix)
    if values.min() < 1e-6:
        values = np.clip(values, 1e-3, None)
        matrix = vectors @ np.diag(values) @ vectors.T
        scale = np.sqrt(np.diag(matrix))
        matrix = matrix / np.outer(scale, scale)
        notes.append(
            "ASSOCIATIONS_INCONSISTENT: the associations between the "
            "demographic variables cannot all hold together, so they were "
            "softened to the nearest set that can. | لا يمكن أن تتحقق كل "
            "الارتباطات بين المتغيرات الديموغرافية معًا، فخُفِّفت إلى أقرب "
            "مجموعة ممكنة.")
    return LatentStructure(ids=ids, matrix=matrix, notes=notes)


def term_correlation(variable_a: "DemographicVariable", term_a: "DemographicTerm",
                     variable_b: "DemographicVariable", term_b: "DemographicTerm",
                     cells: np.ndarray) -> float:
    """Population correlation of two regression columns of linked variables.

    A term is either the variable's codes ``1..k`` or a 0/1 dummy flagging
    one category, so its moments follow from the two variables' population
    cross-table ``cells`` (``k x m``, summing to one).
    """
    cells = np.asarray(cells, dtype=float)
    cells = cells / cells.sum()
    pa, pb = cells.sum(axis=1), cells.sum(axis=0)

    def values(variable: "DemographicVariable", term: "DemographicTerm"
               ) -> np.ndarray:
        k = len(variable.categories)
        if term.category is None:
            return np.arange(1, k + 1, dtype=float)
        out = np.zeros(k)
        out[term.category] = 1.0
        return out

    x, y = values(variable_a, term_a), values(variable_b, term_b)
    mean_x, mean_y = float(pa @ x), float(pb @ y)
    var_x = float(pa @ (x - mean_x) ** 2)
    var_y = float(pb @ (y - mean_y) ** 2)
    if var_x <= 1e-12 or var_y <= 1e-12:
        return 0.0
    covariance = float((x - mean_x) @ cells @ (y - mean_y))
    return float(np.clip(covariance / np.sqrt(var_x * var_y), -0.999, 0.999))


def chi_square(codes_a: np.ndarray, codes_b: np.ndarray, k: int, m: int
               ) -> Optional[Tuple[float, int, float, float]]:
    """Pearson's chi-square test of independence of two coded columns.

    Parameters
    ----------
    codes_a, codes_b : numpy.ndarray
        Codes ``1..k`` and ``1..m``; anything else (missing) is skipped.
    k, m : int
        Number of categories of each variable.

    Returns
    -------
    tuple or None
        ``(chi_square, df, p, cramers_v)``, or ``None`` when fewer than two
        categories of either variable occur.

    References
    ----------
    Pearson, K. (1900). On the criterion that a given system of deviations
        from the probable... *Philosophical Magazine*, 50(302), 157-175.
    """
    a = np.asarray(codes_a)
    b = np.asarray(codes_b)
    keep = (a >= 1) & (a <= k) & (b >= 1) & (b <= m)
    table = np.zeros((k, m))
    np.add.at(table, (a[keep].astype(int) - 1, b[keep].astype(int) - 1), 1.0)
    table = table[table.sum(axis=1) > 0][:, table.sum(axis=0) > 0]
    if table.shape[0] < 2 or table.shape[1] < 2:
        return None
    statistic, p, df, _expected = _stats.chi2_contingency(table, correction=False)
    return float(statistic), int(df), float(p), cramers_v(table)


# --------------------------------------------------------------------------- #
# Category rules
# --------------------------------------------------------------------------- #


def valid_rules(spec: "ModelSpec") -> List["CategoryRule"]:
    """Rules between two distinct variables that name a category of each."""
    variables = {v.id: v for v in spec.demographics if len(v.categories) >= 2}
    out = []
    for rule in getattr(spec, "demographic_rules", None) or []:
        first, second = variables.get(rule.first), variables.get(rule.second)
        if first is None or second is None or first is second:
            continue
        ids_a = {c.id for c in first.categories}
        ids_b = {c.id for c in second.categories}
        if (any(c in ids_a for c in rule.first_categories)
                and any(c in ids_b for c in rule.second_categories)):
            out.append(rule)
    return out


def rule_weights(spec: "ModelSpec", first: str, second: str
                 ) -> Optional[np.ndarray]:
    """Odds multipliers the rules put on the cross-table of two variables.

    Parameters
    ----------
    spec : ModelSpec
        Supplies the variables and their rules.
    first, second : str
        Variable ids; the result's rows are ``first``'s categories.

    Returns
    -------
    numpy.ndarray or None
        ``k x m`` multipliers, zero for an impossible combination, or
        ``None`` when no rule joins the two.  Several rules on one cell
        multiply, so impossible always wins.
    """
    variables = {v.id: v for v in spec.demographics}
    a, b = variables.get(first), variables.get(second)
    if a is None or b is None:
        return None
    position_a = {c.id: i for i, c in enumerate(a.categories)}
    position_b = {c.id: j for j, c in enumerate(b.categories)}
    weights = np.ones((len(a.categories), len(b.categories)))
    found = False
    for rule in valid_rules(spec):
        if (rule.first, rule.second) == (first, second):
            rows, columns = rule.first_categories, rule.second_categories
        elif (rule.first, rule.second) == (second, first):
            rows, columns = rule.second_categories, rule.first_categories
        else:
            continue
        rows = [position_a[c] for c in rows if c in position_a]
        columns = [position_b[c] for c in columns if c in position_b]
        if rows and columns:
            weights[np.ix_(rows, columns)] *= rule.kind.weight
            found = True
    return weights if found else None


def linked_pairs(spec: "ModelSpec") -> List[Tuple[str, str]]:
    """Every pair of variables an association or a rule joins, once each."""
    seen, out = set(), []
    pairs = [(a.first, a.second) for a in valid_associations(spec)]
    pairs += [(r.first, r.second) for r in valid_rules(spec)]
    for first, second in pairs:
        key = frozenset((first, second))
        if key not in seen:
            seen.add(key)
            out.append((first, second))
    return out


# --------------------------------------------------------------------------- #
# Raking
# --------------------------------------------------------------------------- #


def rake(table: np.ndarray,
         margins: Sequence[Tuple[Tuple[int, ...], np.ndarray]],
         *, iterations: int = _RAKE_ITERATIONS,
         tolerance: float = _RAKE_TOLERANCE) -> Tuple[np.ndarray, float]:
    """Iterative proportional fitting of a table to fixed margins.

    Parameters
    ----------
    table : numpy.ndarray
        The seed, non-negative.  Its zeros stay zero and, for the margins
        not fixed, its odds ratios are kept.
    margins : sequence of (axes, target)
        Each fixes the table summed over every other axis.  ``axes`` must be
        ascending and ``target`` laid out in that order.
    iterations, tolerance
        Raking stops after ``iterations`` sweeps or once no margin is off by
        more than ``tolerance``.

    Returns
    -------
    tuple
        The raked table, summing to one, and the largest gap left between a
        margin and its target: zero up to the tolerance when the margins and
        the zeros can hold together, larger when they cannot.

    References
    ----------
    Deming, W. E., & Stephan, F. F. (1940). On a least squares adjustment of
        a sampled frequency table when the expected marginal totals are
        known. *Annals of Mathematical Statistics*, 11(4), 427-444.
    """
    out = np.asarray(table, dtype=float).copy()
    total = out.sum()
    if total <= 0.0:
        return out, float("inf")
    out /= total
    ndim = out.ndim
    prepared = []
    for axes, target in margins:
        others = tuple(axis for axis in range(ndim) if axis not in axes)
        shape = [1] * ndim
        for axis in axes:
            shape[axis] = out.shape[axis]
        target = np.asarray(target, dtype=float)
        prepared.append((others, shape, target / target.sum()))

    def worst() -> float:
        gap = 0.0
        for others, _shape, target in prepared:
            current = out.sum(axis=others) if others else out
            gap = max(gap, float(np.abs(current - target).max()))
        return gap

    for _ in range(int(iterations)):
        for others, shape, target in prepared:
            current = out.sum(axis=others) if others else out
            ratio = np.divide(target, current, out=np.zeros_like(target),
                              where=current > 0.0)
            out *= ratio.reshape(shape)
        if worst() <= tolerance:
            break
    total = out.sum()
    if total > 0.0:
        out /= total
    return out, worst()


# --------------------------------------------------------------------------- #
# The joint table
# --------------------------------------------------------------------------- #


@dataclass
class JointComponent:
    """One group of linked variables and their population joint table.

    Attributes
    ----------
    ids : list of str
        Variable ids in the spec's order; axis ``j`` of ``table`` is
        ``ids[j]``.
    table : numpy.ndarray
        Joint probabilities summing to one.  Read-only: it is shared.
    gap : float
        Largest gap between a margin of the table and its target; above
        :data:`FEASIBLE_GAP` the rules and links cannot all hold.
    """

    ids: List[str]
    table: np.ndarray
    gap: float = 0.0

    def axis(self, vid: str) -> Optional[int]:
        return self.ids.index(vid) if vid in self.ids else None

    def pair_table(self, first: str, second: str) -> Optional[np.ndarray]:
        """The cross-table of two of its variables, rows for ``first``."""
        i, j = self.axis(first), self.axis(second)
        if i is None or j is None or i == j:
            return None
        others = tuple(a for a in range(self.table.ndim) if a not in (i, j))
        cells = self.table.sum(axis=others) if others else self.table
        return cells if i < j else cells.T


@dataclass
class JointModel:
    """The joint tables of every group of linked demographic variables.

    Attributes
    ----------
    components : list of JointComponent
        One per group of variables joined, directly or through others, by an
        association or a rule.  A variable in none is independent of the
        rest.
    notes : list of str
        Bilingual remarks, such as rules that cannot all hold.
    oversized : list of list of str
        Groups of variable ids too large for one table; they are drawn
        independently.
    """

    components: List[JointComponent] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    oversized: List[List[str]] = field(default_factory=list)

    def component(self, vid: str) -> Optional[JointComponent]:
        for component in self.components:
            if vid in component.ids:
                return component
        return None

    def pair_table(self, first: str, second: str) -> Optional[np.ndarray]:
        """The population cross-table of two linked variables, or ``None``."""
        component = self.component(first)
        if component is None:
            return None
        return component.pair_table(first, second)


def _groups(ids: Sequence[str], pairs: Sequence[Tuple[str, str]]
            ) -> List[List[str]]:
    """Connected groups of ``ids`` under ``pairs``, each in ``ids`` order."""
    parent = {vid: vid for vid in ids}

    def find(vid: str) -> str:
        while parent[vid] != vid:
            parent[vid] = parent[parent[vid]]
            vid = parent[vid]
        return vid

    for first, second in pairs:
        if first in parent and second in parent:
            parent[find(first)] = find(second)
    groups: Dict[str, List[str]] = {}
    for vid in ids:
        groups.setdefault(find(vid), []).append(vid)
    return [group for group in groups.values() if len(group) > 1]


def _signature(spec: "ModelSpec") -> tuple:
    """Everything :func:`joint_model` reads, as a hashable key."""
    variables = tuple((v.id, tuple(c.id for c in v.categories),
                       tuple(round(float(x), 12) for x in v.normalised_proportions()))
                      for v in spec.demographics)
    associations = tuple((a.first, a.second, round(a.resolved_value(), 12),
                          a.direction.value) for a in valid_associations(spec))
    rules = tuple((r.first, tuple(r.first_categories), r.second,
                   tuple(r.second_categories), r.kind.value)
                  for r in valid_rules(spec))
    return variables, associations, rules


_CACHE: Dict[tuple, "JointModel"] = {}
_CACHE_SIZE = 32


def joint_model(spec: "ModelSpec") -> JointModel:
    """The population joint table of every group of linked variables.

    Parameters
    ----------
    spec : ModelSpec
        Supplies the variables, their shares, associations and rules.

    Returns
    -------
    JointModel
        Empty when nothing is linked.  The result is cached and shared, so
        it must not be modified.

    References
    ----------
    Bishop, Y. M. M., Fienberg, S. E., & Holland, P. W. (1975). *Discrete
        Multivariate Analysis*, chapters 3 and 5. MIT Press.
    Nelsen, R. B. (2006). *An Introduction to Copulas* (2nd ed.). Springer.
    """
    key = _signature(spec)
    cached = _CACHE.get(key)
    if cached is not None:
        return cached

    variables = {v.id: v for v in spec.demographics if len(v.categories) >= 2}
    pairs = linked_pairs(spec)
    model = JointModel()
    if not pairs:
        return model
    structure = latent_structure(spec)
    associated = {frozenset((a.first, a.second)) for a in valid_associations(spec)}
    shares = {vid: np.asarray(v.normalised_proportions())
              for vid, v in variables.items()}

    for group in _groups([v.id for v in spec.demographics if v.id in variables],
                         pairs):
        names = ", ".join(variables[vid].name for vid in group)
        shape = tuple(len(variables[vid].categories) for vid in group)
        if float(np.prod(shape, dtype=float)) > MAX_JOINT_CELLS:
            model.oversized.append(list(group))
            model.notes.append(
                f"LINKED_GROUP_TOO_LARGE: the linked variables {names} have "
                "too many category combinations to draw together, so they "
                "were drawn independently. | المتغيرات المترابطة "
                f"({names}) لها تركيبات فئات أكثر من أن تُسحب معًا، فسُحبت "
                "مستقلة.")
            continue
        seed = np.ones(shape)
        margins: List[Tuple[Tuple[int, ...], np.ndarray]] = [
            ((axis,), shares[vid]) for axis, vid in enumerate(group)]
        for first, second in pairs:
            if first not in group or second not in group:
                continue
            i, j = group.index(first), group.index(second)
            weights = rule_weights(spec, first, second)
            if frozenset((first, second)) in associated:
                a, b = structure.index(first), structure.index(second)
                cells = cell_probabilities(shares[first], shares[second],
                                           float(structure.matrix[a, b]))
                if weights is not None:
                    cells, _gap = rake(cells * weights,
                                       [((0,), shares[first]),
                                        ((1,), shares[second])])
                margins.append(((i, j), cells) if i < j else ((j, i), cells.T))
            if weights is not None:
                view = weights if i < j else weights.T
                reshape = [1] * len(group)
                reshape[min(i, j)], reshape[max(i, j)] = view.shape
                seed = seed * view.reshape(reshape)
        table, gap = rake(seed, margins)
        model.components.append(JointComponent(ids=list(group), table=table,
                                               gap=gap))
        if gap > FEASIBLE_GAP:
            model.notes.append(
                f"RULES_CANNOT_HOLD: the rules and associations of {names} "
                "cannot all hold with these category shares, so the closest "
                "table was used and a share may be missed by up to "
                f"{gap * 100:.1f} points. | لا يمكن أن تتحقق كل القواعد "
                f"والارتباطات بين ({names}) مع نِسب الفئات الحالية، فاستُخدم "
                f"أقرب جدول وقد تبتعد نسبة فئة حتى {gap * 100:.1f} نقطة.")
    model.notes = list(structure.notes) + model.notes

    if len(_CACHE) >= _CACHE_SIZE:
        _CACHE.pop(next(iter(_CACHE)))
    _CACHE[key] = model
    return model
