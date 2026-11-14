"""
semsim.analysis.pls
===================
Partial least squares path modelling (PLS-SEM), and every assessment a
PLS-SEM paper reports.

A dataset that a researcher will analyse in SmartPLS has to pass SmartPLS's
checks, not only a covariance-based fit.  This module estimates the model the
way PLS-SEM does and returns the full report of Hair, Risher, Sarstedt and
Ringle (2019) and Hair et al. (2022):

*Measurement model (reflective).*  Outer loadings with bootstrap t, p and
95% percentile intervals; outer weights; indicator reliability
(``loading**2``); indicator collinearity (outer VIF); Cronbach's alpha, the
Dijkstra-Henseler ``rho_A`` and the composite reliability ``rho_C``; the
average variance extracted; the Fornell-Larcker criterion; cross-loadings;
HTMT with its bootstrap upper bound (Franke & Sarstedt, 2019) and HTMT2
(Roemer, Schuberth & Henseler, 2021).

*Structural model.*  Inner VIF; path coefficients with bootstrap t, p and
intervals; ``f**2``; ``R**2`` and adjusted ``R**2``; Stone-Geisser ``Q**2``
by blindfolding; PLSpredict's ``Q**2_predict`` with the RMSE and MAE of PLS
against the linear-model benchmark (Shmueli et al., 2019); every specific
indirect effect, the total indirect and total effects, VAF and the type of
mediation (Zhao, Lynch & Chen, 2010).

*Model fit.*  SRMR, ``d_ULS``, ``d_G``, chi-square, NFI and ``rms_theta`` of
the saturated and the estimated model, and the bootstrap-based exact fit test
(Dijkstra & Henseler, 2015); full-collinearity VIFs for common method bias
(Kock, 2015) and the GoF index of Tenenhaus et al. (2005).

The algorithm
-------------
Lohmoeller's (1989) PLS algorithm with Mode A outer weights and the path
weighting inner scheme, the defaults of SmartPLS: initial outer weights of
one, a stop criterion of ``1e-7`` on the summed change of the outer weights
and at most 300 iterations.  The iteration runs on the indicator correlation
matrix alone -- every quantity it needs (score correlations, the covariances
of indicators with the inner proxies) is a quadratic form in that matrix -- so
a bootstrap resample costs one correlation matrix and a few small products.
A block's weights are oriented so its loadings sum to a positive number.

Two-stage models
----------------
A second-order construct is estimated by the embedded two-stage approach
(Ringle, Sarstedt & Straub, 2012; Sarstedt et al., 2019): stage one uses
repeated indicators and gives each dimension (lower-order construct) its
scores; stage two measures the higher-order construct by those scores.  A
moderation uses the two-stage approach of Henseler and Chin (2010): the
product of the standardised stage-one scores of predictor and moderator is a
single-item construct in stage two.  The lower-order constructs are assessed
in stage one, everything else in stage two.  Each bootstrap resample re-runs
both stages.

Data
----
Reverse-worded items are recoded first, as a researcher does before running
SmartPLS, and missing values are mean-replaced, which is SmartPLS's default.

References
----------
Dijkstra, T. K., & Henseler, J. (2015). Consistent partial least squares path
    modeling. *MIS Quarterly*, 39(2), 297-316.
Franke, G., & Sarstedt, M. (2019). Heuristics versus statistics in
    discriminant validity testing. *Internet Research*, 29(3), 430-447.
Hair, J. F., Risher, J. J., Sarstedt, M., & Ringle, C. M. (2019). When to use
    and how to report the results of PLS-SEM. *European Business Review*,
    31(1), 2-24.
Hair, J. F., Hult, G. T. M., Ringle, C. M., & Sarstedt, M. (2022). *A Primer
    on Partial Least Squares Structural Equation Modeling* (3rd ed.). Sage.
Henseler, J., & Chin, W. W. (2010). A comparison of approaches for the
    analysis of interaction effects between latent variables using partial
    least squares path modeling. *Structural Equation Modeling*, 17(1),
    82-109.
Henseler, J., Ringle, C. M., & Sarstedt, M. (2015). A new criterion for
    assessing discriminant validity in variance-based structural equation
    modeling. *Journal of the Academy of Marketing Science*, 43(1), 115-135.
Henseler, J., et al. (2014). Common beliefs and reality about PLS.
    *Organizational Research Methods*, 17(2), 182-209.
Kock, N. (2015). Common method bias in PLS-SEM: A full collinearity
    assessment approach. *International Journal of e-Collaboration*, 11(4),
    1-10.
Lohmoeller, J.-B. (1989). *Latent Variable Path Modeling with Partial Least
    Squares*. Physica.
Roemer, E., Schuberth, F., & Henseler, J. (2021). HTMT2 -- an improved
    criterion for assessing discriminant validity in structural equation
    modeling. *Industrial Management & Data Systems*, 121(12), 2637-2650.
Shmueli, G., et al. (2019). Predictive model assessment in PLS-SEM:
    Guidelines for using PLSpredict. *European Journal of Marketing*, 53(11),
    2322-2347.
Tenenhaus, M., Esposito Vinzi, V., Chatelin, Y.-M., & Lauro, C. (2005). PLS
    path modeling. *Computational Statistics & Data Analysis*, 48(1),
    159-205.
Zhao, X., Lynch, J. G., & Chen, Q. (2010). Reconsidering Baron and Kenny:
    Myths and truths about mediation analysis. *Journal of Consumer
    Research*, 37(2), 197-206.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import linalg as _sla
from scipy import stats

from semsim.core import cancel as _cancel
from semsim.core.errors import SpecificationError
from semsim.core.spec import ModelSpec, ScaleKind

__all__ = [
    "PlsDesign", "PlsPoint", "PlsReport", "build_design", "prepare_frame",
    "recode_reversed", "point_estimate", "analyse", "path_pvalues",
    "LOADING_FLOOR",
]

# --------------------------------------------------------------------------- #
# Conventional cut-offs
# --------------------------------------------------------------------------- #

#: Outer loading at which the construct explains half the indicator's
#: variance (Hair et al., 2022).
LOADING_FLOOR = 0.708
RELIABILITY_FLOOR = 0.70
RELIABILITY_CEILING = 0.95
AVE_FLOOR = 0.50
HTMT_CONSERVATIVE = 0.85
HTMT_LIBERAL = 0.90
VIF_IDEAL = 3.0
VIF_CEILING = 5.0
FULL_VIF_CEILING = 3.3
SRMR_CEILING = 0.08
NFI_FLOOR = 0.90
RMS_THETA_CEILING = 0.12

#: Algorithm settings, as SmartPLS ships them.
MAX_ITER = 300
STOP_CRITERION = 1e-7
BLINDFOLDING_DISTANCE = 7
PREDICT_FOLDS = 10
#: Cap on the chains enumerated as specific indirect effects.
MAX_CHAINS = 400

KIND_REFLECTIVE = "reflective"
KIND_LOC = "loc"
KIND_HOC = "hoc"
KIND_CONTROL = "control"
KIND_INTERACTION = "interaction"
#: Kinds assessed as measured constructs.
_MEASURED = (KIND_REFLECTIVE, KIND_LOC, KIND_HOC)


def _bilingual(en: str, ar: str) -> str:
    return f"{en} | {ar}"


# --------------------------------------------------------------------------- #
# Model design
# --------------------------------------------------------------------------- #


@dataclass
class Block:
    """One construct of a PLS stage and the columns that measure it."""

    key: str
    label_en: str
    label_ar: str
    columns: List[str]
    kind: str
    construct_id: str = ""


@dataclass
class Stage:
    """The constructs and inner model of one PLS estimation."""

    blocks: List[Block]
    paths: List[Tuple[str, str]]

    def __post_init__(self) -> None:
        self.keys = [b.key for b in self.blocks]
        self.position = {k: i for i, k in enumerate(self.keys)}
        self.indicators: List[str] = []
        self.members: List[np.ndarray] = []
        for block in self.blocks:
            start = len(self.indicators)
            self.indicators.extend(block.columns)
            self.members.append(np.arange(start, len(self.indicators)))
        m = len(self.blocks)
        self.adjacency = np.zeros((m, m), dtype=bool)
        for source, target in self.paths:
            self.adjacency[self.position[source], self.position[target]] = True
        self.owner = np.concatenate(
            [np.full(len(b.columns), k) for k, b in enumerate(self.blocks)]
        ).astype(int) if self.indicators else np.zeros(0, dtype=int)
        #: One-hot (q, m) map of indicators onto their constructs.
        self.onehot = np.zeros((len(self.indicators), m))
        self.onehot[np.arange(len(self.indicators)), self.owner] = 1.0
        self.preds = [np.flatnonzero(self.adjacency[:, j]) for j in range(m)]
        self.succs = [np.flatnonzero(self.adjacency[j, :]) for j in range(m)]
        self.rows = np.arange(len(self.indicators))

    def predecessors(self, j: int) -> np.ndarray:
        return self.preds[j]

    def endogenous(self) -> List[int]:
        return [j for j in range(len(self.blocks)) if self.adjacency[:, j].any()]


@dataclass
class PlsDesign:
    """How the researcher's model is estimated by PLS, in one or two stages."""

    stage1: Optional[Stage]
    stage2: Stage
    #: Columns of the prepared frame the design reads.
    base_columns: List[str]
    #: Higher-order construct key -> its lower-order construct keys.
    hoc: Dict[str, List[str]] = field(default_factory=dict)
    #: Stage-two column holding each lower-order construct's scores.
    loc_column: Dict[str, str] = field(default_factory=dict)
    #: (term key, predictor key, moderator key) of each interaction.
    interactions: List[Tuple[str, str, str]] = field(default_factory=list)
    #: Construct key -> whether its path into a target was asked to be
    #: significant, keyed by (source, target).
    requested: Dict[Tuple[str, str], bool] = field(default_factory=dict)
    #: Declared mediation chains, as lists of construct keys.
    declared_chains: List[Tuple[List[str], bool]] = field(default_factory=list)
    labels: Dict[str, Tuple[str, str]] = field(default_factory=dict)

    @property
    def two_stage(self) -> bool:
        return self.stage1 is not None

    def block(self, key: str) -> Optional[Block]:
        for stage in (self.stage2, self.stage1):
            if stage is not None and key in stage.position:
                return stage.blocks[stage.position[key]]
        return None


def _free_name(wanted: str, taken: set) -> str:
    name = wanted
    while name in taken:
        name = f"LV_{name}"
    taken.add(name)
    return name


def build_design(spec: ModelSpec, columns: Sequence[str]) -> PlsDesign:
    """Turn a model into its PLS stages.

    Parameters
    ----------
    spec : ModelSpec
        The researcher's model; control terms are expanded into single-item
        constructs.
    columns : sequence of str
        Columns available in the prepared data.

    Returns
    -------
    PlsDesign
        The stage-one model (repeated indicators and the main effects, only
        when there is a second-order construct or an interaction) and the
        stage-two model that is reported.

    Raises
    ------
    SpecificationError
        When no construct has an indicator in the data.

    References
    ----------
    Sarstedt, M., Hair, J. F., Cheah, J.-H., Becker, J.-M., & Ringle, C. M.
        (2019). How to specify, estimate, and validate higher-order
        constructs in PLS-SEM. *Australasian Marketing Journal*, 27(3),
        197-211.
    """
    spec = spec.expanded()
    available = set(map(str, columns))
    taken = set(available)
    names = {c.id: c.name for c in spec.constructs}
    stage1_blocks: List[Block] = []
    stage2_blocks: List[Block] = []
    stage1_paths: List[Tuple[str, str]] = []
    stage2_paths: List[Tuple[str, str]] = []
    hoc: Dict[str, List[str]] = {}
    loc_column: Dict[str, str] = {}
    labels: Dict[str, Tuple[str, str]] = {}
    base: List[str] = []

    def use(cols: Iterable[str]) -> List[str]:
        out = [c for c in cols if c in available]
        for c in out:
            if c not in base:
                base.append(c)
        return out

    for construct in spec.constructs:
        label = (construct.label.en or construct.name,
                 construct.label.ar or construct.name)
        labels[construct.name] = label
        if construct.covariate:
            cols = use(it.name for it in construct.items)
            if not cols:
                continue
            block = Block(construct.name, *label, cols, KIND_CONTROL, construct.id)
            stage1_blocks.append(block)
            stage2_blocks.append(block)
            continue
        if construct.is_second_order:
            repeated: List[str] = []
            lower: List[str] = []
            score_cols: List[str] = []
            for dimension in construct.dimensions:
                cols = use(it.name for it in dimension.items)
                if not cols:
                    continue
                dlabel = (dimension.label.en or dimension.name,
                          dimension.label.ar or dimension.name)
                labels[dimension.name] = dlabel
                stage1_blocks.append(Block(dimension.name, *dlabel, cols, KIND_LOC,
                                           dimension.id))
                stage1_paths.append((construct.name, dimension.name))
                repeated.extend(cols)
                lower.append(dimension.name)
                column = _free_name(dimension.name, taken)
                loc_column[dimension.name] = column
                score_cols.append(column)
            if not lower:
                continue
            stage1_blocks.append(Block(construct.name, *label, repeated, KIND_HOC,
                                       construct.id))
            stage2_blocks.append(Block(construct.name, *label, score_cols, KIND_HOC,
                                       construct.id))
            hoc[construct.name] = lower
            continue
        cols = use(it.name for it in construct.items)
        if not cols:
            continue
        block = Block(construct.name, *label, cols, KIND_REFLECTIVE, construct.id)
        stage1_blocks.append(block)
        stage2_blocks.append(block)

    present = {b.key for b in stage2_blocks}
    requested: Dict[Tuple[str, str], bool] = {}
    for path in spec.paths:
        source, target = names.get(path.source), names.get(path.target)
        if source in present and target in present:
            stage1_paths.append((source, target))
            stage2_paths.append((source, target))
            requested[(source, target)] = bool(path.target_significant)

    interactions: List[Tuple[str, str, str]] = []
    for interaction in spec.interactions:
        predictor = names.get(interaction.predictor)
        moderator = names.get(interaction.moderator)
        target = names.get(interaction.target)
        if not all(k in present for k in (predictor, moderator, target)):
            continue
        key = _free_name(f"{predictor}_x_{moderator}", taken)
        labels[key] = (f"{labels[predictor][0]} × {labels[moderator][0]}",
                       f"{labels[predictor][1]} × {labels[moderator][1]}")
        stage2_blocks.append(Block(key, *labels[key], [key], KIND_INTERACTION))
        stage2_paths.append((key, target))
        requested[(key, target)] = bool(interaction.target_significant)
        interactions.append((key, predictor, moderator))

    if not stage2_blocks:
        raise SpecificationError(
            "No construct of the model has an indicator in the data, so PLS-SEM "
            "cannot be estimated.",
            "لا يوجد في البيانات أي مؤشر لأي متغير كامن في النموذج، لذا يتعذّر "
            "تقدير PLS-SEM.")

    declared: List[Tuple[List[str], bool]] = []
    for indirect in spec.indirect_effects:
        chain = [names.get(cid, "") for cid in indirect.chain]
        if all(k in present for k in chain):
            declared.append((chain, bool(indirect.target_significant)))

    stage1 = Stage(stage1_blocks, stage1_paths) if (hoc or interactions) else None
    return PlsDesign(stage1=stage1, stage2=Stage(stage2_blocks, stage2_paths),
                     base_columns=base, hoc=hoc, loc_column=loc_column,
                     interactions=interactions, requested=requested,
                     declared_chains=declared, labels=labels)


def prepare_frame(spec: ModelSpec, frame: pd.DataFrame) -> pd.DataFrame:
    """The data as a researcher would hand it to SmartPLS.

    Reverse-worded items are recoded onto the direction of their construct
    and missing values are replaced by the column mean, SmartPLS's default.

    Parameters
    ----------
    spec : ModelSpec
        The model, for the items' scales and reverse flags.
    frame : pandas.DataFrame
        Items, and any control columns.

    Returns
    -------
    pandas.DataFrame
        Numeric, complete, with the same columns.

    References
    ----------
    Hair, J. F., Hult, G. T. M., Ringle, C. M., & Sarstedt, M. (2022). *A
        Primer on Partial Least Squares Structural Equation Modeling* (3rd
        ed.), chapter 2. Sage.
    """
    out = recode_reversed(spec, frame)
    return out.fillna(out.mean())


def recode_reversed(spec: ModelSpec, frame: pd.DataFrame) -> pd.DataFrame:
    """Numeric copy of ``frame`` with reverse-worded items recoded.

    The first step of any analysis of questionnaire data: a reverse-worded
    item is turned back onto its construct's direction before alpha, HTMT or
    a model sees it.  Missing values stay missing.
    """
    from semsim.generation.thresholds import reverse_code
    out = frame.apply(pd.to_numeric, errors="coerce").astype(float)
    for item in spec.all_items():
        if item.reverse_coded and item.name in out.columns:
            values = out[item.name].to_numpy(dtype=float)
            if item.scale.kind is ScaleKind.LIKERT:
                out[item.name] = np.where(np.isnan(values), np.nan,
                                          reverse_code(values, item.scale))
            else:
                out[item.name] = reverse_code(values, item.scale)
    return out


# --------------------------------------------------------------------------- #
# The algorithm
# --------------------------------------------------------------------------- #


@dataclass
class _Fit:
    """One estimation of one stage."""

    W: np.ndarray        # (q, m) outer weights, scores of unit variance
    C: np.ndarray        # (m, m) score correlations
    L: np.ndarray        # (q, m) indicator-score correlations (cross-loadings)
    B: np.ndarray        # (m, m) path coefficients, B[i, j] for i -> j
    r2: np.ndarray       # (m,) R squared, nan for exogenous constructs
    iterations: int
    converged: bool

    def loadings(self, stage: Stage) -> np.ndarray:
        return self.L[np.arange(self.L.shape[0]), stage.owner]

    def weights(self, stage: Stage) -> np.ndarray:
        return self.W[np.arange(self.W.shape[0]), stage.owner]


def _standardise(X: np.ndarray) -> np.ndarray:
    centred = X - X.mean(axis=0)
    sd = centred.std(axis=0, ddof=1)
    sd[sd <= 1e-12] = 1.0
    return centred / sd


def _correlation(Z: np.ndarray) -> np.ndarray:
    R = (Z.T @ Z) / max(Z.shape[0] - 1, 1)
    d = np.sqrt(np.clip(np.diag(R), 1e-12, None))
    R = R / np.outer(d, d)
    np.fill_diagonal(R, 1.0)
    return R


def _normalise(w: np.ndarray, R: np.ndarray, stage: Stage
               ) -> Tuple[np.ndarray, np.ndarray]:
    """Scale each block's weights to a unit-variance score, loadings positive.

    Returns the weight vector and ``R @ W`` for it (the covariances of every
    indicator with every score), which the caller needs next anyway.
    """
    A, owner = stage.onehot, stage.owner
    RW = R @ (A * w[:, None])
    variance = np.einsum("ij,ij->j", A * w[:, None], RW)
    dead = variance <= 1e-14
    if dead.any():
        w = np.where(dead[owner], 1.0, w)
        RW = R @ (A * w[:, None])
        variance = np.einsum("ij,ij->j", A * w[:, None], RW)
    scale = 1.0 / np.sqrt(np.clip(variance, 1e-14, None))
    own = RW[stage.rows, owner] * scale[owner]
    sign = np.where(np.bincount(owner, weights=own, minlength=A.shape[1]) < 0.0,
                    -1.0, 1.0)
    factor = scale * sign
    return w * factor[owner], RW * factor[None, :]


def _inner_weights(C: np.ndarray, stage: Stage) -> np.ndarray:
    m = C.shape[0]
    E = np.zeros((m, m))
    for j in range(m):
        preds, succs = stage.preds[j], stage.succs[j]
        if preds.size == 1:
            E[preds[0], j] = C[preds[0], j]
        elif preds.size:
            E[preds, j] = _solve(C[np.ix_(preds, preds)], C[preds, j])
        if succs.size:
            E[succs, j] = C[succs, j]
        if not preds.size and not succs.size:
            E[j, j] = 1.0
    return E


def _solve(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, b, rcond=None)[0]


def _regressions(C: np.ndarray, stage: Stage) -> Tuple[np.ndarray, np.ndarray]:
    m = C.shape[0]
    B = np.zeros((m, m))
    r2 = np.full(m, np.nan)
    for j in range(m):
        preds = stage.preds[j]
        if not preds.size:
            continue
        beta = _solve(C[np.ix_(preds, preds)], C[preds, j])
        B[preds, j] = beta
        r2[j] = float(beta @ C[preds, j])
    return B, r2


def _fit(R: np.ndarray, stage: Stage, start: Optional[np.ndarray] = None) -> _Fit:
    """Run the PLS algorithm on an indicator correlation matrix.

    ``start`` are starting weights; resamples start from the point estimate,
    which reaches the same fixed point in fewer iterations.
    """
    A, owner, rows = stage.onehot, stage.owner, stage.rows
    initial = np.ones(len(stage.indicators)) if start is None else np.asarray(start, float)
    w, RW = _normalise(initial, R, stage)
    converged = False
    iterations = MAX_ITER
    for iteration in range(1, MAX_ITER + 1):
        C = (A * w[:, None]).T @ RW
        E = _inner_weights(C, stage)
        # Mode A: each weight is the covariance of its indicator with its
        # construct's inner proxy, R W E evaluated on the indicator's column.
        G = RW @ E
        updated, RW = _normalise(G[rows, owner], R, stage)
        change = float(np.abs(updated - w).sum())
        w = updated
        if change < STOP_CRITERION:
            converged, iterations = True, iteration
            break
    W = A * w[:, None]
    C = W.T @ R @ W
    d = np.sqrt(np.clip(np.diag(C), 1e-12, None))
    C = C / np.outer(d, d)
    np.fill_diagonal(C, 1.0)
    L = (R @ W) / d
    B, r2 = _regressions(C, stage)
    return _Fit(W=W, C=C, L=L, B=B, r2=r2, iterations=iterations,
                converged=converged)


# --------------------------------------------------------------------------- #
# Point estimate of the two-stage model
# --------------------------------------------------------------------------- #


@dataclass
class PlsPoint:
    """One estimation of the whole design on one dataset."""

    design: PlsDesign
    fit1: Optional[_Fit]
    fit2: _Fit
    #: Standardised stage-two indicators (n, q2).
    Z2: np.ndarray
    #: Stage-two indicator values before standardisation (n, q2).
    X2: np.ndarray
    #: Standardised stage-one indicators, when there is a stage one.
    Z1: Optional[np.ndarray]
    #: Every construct's scores: stage-two constructs and lower-order ones.
    scores: pd.DataFrame
    #: Standardised base columns (n, len(design.base_columns)).
    Zbase: np.ndarray
    n: int

    # -- convenient views -------------------------------------------------- #

    def path_table(self) -> pd.DataFrame:
        stage = self.design.stage2
        rows = []
        for source, target in stage.paths:
            i, j = stage.position[source], stage.position[target]
            rows.append({"source": source, "target": target,
                         "beta": float(self.fit2.B[i, j])})
        return pd.DataFrame(rows)

    def outer_loadings(self) -> Dict[Tuple[str, str], float]:
        """(construct, indicator) -> loading, lower-order constructs from stage one."""
        out: Dict[Tuple[str, str], float] = {}
        for stage, fit in self._measured_stages():
            loadings = fit.loadings(stage)
            for k, block in enumerate(stage.blocks):
                if not self._reported(stage, block):
                    continue
                for position, column in zip(stage.members[k], block.columns):
                    out[(block.key, column)] = float(loadings[position])
        return out

    def _measured_stages(self) -> List[Tuple[Stage, _Fit]]:
        out = [(self.design.stage2, self.fit2)]
        if self.design.stage1 is not None and self.fit1 is not None:
            out.insert(0, (self.design.stage1, self.fit1))
        return out

    def _reported(self, stage: Stage, block: Block) -> bool:
        """Which stage reports a block: lower-order ones in stage one only."""
        if block.kind == KIND_LOC:
            return stage is self.design.stage1
        if block.kind == KIND_HOC:
            return stage is self.design.stage2
        if stage is self.design.stage1:
            return False
        return True


def _stage2_matrix(design: PlsDesign, base: np.ndarray,
                   fit1: Optional[_Fit], Z1: Optional[np.ndarray]) -> np.ndarray:
    """Stage-two indicator values: items, controls, scores and products."""
    stage = design.stage2
    index = {c: i for i, c in enumerate(design.base_columns)}
    columns: List[np.ndarray] = []
    scores1 = Z1 @ fit1.W if (fit1 is not None and Z1 is not None) else None
    if scores1 is not None:
        scores1 = _standardise(scores1)
    s1 = design.stage1
    loc_of = {col: key for key, col in design.loc_column.items()}
    inter = {k: (p, m) for k, p, m in design.interactions}
    for block in stage.blocks:
        for column in block.columns:
            if column in loc_of and scores1 is not None:
                columns.append(scores1[:, s1.position[loc_of[column]]])
            elif column in inter and scores1 is not None:
                p, m = inter[column]
                columns.append(scores1[:, s1.position[p]]
                               * scores1[:, s1.position[m]])
            else:
                columns.append(base[:, index[column]])
    return np.column_stack(columns) if columns else np.zeros((base.shape[0], 0))


def _stage1_matrix(design: PlsDesign, base: np.ndarray) -> np.ndarray:
    index = {c: i for i, c in enumerate(design.base_columns)}
    return base[:, [index[c] for c in design.stage1.indicators]]


def _estimate(design: PlsDesign, base: np.ndarray,
              start: Optional["PlsPoint"] = None) -> PlsPoint:
    """Both stages on one matrix of base columns (rows are cases)."""
    Zbase = _standardise(base)
    fit1 = Z1 = None
    if design.stage1 is not None:
        Z1 = _stage1_matrix(design, Zbase)
        fit1 = _fit(_correlation(Z1), design.stage1,
                    None if start is None or start.fit1 is None
                    else start.fit1.weights(design.stage1))
    # Items keep their own units in stage two, so PLSpredict's errors read in
    # scale points as SmartPLS prints them; scores and products are z-scores.
    X2 = _stage2_matrix(design, base, fit1, Z1)
    Z2 = _standardise(X2)
    fit2 = _fit(_correlation(Z2), design.stage2,
                None if start is None else start.fit2.weights(design.stage2))
    frames = {}
    scores2 = Z2 @ fit2.W
    for k, key in enumerate(design.stage2.keys):
        frames[key] = scores2[:, k]
    if fit1 is not None:
        scores1 = Z1 @ fit1.W
        for k, block in enumerate(design.stage1.blocks):
            if block.kind == KIND_LOC:
                frames[block.key] = scores1[:, k]
    scores = pd.DataFrame(frames)
    return PlsPoint(design=design, fit1=fit1, fit2=fit2, Z2=Z2, X2=X2, Z1=Z1,
                    scores=scores, Zbase=Zbase, n=int(base.shape[0]))


def point_estimate(spec: ModelSpec, frame: pd.DataFrame) -> PlsPoint:
    """Estimate the PLS model once, without bootstrapping.

    Parameters
    ----------
    spec : ModelSpec
        The model.
    frame : pandas.DataFrame
        Items and control columns as generated (reverse items unrecoded).

    Returns
    -------
    PlsPoint
        Weights, loadings, scores and path coefficients of both stages.

    References
    ----------
    Lohmoeller, J.-B. (1989). *Latent Variable Path Modeling with Partial
        Least Squares*. Physica.
    """
    prepared = prepare_frame(spec, frame)
    design = build_design(spec, prepared.columns)
    base = prepared[design.base_columns].to_numpy(dtype=float)
    if base.shape[0] < 3:
        raise SpecificationError(
            "PLS-SEM needs at least three cases.",
            "يحتاج PLS-SEM إلى ثلاث حالات على الأقل.")
    return _estimate(design, base)


# --------------------------------------------------------------------------- #
# Measurement quantities
# --------------------------------------------------------------------------- #


def _alpha(R: np.ndarray) -> float:
    k = R.shape[0]
    if k < 2:
        return float("nan")
    total = float(R.sum())
    return k / (k - 1) * (1.0 - k / total) if total > 0 else float("nan")


def _rho_a(w: np.ndarray) -> float:
    if w.size < 2:
        return 1.0
    ww = float(w @ w)
    denominator = ww ** 2 - float(np.sum(w ** 4))
    if abs(denominator) < 1e-14:
        return float("nan")
    return ww ** 2 * (1.0 - ww) / denominator


def _rho_c(lam: np.ndarray) -> float:
    total = float(np.sum(lam)) ** 2
    error = float(np.sum(1.0 - lam ** 2))
    return total / (total + error) if total + error > 0 else float("nan")


def _vif(R: np.ndarray) -> np.ndarray:
    if R.shape[0] < 2:
        return np.ones(R.shape[0])
    try:
        return np.diag(np.linalg.inv(R))
    except np.linalg.LinAlgError:
        return np.diag(np.linalg.pinv(R))


def _htmt_pair(R: np.ndarray, a: np.ndarray, b: np.ndarray,
               geometric: bool = False) -> float:
    if a.size < 2 or b.size < 2:
        return float("nan")
    between = np.abs(R[np.ix_(a, b)]) if geometric else R[np.ix_(a, b)]
    ia, ib = np.triu_indices(a.size, 1), np.triu_indices(b.size, 1)
    within_a = R[np.ix_(a, a)][ia]
    within_b = R[np.ix_(b, b)][ib]
    if geometric:
        if np.any(within_a <= 0) or np.any(within_b <= 0) or np.any(between <= 0):
            return float("nan")
        g = lambda v: float(np.exp(np.mean(np.log(v))))  # noqa: E731
        return g(between.ravel()) / math.sqrt(g(within_a) * g(within_b))
    denominator = float(np.mean(within_a)) * float(np.mean(within_b))
    if denominator <= 0:
        return float("nan")
    return float(np.mean(between)) / math.sqrt(denominator)


@dataclass
class _Groups:
    """Indicator sets of the constructs judged for discriminant validity."""

    keys: List[str]
    columns: List[List[str]]
    #: Pairs that must not be compared: a higher-order construct with its own
    #: dimensions.
    skip: set


def _discriminant_groups(point: PlsPoint) -> _Groups:
    design = point.design
    keys: List[str] = []
    columns: List[List[str]] = []
    skip = set()
    if design.stage1 is not None:
        for block in design.stage1.blocks:
            if block.kind == KIND_LOC:
                keys.append(block.key)
                columns.append(list(block.columns))
    for block in design.stage2.blocks:
        if block.kind in (KIND_REFLECTIVE, KIND_HOC):
            keys.append(block.key)
            columns.append(list(block.columns))
    for hoc_key, lower in design.hoc.items():
        for loc in lower:
            skip.add(frozenset((hoc_key, loc)))
    return _Groups(keys, columns, skip)


def _extended_matrix(point: PlsPoint) -> Tuple[np.ndarray, List[str]]:
    """Base items plus the stage-two-only columns (scores of dimensions)."""
    names = list(point.design.base_columns)
    blocks = [point.Zbase]
    stage = point.design.stage2
    for k, block in enumerate(stage.blocks):
        for position, column in zip(stage.members[k], block.columns):
            if column not in names:
                names.append(column)
                blocks.append(point.Z2[:, [position]])
    return np.column_stack(blocks), names


def _htmt_matrix(R: np.ndarray, names: List[str], groups: _Groups,
                 geometric: bool = False) -> np.ndarray:
    index = {c: i for i, c in enumerate(names)}
    sets = [np.array([index[c] for c in cols]) for cols in groups.columns]
    f = len(groups.keys)
    H = np.full((f, f), np.nan)
    if f < 2:
        return H
    if geometric:
        for a in range(f):
            for b in range(a + 1, f):
                if frozenset((groups.keys[a], groups.keys[b])) in groups.skip:
                    continue
                H[a, b] = H[b, a] = _htmt_pair(R, sets[a], sets[b], True)
        return H
    # Block sums of the correlation matrix give every mean at once.
    flat = np.concatenate(sets)
    onehot = np.zeros((flat.size, f))
    onehot[np.arange(flat.size),
           np.concatenate([np.full(s.size, k) for k, s in enumerate(sets)])] = 1.0
    sums = onehot.T @ R[np.ix_(flat, flat)] @ onehot
    size = np.array([s.size for s in sets], dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        within = (np.diag(sums) - size) / (size * (size - 1.0))
        within[size < 2] = np.nan
        within[within <= 0] = np.nan
        H = (sums / np.outer(size, size)) / np.sqrt(np.outer(within, within))
    np.fill_diagonal(H, np.nan)
    for pair in groups.skip:
        a, b = tuple(pair)
        if a in groups.keys and b in groups.keys:
            i, j = groups.keys.index(a), groups.keys.index(b)
            H[i, j] = H[j, i] = np.nan
    return H


# --------------------------------------------------------------------------- #
# Structural quantities
# --------------------------------------------------------------------------- #


def _total_effects(B: np.ndarray) -> np.ndarray:
    m = B.shape[0]
    try:
        return np.linalg.inv(np.eye(m) - B) - np.eye(m)
    except np.linalg.LinAlgError:
        total = np.zeros_like(B)
        power = B.copy()
        for _ in range(m):
            total += power
            power = power @ B
        return total


def _chains(stage: Stage) -> List[List[int]]:
    """Every directed chain of two or more paths."""
    m = len(stage.blocks)
    out: List[List[int]] = []

    def walk(chain: List[int]) -> None:
        if len(out) >= MAX_CHAINS:
            return
        for nxt in np.flatnonzero(stage.adjacency[chain[-1], :]):
            if nxt in chain:
                continue
            extended = chain + [int(nxt)]
            if len(extended) >= 3:
                out.append(extended)
            walk(extended)

    for start in range(m):
        walk([start])
    return out


def _chain_value(B: np.ndarray, chain: Sequence[int]) -> float:
    value = 1.0
    for a, b in zip(chain, chain[1:]):
        value *= B[a, b]
    return float(value)


def _f_squared(C: np.ndarray, stage: Stage, r2: np.ndarray
               ) -> Dict[Tuple[int, int], float]:
    out: Dict[Tuple[int, int], float] = {}
    for j in range(C.shape[0]):
        preds = stage.preds[j]
        if not preds.size or not np.isfinite(r2[j]):
            continue
        for i in preds:
            rest = preds[preds != i]
            if rest.size:
                beta = _solve(C[np.ix_(rest, rest)], C[rest, j])
                excluded = float(beta @ C[rest, j])
            else:
                excluded = 0.0
            out[(int(i), j)] = ((r2[j] - excluded) / (1.0 - r2[j])
                                if r2[j] < 1.0 else float("inf"))
    return out


def path_pvalues(point: PlsPoint) -> pd.DataFrame:
    """Path p-values from the regressions on the construct scores.

    A quick stand-in for the bootstrap, for use inside a loop: the standard
    error of a standardised coefficient is
    ``sqrt((1 - R2) / (n - k - 1) * [C_pp^-1]_ii)``.

    Parameters
    ----------
    point : PlsPoint
        An estimation.

    Returns
    -------
    pandas.DataFrame
        ``source``, ``target``, ``beta``, ``se``, ``t``, ``p``.

    References
    ----------
    Cohen, J., Cohen, P., West, S. G., & Aiken, L. S. (2003). *Applied
        Multiple Regression/Correlation Analysis* (3rd ed.). Erlbaum.
    """
    stage, fit, n = point.design.stage2, point.fit2, point.n
    rows = []
    for j in range(len(stage.blocks)):
        preds = stage.predecessors(j)
        if not preds.size:
            continue
        k = preds.size
        dof = max(n - k - 1, 1)
        inverse = np.linalg.pinv(fit.C[np.ix_(preds, preds)])
        residual = max(1.0 - float(fit.r2[j]), 1e-12)
        for position, i in enumerate(preds):
            se = math.sqrt(max(residual / dof * inverse[position, position], 1e-18))
            beta = float(fit.B[i, j])
            t = beta / se
            rows.append({"source": stage.keys[i], "target": stage.keys[j],
                         "beta": beta, "se": se, "t": t,
                         "p": float(2.0 * stats.t.sf(abs(t), dof))})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Model fit
# --------------------------------------------------------------------------- #


def _implied(fit: _Fit, stage: Stage, R: np.ndarray, Phi: np.ndarray) -> np.ndarray:
    """Composite-model implied indicator correlations (Henseler et al., 2014)."""
    lam = fit.loadings(stage)
    owner = stage.owner
    Sigma = (lam[:, None] * lam[None, :]) * Phi[np.ix_(owner, owner)]
    same = owner[:, None] == owner[None, :]
    Sigma[same] = R[same]
    np.fill_diagonal(Sigma, 1.0)
    return Sigma


def _structural_phi(fit: _Fit, stage: Stage) -> np.ndarray:
    m = fit.C.shape[0]
    exogenous = [j for j in range(m) if not stage.adjacency[:, j].any()]
    Psi = np.zeros((m, m))
    Psi[np.ix_(exogenous, exogenous)] = fit.C[np.ix_(exogenous, exogenous)]
    for j in range(m):
        if j not in exogenous:
            Psi[j, j] = 1.0 - (fit.r2[j] if np.isfinite(fit.r2[j]) else 0.0)
    A = np.linalg.inv(np.eye(m) - fit.B.T)
    return A @ Psi @ A.T


def _fit_measures(R: np.ndarray, Sigma: np.ndarray, n: int) -> Dict[str, float]:
    p = R.shape[0]
    residual = R - Sigma
    rows, cols = np.tril_indices(p)
    srmr = math.sqrt(float(np.sum(residual[rows, cols] ** 2)) / (p * (p + 1) / 2))
    d_uls = 0.5 * float(np.sum(residual ** 2))
    out = {"srmr": srmr, "d_uls": d_uls, "d_g": float("nan"),
           "chi_square": float("nan"), "nfi": float("nan")}
    try:
        sign_s, logdet_s = np.linalg.slogdet(R)
        sign_m, logdet_m = np.linalg.slogdet(Sigma)
        if sign_s <= 0 or sign_m <= 0:
            return out
        ratio = _sla.solve(R, Sigma, assume_a="pos")
        eig = np.real(np.linalg.eigvals(ratio))
        if np.all(eig > 0):
            out["d_g"] = 0.5 * float(np.sum(np.log(eig) ** 2))
        f_ml = logdet_m - logdet_s + float(np.trace(_sla.solve(Sigma, R,
                                                                assume_a="pos"))) - p
        chi = max((n - 1) * f_ml, 0.0)
        null = (n - 1) * (-logdet_s)
        out["chi_square"] = chi
        out["nfi"] = 1.0 - chi / null if null > 0 else float("nan")
    except (np.linalg.LinAlgError, ValueError):
        pass
    return out


def _rms_theta(fit: _Fit, stage: Stage, R: np.ndarray) -> float:
    lam = fit.loadings(stage)
    owner = stage.owner
    multi = np.array([len(stage.members[owner[i]]) > 1 for i in range(len(owner))])
    keep = np.flatnonzero(multi)
    if keep.size < 2:
        return float("nan")
    L = fit.L
    lam_k = lam[keep]
    own = owner[keep]
    cross_ij = L[np.ix_(keep, own)].T      # [a, b] = corr(x_b, Y_own(a))
    Theta = (R[np.ix_(keep, keep)] - lam_k[:, None] * cross_ij
             - lam_k[None, :] * cross_ij.T
             + lam_k[:, None] * lam_k[None, :] * fit.C[np.ix_(own, own)])
    d = np.sqrt(np.clip(np.diag(Theta), 1e-12, None))
    Theta = Theta / np.outer(d, d)
    between = own[:, None] != own[None, :]
    upper = np.triu(between, 1)
    values = Theta[upper]
    return float(math.sqrt(np.mean(values ** 2))) if values.size else float("nan")


# --------------------------------------------------------------------------- #
# Prediction
# --------------------------------------------------------------------------- #


def _blindfold(point: PlsPoint, distance: int = BLINDFOLDING_DISTANCE
               ) -> Dict[str, float]:
    """Stone-Geisser Q2 by cross-validated redundancy."""
    stage = point.design.stage2
    warm = point.fit2.weights(stage)
    X = point.X2
    n = X.shape[0]
    out: Dict[str, float] = {}
    for j in stage.endogenous():
        if stage.blocks[j].kind not in _MEASURED:
            continue
        cols = stage.members[j]
        k = cols.size
        flat = (np.arange(n)[:, None] * k + np.arange(k)[None, :])
        sse = sso = 0.0
        for d in range(distance):
            _cancel.check()
            mask = (flat % distance) == d
            if not mask.any():
                continue
            Xd = X.copy()
            block = Xd[:, cols]
            kept = np.where(mask, np.nan, block)
            means = np.nanmean(kept, axis=0)
            block = np.where(mask, means[None, :], block)
            Xd[:, cols] = block
            mu = Xd.mean(axis=0)
            sd = Xd.std(axis=0, ddof=1)
            sd[sd <= 1e-12] = 1.0
            Zd = (Xd - mu) / sd
            fit = _fit(_correlation(Zd), stage, warm)
            scores = Zd @ fit.W
            preds = stage.predecessors(j)
            predicted = scores[:, preds] @ fit.B[preds, j]
            lam = fit.L[cols, j]
            truth = (X[:, cols] - mu[cols]) / sd[cols]
            guess = predicted[:, None] * lam[None, :]
            sse += float(np.sum(((truth - guess) ** 2)[mask]))
            sso += float(np.sum((truth ** 2)[mask]))
        out[stage.keys[j]] = 1.0 - sse / sso if sso > 0 else float("nan")
    return out


def _predict(point: PlsPoint, repetitions: int, seed: int,
             folds: int = PREDICT_FOLDS) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """PLSpredict with the earliest-antecedents scheme and an LM benchmark."""
    stage = point.design.stage2
    warm = point.fit2.weights(stage)
    X = point.X2
    n = X.shape[0]
    endogenous = [j for j in stage.endogenous()
                  if stage.blocks[j].kind in _MEASURED]
    exogenous = [j for j in range(len(stage.blocks))
                 if not stage.adjacency[:, j].any()]
    if not endogenous or not exogenous or n < 2 * folds:
        return pd.DataFrame(), pd.DataFrame()
    targets = np.concatenate([stage.members[j] for j in endogenous])
    inputs = np.concatenate([stage.members[j] for j in exogenous])
    rng = np.random.default_rng(seed)
    q = len(targets)
    acc = {name: np.zeros(q) for name in ("pls_sse", "pls_sae", "lm_sse",
                                          "lm_sae", "naive_sse")}
    lv = {name: np.zeros(len(endogenous)) for name in ("sse", "sae", "naive")}
    for _rep in range(max(int(repetitions), 1)):
        order = rng.permutation(n)
        for test in np.array_split(order, folds):
            _cancel.check()
            train = np.setdiff1d(order, test, assume_unique=False)
            Xtr, Xte = X[train], X[test]
            mu = Xtr.mean(axis=0)
            sd = Xtr.std(axis=0, ddof=1)
            sd[sd <= 1e-12] = 1.0
            Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
            fit = _fit(_correlation(Ztr), stage, warm)
            total = _total_effects(fit.B)
            scores_te = Zte @ fit.W
            eta = scores_te[:, exogenous] @ total[np.ix_(exogenous, endogenous)]
            lam = fit.loadings(stage)
            guess = np.empty((len(test), q))
            column = 0
            for e, j in enumerate(endogenous):
                for position in stage.members[j]:
                    guess[:, column] = (eta[:, e] * lam[position] * sd[position]
                                        + mu[position])
                    column += 1
            truth = Xte[:, targets]
            acc["pls_sse"] += np.sum((truth - guess) ** 2, axis=0)
            acc["pls_sae"] += np.sum(np.abs(truth - guess), axis=0)
            acc["naive_sse"] += np.sum((truth - mu[targets]) ** 2, axis=0)
            design_tr = np.column_stack([np.ones(len(train)), Xtr[:, inputs]])
            design_te = np.column_stack([np.ones(len(test)), Xte[:, inputs]])
            coef = np.linalg.lstsq(design_tr, Xtr[:, targets], rcond=None)[0]
            lm = design_te @ coef
            acc["lm_sse"] += np.sum((truth - lm) ** 2, axis=0)
            acc["lm_sae"] += np.sum(np.abs(truth - lm), axis=0)
            actual = scores_te[:, endogenous]
            lv["sse"] += np.sum((actual - eta) ** 2, axis=0)
            lv["sae"] += np.sum(np.abs(actual - eta), axis=0)
            lv["naive"] += np.sum(actual ** 2, axis=0)
    total_n = n * max(int(repetitions), 1)
    names = [stage.indicators[i] for i in targets]
    owners = [stage.keys[stage.owner[i]] for i in targets]
    pls_rmse = np.sqrt(acc["pls_sse"] / total_n)
    lm_rmse = np.sqrt(acc["lm_sse"] / total_n)
    pls_mae = acc["pls_sae"] / total_n
    lm_mae = acc["lm_sae"] / total_n
    indicators = pd.DataFrame({
        "construct": owners, "indicator": names,
        "q2_predict": 1.0 - acc["pls_sse"] / np.maximum(acc["naive_sse"], 1e-12),
        "pls_rmse": pls_rmse, "lm_rmse": lm_rmse,
        "pls_mae": pls_mae, "lm_mae": lm_mae,
        "verdict": np.where(pls_rmse <= lm_rmse, "pass", "fail"),
    })
    constructs = pd.DataFrame({
        "construct": [stage.keys[j] for j in endogenous],
        "q2_predict": 1.0 - lv["sse"] / np.maximum(lv["naive"], 1e-12),
        "rmse": np.sqrt(lv["sse"] / total_n),
        "mae": lv["sae"] / total_n,
    })
    return indicators, constructs


# --------------------------------------------------------------------------- #
# The full report
# --------------------------------------------------------------------------- #


@dataclass
class PlsReport:
    """Every PLS-SEM assessment of one dataset, as tables and flags."""

    n: int
    iterations: int
    converged: bool
    bootstrap_samples: int
    two_stage: bool
    outer: pd.DataFrame
    reliability: pd.DataFrame
    fornell_larcker: pd.DataFrame
    htmt: pd.DataFrame
    htmt_inference: pd.DataFrame
    htmt2: pd.DataFrame
    cross_loadings: pd.DataFrame
    inner_vif: pd.DataFrame
    paths: pd.DataFrame
    r_squared: pd.DataFrame
    indirect: pd.DataFrame
    total_effects: pd.DataFrame
    model_fit: pd.DataFrame
    predict: pd.DataFrame
    predict_constructs: pd.DataFrame
    collinearity: pd.DataFrame
    gof: float
    flags: List[str] = field(default_factory=list)
    point: Optional[PlsPoint] = None

    def tables(self) -> Dict[str, pd.DataFrame]:
        """Every table by a stable key, in reporting order."""
        return {
            "pls.outer": self.outer,
            "pls.reliability": self.reliability,
            "pls.fornell": self.fornell_larcker,
            "pls.htmt": self.htmt,
            "pls.htmt_ci": self.htmt_inference,
            "pls.htmt2": self.htmt2,
            "pls.cross": self.cross_loadings,
            "pls.inner_vif": self.inner_vif,
            "pls.paths": self.paths,
            "pls.r2": self.r_squared,
            "pls.indirect": self.indirect,
            "pls.total": self.total_effects,
            "pls.fit": self.model_fit,
            "pls.predict": self.predict,
            "pls.predict_lv": self.predict_constructs,
            "pls.collinearity": self.collinearity,
        }

    def construct_measures(self) -> Dict[str, Dict[str, float]]:
        """Reliability row of each construct, keyed by its name."""
        out: Dict[str, Dict[str, float]] = {}
        for _i, row in self.reliability.iterrows():
            out[str(row["construct"])] = {k: row[k] for k in self.reliability.columns
                                          if k != "construct"}
        return out


def _percentile(samples: np.ndarray, q: float) -> np.ndarray:
    if samples.shape[0] == 0:
        return np.full(samples.shape[1], np.nan)
    return np.nanpercentile(samples, q, axis=0)


def _p_from_t(t: np.ndarray, dof: int) -> np.ndarray:
    return 2.0 * stats.t.sf(np.abs(t), max(dof, 1))


@dataclass
class _Stats:
    """Named statistics of one estimation, flattened for the bootstrap."""

    names: List[str]
    values: np.ndarray


def _collect(point: PlsPoint, chains: List[List[int]],
             groups: _Groups) -> _Stats:
    names: List[str] = []
    values: List[float] = []
    for stage, fit in point._measured_stages():
        loadings = fit.loadings(stage)
        weights = fit.weights(stage)
        for k, block in enumerate(stage.blocks):
            if not point._reported(stage, block):
                continue
            for position, column in zip(stage.members[k], block.columns):
                names.append(f"L|{block.key}|{column}")
                values.append(loadings[position])
                names.append(f"W|{block.key}|{column}")
                values.append(weights[position])
    stage, fit = point.design.stage2, point.fit2
    for source, target in stage.paths:
        i, j = stage.position[source], stage.position[target]
        names.append(f"P|{source}|{target}")
        values.append(fit.B[i, j])
    for j in stage.endogenous():
        names.append(f"R2|{stage.keys[j]}")
        values.append(fit.r2[j])
    for chain in chains:
        names.append("I|" + "|".join(stage.keys[c] for c in chain))
        values.append(_chain_value(fit.B, chain))
    total = _total_effects(fit.B)
    direct = fit.B
    m = len(stage.blocks)
    for i in range(m):
        for j in range(m):
            if abs(total[i, j]) > 0 or stage.adjacency[i, j]:
                names.append(f"T|{stage.keys[i]}|{stage.keys[j]}")
                values.append(total[i, j])
                names.append(f"TI|{stage.keys[i]}|{stage.keys[j]}")
                values.append(total[i, j] - direct[i, j])
    R, cols = _extended_matrix(point)
    H = _htmt_matrix(_correlation(R), cols, groups)
    f = len(groups.keys)
    for a in range(f):
        for b in range(a + 1, f):
            names.append(f"H|{groups.keys[a]}|{groups.keys[b]}")
            values.append(H[a, b])
    return _Stats(names, np.asarray(values, dtype=float))


def _verdict(passed: bool) -> str:
    return "pass" if passed else "fail"


def _r2_level(value: float) -> str:
    if not np.isfinite(value):
        return ""
    if value >= 0.75:
        return "substantial"
    if value >= 0.50:
        return "moderate"
    if value >= 0.25:
        return "weak"
    return "very weak"


def _f2_size(value: float) -> str:
    if not np.isfinite(value):
        return ""
    if value >= 0.35:
        return "large"
    if value >= 0.15:
        return "medium"
    if value >= 0.02:
        return "small"
    return "none"


def _q2_size(value: float) -> str:
    if not np.isfinite(value):
        return ""
    if value >= 0.35:
        return "large"
    if value >= 0.15:
        return "medium"
    if value > 0.0:
        return "small"
    return "none"


def analyse(spec: ModelSpec, frame: pd.DataFrame, *, bootstrap: int = 1000,
            seed: int = 0, predict_repetitions: int = 10,
            blindfolding_distance: int = BLINDFOLDING_DISTANCE,
            fit_bootstrap: Optional[int] = None,
            htmt_threshold: float = HTMT_CONSERVATIVE,
            alpha: float = 0.05,
            progress: Optional[Any] = None) -> PlsReport:
    """Estimate the model by PLS-SEM and assess it completely.

    Parameters
    ----------
    spec : ModelSpec
        The model.
    frame : pandas.DataFrame
        Control columns and items as generated
        (:attr:`GeneratedDataset.model_frame`).
    bootstrap : int, default 1000
        Bootstrap resamples for t, p and confidence intervals (0 skips the
        bootstrap).
    seed : int
        Seed of the resampling and of the PLSpredict folds.
    predict_repetitions : int, default 10
        Repetitions of the 10-fold PLSpredict (0 skips it).
    blindfolding_distance : int, default 7
        Omission distance of the blindfolding (0 skips it).
    fit_bootstrap : int, optional
        Resamples of the exact fit test; defaults to ``min(bootstrap, 500)``.
    htmt_threshold : float, default 0.85
        Threshold the HTMT verdicts use.
    alpha : float, default 0.05
        Significance level of the verdicts.
    progress : callable, optional
        ``progress(fraction)`` while the bootstrap runs.

    Returns
    -------
    PlsReport
        Every table of a PLS-SEM results section.

    References
    ----------
    Hair, J. F., Risher, J. J., Sarstedt, M., & Ringle, C. M. (2019). When to
        use and how to report the results of PLS-SEM. *European Business
        Review*, 31(1), 2-24.
    """
    prepared = prepare_frame(spec, frame)
    design = build_design(spec, prepared.columns)
    base = prepared[design.base_columns].to_numpy(dtype=float)
    n = base.shape[0]
    if n < 3:
        raise SpecificationError("PLS-SEM needs at least three cases.",
                                 "يحتاج PLS-SEM إلى ثلاث حالات على الأقل.")
    point = _estimate(design, base)
    stage2, fit2 = design.stage2, point.fit2
    groups = _discriminant_groups(point)
    chains = _chains(stage2)
    original = _collect(point, chains, groups)
    flags: List[str] = []

    # -- bootstrap --------------------------------------------------------- #
    B = max(int(bootstrap), 0)
    rng = np.random.default_rng(seed)
    samples = np.full((B, original.values.size), np.nan)
    for b in range(B):
        if b % 25 == 0:
            _cancel.check()
            if progress is not None:
                progress(0.85 * b / max(B, 1))
        rows = rng.integers(0, n, n)
        try:
            resampled = _estimate(design, base[rows], start=point)
            stats_b = _collect(resampled, chains, groups)
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            continue
        if stats_b.values.size == samples.shape[1]:
            samples[b] = stats_b.values
    valid = samples[np.isfinite(samples).any(axis=1)] if B else samples
    boot = {}
    if valid.shape[0] >= 2:
        # Statistics undefined in the data (an HTMT of a skipped pair) are
        # NaN in every resample; their summaries stay NaN without a warning.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sd = np.nanstd(valid, axis=0, ddof=1)
            mean = np.nanmean(valid, axis=0)
            lo, hi = _percentile(valid, 2.5), _percentile(valid, 97.5)
            upper95 = _percentile(valid, 95.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.abs(original.values) / sd
        p = _p_from_t(t, valid.shape[0] - 1)
        for k, name in enumerate(original.names):
            boot[name] = {"mean": mean[k], "sd": sd[k], "t": t[k], "p": p[k],
                          "lo": lo[k], "hi": hi[k], "upper95": upper95[k]}
    value_of = dict(zip(original.names, original.values))

    def b(name: str, key: str) -> float:
        return float(boot.get(name, {}).get(key, np.nan))

    # -- outer model ------------------------------------------------------- #
    outer_rows = []
    reliability_rows = []
    ave_of: Dict[str, float] = {}
    for stage, fit in point._measured_stages():
        Z = point.Z1 if stage is design.stage1 else point.Z2
        R = _correlation(Z)
        loadings = fit.loadings(stage)
        weights = fit.weights(stage)
        for k, block in enumerate(stage.blocks):
            if not point._reported(stage, block):
                continue
            idx = stage.members[k]
            vif = _vif(R[np.ix_(idx, idx)])
            measured = block.kind in _MEASURED
            # A single indicator is its construct: its loading is 1 in every
            # resample, so it has no sampling distribution to test.
            tested = measured and len(idx) > 1
            nan = float("nan")
            for position, column, v in zip(idx, block.columns, vif):
                name = f"L|{block.key}|{column}"
                lam = float(loadings[position])
                outer_rows.append({
                    "construct": block.key, "indicator": column,
                    "loading": lam,
                    "t": b(name, "t") if tested else nan,
                    "p": b(name, "p") if tested else nan,
                    "ci_lo": b(name, "lo") if tested else nan,
                    "ci_hi": b(name, "hi") if tested else nan,
                    "weight": float(weights[position]),
                    "weight_p": b(f"W|{block.key}|{column}", "p") if tested else nan,
                    "indicator_reliability": lam ** 2,
                    "vif": float(v),
                    "verdict": (_verdict(lam >= LOADING_FLOOR and v < VIF_CEILING)
                                if measured and len(idx) > 1 else ""),
                })
            if not measured:
                continue
            lam = loadings[idx]
            w = weights[idx]
            alpha_value = _alpha(R[np.ix_(idx, idx)])
            rho_a = _rho_a(w)
            rho_c = _rho_c(lam) if idx.size > 1 else 1.0
            ave = float(np.mean(lam ** 2)) if idx.size > 1 else 1.0
            ave_of[block.key] = ave
            ok = (idx.size > 1 and rho_c >= RELIABILITY_FLOOR
                  and rho_c <= RELIABILITY_CEILING and ave >= AVE_FLOOR
                  and (not np.isfinite(alpha_value) or alpha_value >= RELIABILITY_FLOOR))
            reliability_rows.append({
                "construct": block.key, "level": block.kind,
                "n_items": int(idx.size), "alpha": alpha_value,
                "rho_a": rho_a, "rho_c": rho_c, "ave": ave,
                "sqrt_ave": math.sqrt(max(ave, 0.0)),
                "verdict": _verdict(ok),
            })
            label = block.key
            if idx.size > 1:
                low = [c for c, value in zip(block.columns, lam)
                       if value < LOADING_FLOOR]
                if low:
                    flags.append(_bilingual(
                        f"{label}: outer loading below {LOADING_FLOOR} for "
                        f"{', '.join(low)}.",
                        f"{label}: تشبع خارجي أقل من {LOADING_FLOOR} للمؤشرات "
                        f"{'، '.join(low)}."))
                if rho_c > RELIABILITY_CEILING:
                    flags.append(_bilingual(
                        f"{label}: rho_C = {rho_c:.3f} is above "
                        f"{RELIABILITY_CEILING}, which suggests redundant items.",
                        f"{label}: rho_C = {rho_c:.3f} أعلى من "
                        f"{RELIABILITY_CEILING}، ما يشير إلى عبارات مكررة المعنى."))
                if ave < AVE_FLOOR:
                    flags.append(_bilingual(
                        f"{label}: AVE = {ave:.3f} is below {AVE_FLOOR}.",
                        f"{label}: متوسط التباين المستخلص {ave:.3f} أقل من "
                        f"{AVE_FLOOR}."))
    outer = pd.DataFrame(outer_rows)
    reliability = pd.DataFrame(reliability_rows)

    # -- discriminant validity --------------------------------------------- #
    Rext, ext_names = _extended_matrix(point)
    Rext = _correlation(Rext)
    H = _htmt_matrix(Rext, ext_names, groups)
    H2 = _htmt_matrix(Rext, ext_names, groups, geometric=True)
    keys = groups.keys
    f = len(keys)
    score_frame = point.scores[[k for k in keys if k in point.scores.columns]]
    Cs = score_frame.corr().reindex(index=keys, columns=keys).to_numpy(dtype=float)
    FL = Cs.copy()
    fl_rows_failed: List[str] = []
    for a, key in enumerate(keys):
        FL[a, a] = math.sqrt(max(ave_of.get(key, np.nan), 0.0))
        for b2 in range(f):
            if b2 != a and frozenset((key, keys[b2])) in groups.skip:
                FL[a, b2] = np.nan
    for a in range(f):
        others = [abs(FL[a, c]) for c in range(f) if c != a and np.isfinite(FL[a, c])]
        if others and not FL[a, a] > max(others):
            fl_rows_failed.append(keys[a])
    fornell = pd.DataFrame(FL, index=keys, columns=keys)
    htmt = pd.DataFrame(H, index=keys, columns=keys)
    htmt2 = pd.DataFrame(H2, index=keys, columns=keys)
    for key in fl_rows_failed:
        flags.append(_bilingual(
            f"Fornell-Larcker fails for {key}.",
            f"لم يتحقق معيار فورنيل-لاركر للمتغير {key}."))
    inference_rows = []
    for a in range(f):
        for c in range(a + 1, f):
            value = H[a, c]
            if not np.isfinite(value):
                continue
            name = f"H|{keys[a]}|{keys[c]}"
            upper = b(name, "upper95")
            inference_rows.append({
                "construct_a": keys[a], "construct_b": keys[c], "htmt": value,
                "ci_hi": upper, "htmt2": H2[a, c],
                "verdict": _verdict(abs(value) < htmt_threshold
                                    and (not np.isfinite(upper)
                                         or upper < HTMT_LIBERAL)),
            })
            if abs(value) >= htmt_threshold:
                flags.append(_bilingual(
                    f"HTMT between {keys[a]} and {keys[c]} is {value:.3f}, at or "
                    f"above {htmt_threshold}.",
                    f"قيمة HTMT بين {keys[a]} و {keys[c]} تساوي {value:.3f}، "
                    f"وهي لا تقل عن {htmt_threshold}."))
    htmt_inference = pd.DataFrame(inference_rows)

    # Cross-loadings: every item against every item-level construct's scores.
    item_keys = [k for k, cols in zip(keys, groups.columns)
                 if all(c in design.base_columns for c in cols)
                 and k in point.scores.columns]
    cross_rows = []
    if item_keys:
        S = _standardise(point.scores[item_keys].to_numpy(dtype=float))
        for key, cols in zip(keys, groups.columns):
            if key not in item_keys:
                continue
            for column in cols:
                x = point.Zbase[:, design.base_columns.index(column)]
                values = (x @ S) / max(n - 1, 1)
                row: Dict[str, Any] = {"indicator": column, "construct": key}
                row.update({other: float(v) for other, v in zip(item_keys, values)})
                row["verdict"] = _verdict(all(
                    row[key] > row[o] for o in item_keys if o != key))
                cross_rows.append(row)
    cross_loadings = pd.DataFrame(cross_rows)

    # -- structural model -------------------------------------------------- #
    f2 = _f_squared(fit2.C, stage2, fit2.r2)
    vif_rows = []
    for j in stage2.endogenous():
        preds = stage2.predecessors(j)
        values = _vif(fit2.C[np.ix_(preds, preds)])
        for i, v in zip(preds, values):
            vif_rows.append({"source": stage2.keys[i], "target": stage2.keys[j],
                             "vif": float(v),
                             "verdict": _verdict(v < VIF_IDEAL)})
            if v >= VIF_CEILING:
                flags.append(_bilingual(
                    f"Collinearity: VIF of {stage2.keys[i]} predicting "
                    f"{stage2.keys[j]} is {v:.2f}.",
                    f"تداخل خطي: VIF للمتغير {stage2.keys[i]} في التنبؤ بـ "
                    f"{stage2.keys[j]} يساوي {v:.2f}."))
    inner_vif = pd.DataFrame(vif_rows)

    path_rows = []
    for source, target in stage2.paths:
        i, j = stage2.position[source], stage2.position[target]
        name = f"P|{source}|{target}"
        beta = float(fit2.B[i, j])
        p_value = b(name, "p")
        requested = design.requested.get((source, target))
        path_rows.append({
            "source": source, "target": target, "beta": beta,
            "mean": b(name, "mean"), "sd": b(name, "sd"), "t": b(name, "t"),
            "p": p_value, "ci_lo": b(name, "lo"), "ci_hi": b(name, "hi"),
            "f2": f2.get((i, j), np.nan), "f2_size": _f2_size(f2.get((i, j), np.nan)),
            "requested": ("" if requested is None else
                          "significant" if requested else "not significant"),
            "realised": ("" if not np.isfinite(p_value) else
                         "significant" if p_value < alpha else "not significant"),
        })
    paths = pd.DataFrame(path_rows)

    q2 = _blindfold(point, blindfolding_distance) if blindfolding_distance else {}
    predict_items, predict_lv = (
        _predict(point, predict_repetitions, seed + 1)
        if predict_repetitions else (pd.DataFrame(), pd.DataFrame()))
    q2_predict = ({str(r["construct"]): float(r["q2_predict"])
                   for _i, r in predict_lv.iterrows()}
                  if not predict_lv.empty else {})
    r2_rows = []
    for j in stage2.endogenous():
        key = stage2.keys[j]
        k = stage2.predecessors(j).size
        r2 = float(fit2.r2[j])
        adj = 1.0 - (1.0 - r2) * (n - 1) / max(n - k - 1, 1)
        r2_rows.append({
            "construct": key, "r2": r2, "r2_adj": adj,
            "r2_p": b(f"R2|{key}", "p"), "r2_level": _r2_level(r2),
            "q2": q2.get(key, np.nan), "q2_size": _q2_size(q2.get(key, np.nan)),
            "q2_predict": q2_predict.get(key, np.nan),
        })
    r_squared = pd.DataFrame(r2_rows)

    total = _total_effects(fit2.B)
    indirect_rows = []
    declared = {tuple(chain): wanted for chain, wanted in design.declared_chains}
    for chain in chains:
        keys_chain = [stage2.keys[c] for c in chain]
        name = "I|" + "|".join(keys_chain)
        value = float(value_of[name])
        p_value = b(name, "p")
        source, target = chain[0], chain[-1]
        direct = float(fit2.B[source, target]) if stage2.adjacency[source, target] else np.nan
        direct_p = (b(f"P|{keys_chain[0]}|{keys_chain[-1]}", "p")
                    if stage2.adjacency[source, target] else np.nan)
        total_effect = float(total[source, target])
        vaf = value / total_effect if (np.isfinite(direct)
                                       and abs(total_effect) > 1e-12) else np.nan
        indirect_rows.append({
            "chain": " → ".join(keys_chain), "indirect": value,
            "sd": b(name, "sd"), "t": b(name, "t"), "p": p_value,
            "ci_lo": b(name, "lo"), "ci_hi": b(name, "hi"),
            "direct": direct, "direct_p": direct_p, "total": total_effect,
            "vaf": vaf,
            "mediation": _mediation_type(value, p_value, direct, direct_p, alpha),
            "requested": ("" if tuple(keys_chain) not in declared else
                          "significant" if declared[tuple(keys_chain)]
                          else "not significant"),
        })
    indirect = pd.DataFrame(indirect_rows)

    total_rows = []
    m = len(stage2.blocks)
    for i in range(m):
        for j in range(m):
            name = f"T|{stage2.keys[i]}|{stage2.keys[j]}"
            if name not in value_of:
                continue
            total_rows.append({
                "source": stage2.keys[i], "target": stage2.keys[j],
                "direct": float(fit2.B[i, j]),
                "total_indirect": float(value_of[f"TI|{stage2.keys[i]}|{stage2.keys[j]}"]),
                "total_indirect_p": b(f"TI|{stage2.keys[i]}|{stage2.keys[j]}", "p"),
                "total": float(value_of[name]), "t": b(name, "t"),
                "p": b(name, "p"), "ci_lo": b(name, "lo"), "ci_hi": b(name, "hi"),
            })
    total_effects = pd.DataFrame(total_rows)

    # -- model fit --------------------------------------------------------- #
    R2m = _correlation(point.Z2)
    saturated = _fit_measures(R2m, _implied(fit2, stage2, R2m, fit2.C), n)
    try:
        phi = _structural_phi(fit2, stage2)
        estimated = _fit_measures(R2m, _implied(fit2, stage2, R2m, phi), n)
    except np.linalg.LinAlgError:
        estimated = {k: np.nan for k in saturated}
    rms_theta = _rms_theta(fit2, stage2, R2m)
    exact = _exact_fit_test(point, fit_bootstrap if fit_bootstrap is not None
                            else min(B, 500), seed + 2)
    fit_rows = [
        {"index": "srmr", "saturated": saturated["srmr"],
         "estimated": estimated["srmr"], "threshold": f"< {SRMR_CEILING}",
         "hi95": exact.get("srmr95", np.nan), "hi99": exact.get("srmr99", np.nan),
         "verdict": _verdict(estimated["srmr"] < SRMR_CEILING)},
        {"index": "d_uls", "saturated": saturated["d_uls"],
         "estimated": estimated["d_uls"], "threshold": "< HI95",
         "hi95": exact.get("d_uls95", np.nan), "hi99": exact.get("d_uls99", np.nan),
         "verdict": ("" if not np.isfinite(exact.get("d_uls95", np.nan)) else
                     _verdict(estimated["d_uls"] < exact["d_uls95"]))},
        {"index": "d_g", "saturated": saturated["d_g"],
         "estimated": estimated["d_g"], "threshold": "< HI95",
         "hi95": exact.get("d_g95", np.nan), "hi99": exact.get("d_g99", np.nan),
         "verdict": ("" if not np.isfinite(exact.get("d_g95", np.nan)) else
                     _verdict(estimated["d_g"] < exact["d_g95"]))},
        {"index": "chi_square", "saturated": saturated["chi_square"],
         "estimated": estimated["chi_square"], "threshold": "",
         "hi95": np.nan, "hi99": np.nan, "verdict": ""},
        {"index": "nfi", "saturated": saturated["nfi"],
         "estimated": estimated["nfi"], "threshold": f"> {NFI_FLOOR}",
         "hi95": np.nan, "hi99": np.nan,
         "verdict": _verdict(estimated["nfi"] > NFI_FLOOR)},
        {"index": "rms_theta", "saturated": rms_theta, "estimated": rms_theta,
         "threshold": f"< {RMS_THETA_CEILING}", "hi95": np.nan, "hi99": np.nan,
         "verdict": _verdict(rms_theta < RMS_THETA_CEILING)
         if np.isfinite(rms_theta) else ""},
    ]
    model_fit = pd.DataFrame(fit_rows)

    # -- collinearity and GoF ---------------------------------------------- #
    substantive = [k for k in stage2.keys
                   if stage2.blocks[stage2.position[k]].kind in (KIND_REFLECTIVE, KIND_HOC)]
    collinearity_rows = []
    if len(substantive) >= 2:
        positions = [stage2.position[k] for k in substantive]
        values = _vif(fit2.C[np.ix_(positions, positions)])
        for key, v in zip(substantive, values):
            collinearity_rows.append({"construct": key, "vif": float(v),
                                      "threshold": f"< {FULL_VIF_CEILING}",
                                      "verdict": _verdict(v < FULL_VIF_CEILING)})
    collinearity = pd.DataFrame(collinearity_rows)
    aves = [ave_of[k] for k, cols in zip(groups.keys, groups.columns)
            if k in ave_of and len(cols) > 1 and k in stage2.position]
    r2s = [float(fit2.r2[j]) for j in stage2.endogenous()
           if stage2.blocks[j].kind in _MEASURED]
    gof = (math.sqrt(float(np.mean(aves)) * float(np.mean(r2s)))
           if aves and r2s else float("nan"))

    if not (fit2.converged and (point.fit1 is None or point.fit1.converged)):
        flags.append(_bilingual(
            f"The PLS algorithm did not converge within {MAX_ITER} iterations.",
            f"لم تتقارب خوارزمية PLS خلال {MAX_ITER} تكرارًا."))
    return PlsReport(
        n=n, iterations=int(fit2.iterations), converged=bool(fit2.converged),
        bootstrap_samples=int(valid.shape[0]) if B else 0,
        two_stage=design.two_stage, outer=outer, reliability=reliability,
        fornell_larcker=fornell, htmt=htmt, htmt_inference=htmt_inference,
        htmt2=htmt2, cross_loadings=cross_loadings, inner_vif=inner_vif,
        paths=paths, r_squared=r_squared, indirect=indirect,
        total_effects=total_effects, model_fit=model_fit,
        predict=predict_items, predict_constructs=predict_lv,
        collinearity=collinearity, gof=gof, flags=flags, point=point)


def _mediation_type(indirect: float, p_indirect: float, direct: float,
                    p_direct: float, alpha: float) -> str:
    """Zhao, Lynch & Chen (2010), as Hair et al. (2022) label the outcomes."""
    if not np.isfinite(p_indirect):
        return ""
    indirect_sig = p_indirect < alpha
    direct_sig = np.isfinite(direct) and np.isfinite(p_direct) and p_direct < alpha
    if indirect_sig and direct_sig:
        return ("complementary partial mediation" if indirect * direct > 0
                else "competitive partial mediation")
    if indirect_sig:
        return "full mediation (indirect only)"
    if direct_sig:
        return "no mediation (direct only)"
    return "no effect"


def _exact_fit_test(point: PlsPoint, resamples: int, seed: int) -> Dict[str, float]:
    """Bootstrap quantiles of SRMR, d_ULS and d_G under the model.

    The data are first transformed so the estimated model holds exactly,
    ``Z* = Z S^-1/2 Sigma^1/2`` (Bollen & Stine, 1992), and the
    discrepancies of resamples of ``Z*`` give their distribution under the
    null hypothesis of exact fit (Dijkstra & Henseler, 2015).
    """
    if resamples < 20:
        return {}
    stage, fit = point.design.stage2, point.fit2
    warm = fit.weights(stage)
    Z = point.Z2
    S = _correlation(Z)
    try:
        Sigma = _implied(fit, stage, S, _structural_phi(fit, stage))
        root_s = _sla.sqrtm(S)
        root_sigma = _sla.sqrtm(Sigma)
        transform = np.real(np.linalg.solve(root_s, np.real(root_sigma)))
    except (np.linalg.LinAlgError, ValueError):
        return {}
    Zstar = Z @ transform
    rng = np.random.default_rng(seed)
    n = Z.shape[0]
    values = {"srmr": [], "d_uls": [], "d_g": []}
    for b in range(resamples):
        if b % 25 == 0:
            _cancel.check()
        Zb = _standardise(Zstar[rng.integers(0, n, n)])
        Rb = _correlation(Zb)
        try:
            fb = _fit(Rb, stage, warm)
            measures = _fit_measures(Rb, _implied(fb, stage, Rb,
                                                  _structural_phi(fb, stage)), n)
        except (np.linalg.LinAlgError, ValueError):
            continue
        for key in values:
            values[key].append(measures[key])
    out: Dict[str, float] = {}
    for key, series in values.items():
        arr = np.asarray(series, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size >= 10:
            out[f"{key}95"] = float(np.percentile(arr, 95))
            out[f"{key}99"] = float(np.percentile(arr, 99))
    return out
