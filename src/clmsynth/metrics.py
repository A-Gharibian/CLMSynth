# SPDX-License-Identifier: MIT
# metrics.py
"""Evaluation metrics for cluster-label agreement, and their ceilings given the group sizes.
"""
from math import comb
from typing import cast

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from pandas.api.types import infer_dtype, is_scalar
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, matthews_corrcoef
from sklearn.metrics.cluster import contingency_matrix

__all__ = [
    "MetricCeilings",
    "clustering_ari",
    "clustering_ari_pair",
    "clustering_mcc",
    "clustering_mcc_pair",
]


def _label_arrays(labels_true: ArrayLike, labels_pred: ArrayLike,
                  *pair: object) -> tuple[np.ndarray, np.ndarray]:
    """Both label arrays, refused when no documented use would pass them; `pair` is
    the (cluster, label) of a pair measure."""
    # np.asarray coerces a list like [1, "1"] to all-strings, hiding mixed
    # types from the object-dtype check below.  Pre-check raw lists.
    _mixed = any(isinstance(a, (list, tuple)) and infer_dtype(a) in ("mixed", "mixed-integer")
                 for a in (labels_true, labels_pred))
    t: np.ndarray | None
    p: np.ndarray | None
    try:
        t, p = np.asarray(labels_true), np.asarray(labels_pred)
    except ValueError:
        t = p = None  # Ragged input can fail conversion before it has a shape.
    if t is None or p is None or t.ndim != 1 or p.ndim != 1:
        problem = "labels_true and labels_pred must be 1-D"
    elif len(t) != len(p):
        problem = f"labels_true and labels_pred differ in length ({len(t)} and {len(p)})"
    elif len(t) == 0:
        problem = "labels_true and labels_pred are empty"
    elif any(pd.isna(a).any()
             or (a.dtype.kind in "fO" and pd.Series(a).isin([np.inf, -np.inf]).any())
             for a in (t, p)):
        problem = "labels_true or labels_pred holds missing values (NaN, None or inf)"
    elif _mixed or any(a.dtype == object and infer_dtype(a) in ("mixed", "mixed-integer") for a in (t, p)):
        problem = "labels_true or labels_pred mixes id types, such as int and str"
    elif any(not (is_scalar(value) or (isinstance(value, np.ndarray) and value.ndim == 0))
             for value in pair):
        problem = "cluster and label must each be a scalar ID"
    elif pair and not (t == pair[0]).any():
        problem = f"labels_true has no cluster {pair[0]!r}"
    elif pair and not (p == pair[1]).any():
        problem = f"labels_pred has no label {pair[1]!r}"
    elif pair and (t == t[0]).all() and (p == p[0]).all():
        problem = "labels_true and labels_pred each hold one group, where MCC is 0 and ARI 1"
    else:
        return t, p
    raise ValueError(problem)


def clustering_ari(labels_true: ArrayLike, labels_pred: ArrayLike) -> float:
    """Adjusted Rand Index between two clusterings.

    Label *values* are irrelevant: ARI scores which points share a group, so it
    is invariant to renaming clusters and needs no matching step.

    Parameters
    ----------
    labels_true : array-like of int or str, shape (n_samples,)
        Reference partition, normally the ground-truth cluster ids.
    labels_pred : array-like of int, shape (n_samples,)
        Partition to score, normally a generated ``Label_n`` column.

    Returns
    -------
    float
        In ``[-1/2, 1]`` (Chacón & Rastrojo, 2023). ``1.0`` is identical
        partitions; ``0.0`` is the value expected of an independent random
        labeling.
    """
    return float(adjusted_rand_score(*_label_arrays(labels_true, labels_pred)))


def clustering_mcc_pair(labels_true: ArrayLike, labels_pred: ArrayLike,
                        cluster: int | str, label: int) -> float:
    """Single-pair (2x2) Matthews correlation: one cluster vs the rest against
    one label vs the rest.

    Parameters
    ----------
    labels_true : array-like of int or str, shape (n_samples,)
        Reference partition holding ``cluster`` among its ids.
    labels_pred : array-like of int, shape (n_samples,)
        Partition to score, holding ``label`` among its ids.
    cluster : int or str
        The one cluster id collapsed to the positive class in ``labels_true``.
    label : int
        The one label collapsed to the positive class in ``labels_pred``.

    Returns
    -------
    float
        In ``[-1, 1]``, for the 2x2 problem only. It says nothing about how the
        remaining clusters and labels agree.

    Examples
    --------
    >>> from clmsynth import clustering_mcc_pair
    >>> clustering_mcc_pair([0, 0, 1, 1], [5, 5, 9, 9], cluster=0, label=5)
    1.0
    """
    t, p = _label_arrays(labels_true, labels_pred, cluster, label)
    u = (t == cluster).astype(int)
    v = (p == label).astype(int)
    return float(matthews_corrcoef(u, v))


def clustering_ari_pair(labels_true: ArrayLike, labels_pred: ArrayLike,
                        cluster: int | str, label: int) -> float:
    """Single-pair adjusted Rand index: one cluster vs the rest against one
    label vs the rest.

    Returns
    -------
    float
        In ``[-1/2, 1]``, for the 2x2 problem only.
    """
    t, p = _label_arrays(labels_true, labels_pred, cluster, label)
    u = (t == cluster).astype(int)
    v = (p == label).astype(int)
    return float(adjusted_rand_score(u, v))


def clustering_mcc(labels_true: ArrayLike, labels_pred: ArrayLike) -> float:
    """Gorodkin's K-category correlation coefficient (R_K), the
    confusion-matrix generalization of MCC, adapted for comparing two
    clusterings.

    scikit-learn's ``matthews_corrcoef`` already implements R_K for the
    multiclass case, but it assumes label ``i`` in ``y_true`` and label ``i``
    in ``y_pred`` refer to the same category. That holds in classification
    but not in clustering, where cluster IDs are arbitrary and the number of
    clusters can differ between the ground truth and a candidate partition.
    This wrapper adds the missing step: a one-to-one matching of predicted
    clusters to true clusters that maximizes R_K.

    Parameters
    ----------
    labels_true : array-like of int or str, shape (n_samples,)
        Reference partition, normally the ground-truth cluster ids. May hold any
        number of distinct values; ids need not be contiguous or integer.
    labels_pred : array-like of int, shape (n_samples,)
        Partition to score. Its number of distinct values may differ from
        ``labels_true``; when ``n_pred > n_true``, the ``n_pred - n_true``
        unmatched surplus predicted clusters are given fresh codes so they
        cannot spuriously agree with any true cluster.

    Returns
    -------
    float
        In ``[0, 1]``. The value is the maximum of R_K over maximal one-to-one
        cluster-label matchings of size ``min(n_true, n_pred)`` (bijections when
        ``n_true == n_pred``). A single matching can score below 0, but the
        scores of all such matchings average exactly 0, so their maximum never
        does. ``1.0`` is a perfect correspondence under some relabeling.

    Notes
    -----
    The matching maximises R_K rather than accuracy: the assignment runs on
    ``n * C - outer(t, p)`` for contingency matrix ``C`` with row sums ``t`` and
    column sums ``p``. Reading R_K off the accuracy-optimal matching instead can
    understate agreement, even below 0. All ``min(n_true, n_pred)`` pairs from
    the optimal assignment are kept (even when a forced pair on a split/merged
    ``K, M >= 3`` partition has non-positive weight), rather than dropping pairs
    into extra fresh categories.
    """
    labels_true, labels_pred = _label_arrays(labels_true, labels_pred)

    # Original label values/names don't matter to MCC, only which
    # points share a cluster, so work in dense integer code space.
    _, true_codes = np.unique(labels_true, return_inverse=True)
    _, pred_codes = np.unique(labels_pred, return_inverse=True)
    n_true = int(true_codes.max()) + 1
    n_pred = int(pred_codes.max()) + 1

    # Dense, as sparse=False is the default; scikit-learn-stubs types it as dense or sparse.
    C = cast(NDArray[np.int64], contingency_matrix(true_codes, pred_codes)).astype(np.float64)

    # Assignment that maximizes R_K, not accuracy.
    W = C.sum() * C - np.outer(C.sum(axis=1), C.sum(axis=0))
    row_ind, col_ind = linear_sum_assignment(-W)

    # Relabel predicted clusters: a matched one takes its matched true
    # cluster's code. An unmatched predicted cluster (only possible when
    # n_pred > n_true) gets a fresh code so it can't spuriously "agree"
    # with any true cluster.
    pred_relabel = np.full(n_pred, -1, dtype=np.int64)
    pred_relabel[col_ind] = row_ind
    next_free_code = n_true
    for p in range(n_pred):
        if pred_relabel[p] == -1:
            pred_relabel[p] = next_free_code
            next_free_code += 1

    recoded_pred = pred_relabel[pred_codes]
    return float(matthews_corrcoef(true_codes, recoded_pred))


class MetricCeilings:
    """Highest values the agreement measures can take, given only the group sizes.
    The engine reads it for the size ceiling it reports, which reaches users as
    ``report["ceiling"]`` of ``generate_clm_labels``.
    """

    @staticmethod
    def _sizes(cluster_sizes: ArrayLike, label_sizes: ArrayLike) -> tuple[np.ndarray, np.ndarray, int]:
        """Both size lists as int64 arrays and their common, exact total."""
        try:
            t = np.asarray(cluster_sizes)
            p = np.asarray(label_sizes)
            if t.dtype.kind not in "iu" or p.dtype.kind not in "iu":
                counts = False
            elif any(isinstance(x, (bool, np.bool_)) for a in (cluster_sizes, label_sizes)
                     for x in np.asarray(a, dtype=object).ravel()):
                counts = False
            else:
                max_count = np.iinfo(np.int64).max
                counts = t.ndim == p.ndim == 1 and all(
                    int(sizes.min(initial=0)) >= 0 and int(sizes.max(initial=0)) <= max_count
                    for sizes in (t, p)
                )
                if counts:
                    t = t.astype(np.int64)
                    p = p.astype(np.int64)
        except (TypeError, ValueError, OverflowError):
            counts = False
        if not counts:
            raise ValueError("cluster_sizes and label_sizes must be 1-D lists of counts >= 0")
        t_total = sum(int(size) for size in t)
        p_total = sum(int(size) for size in p)
        if t_total != p_total:
            raise ValueError("cluster_sizes and label_sizes must count the same points, "
                             f"got {t_total} and {p_total}")
        return t, p, t_total

    @staticmethod
    def rk_ceiling(cluster_sizes: ArrayLike, label_sizes: ArrayLike) -> float:
        """Maximum of `clustering_mcc` (R_K) over every labeling with these sizes.

        Parameters
        ----------
        cluster_sizes : array-like of int
            Point count of each cluster (``t_k``).
        label_sizes : array-like of int
            Point count of each label (``p_j``), with the same total.

        Returns
        -------
        float
            In ``[0, 1]``. ``1.0`` only when the two lists hold the same non-zero
            sizes in some order. ``0.0`` when either side has a single non-empty
            group, where R_K is 0 for every labeling.
        """
        t, p, total = MetricCeilings._sizes(cluster_sizes, label_sizes)
        # Subtract each size from the exact total before rounding to floats.
        # Otherwise a dominant group can round up to the total and lose its complement.
        t_rest = np.array([total - int(size) for size in t], dtype=np.float64)
        p_rest = np.array([total - int(size) for size in p], dtype=np.float64)
        t = t.astype(np.float64)
        p = p.astype(np.float64)

        denom_sq = np.dot(p, p_rest) * np.dot(t, t_rest)
        if denom_sq == 0:
            return 0.0

        # Largest numerator term each cluster/label pair can contribute if matched.
        gain = np.minimum.outer(t, p) * np.minimum.outer(t_rest, p_rest)
        row_ind, col_ind = linear_sum_assignment(-gain)
        score = float(gain[row_ind, col_ind].sum() / np.sqrt(denom_sq))
        return min(score, 1.0)

    @staticmethod
    def ari_bound(cluster_sizes: ArrayLike, label_sizes: ArrayLike) -> float:
        """Upper bound of `clustering_ari` over every labeling with these sizes.

        ARI counts pairs of points. With ``A`` pairs sharing a cluster, ``B``
        sharing a label and ``P = C(N, 2)`` pairs in all, it rises with the pairs
        that share both, which cannot exceed ``min(A, B)``. Putting that count into
        the Hubert-Arabie formula gives the bound.

        Unlike `rk_ceiling`, the bound is not always attained. It is reached only
        when one partition can sit entirely inside the other, which needs the
        smaller groups to add up exactly to the larger ones: for sizes ``[2, 2]``
        against ``[3, 1]`` it is 2/3, yet every labeling scores 0. The exact
        maximum is an integer optimization with no general closed form.

        Parameters
        ----------
        cluster_sizes : array-like of int
            Point count of each cluster.
        label_sizes : array-like of int
            Point count of each label, with the same total.

        Returns
        -------
        float
            At most ``1.0``. No labeling with these sizes scores above it.
        """
        t, p, total = MetricCeilings._sizes(cluster_sizes, label_sizes)
        a = sum(comb(int(x), 2) for x in t)
        b = sum(comb(int(x), 2) for x in p)
        pairs = comb(total, 2)

        # Hubert-Arabie with min(A, B) shared pairs, multiplied through by P so the
        # arithmetic stays in exact integers until the final division.
        numerator = 2 * (pairs * min(a, b) - a * b)
        denominator = a * (pairs - b) + b * (pairs - a)
        if denominator == 0:
            # Both sides split every pair, or both join every pair: the one labeling
            # scores 1. One side splits every pair and the other joins them all: 0.
            return 1.0 if a == b else 0.0
        return numerator / denominator
