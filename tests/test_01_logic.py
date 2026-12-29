"""Category 1: Logic -- the selective half.
When `00_contract` fails you know what is wrong.
This module is a selective test: manually curated cases aimed at named suspicions and
at specific bugs that have already shipped once. It can grow in the future to catch bugs
that have been identified after each release.

Everything here exercises `clm_label_engine` in-process. No subprocess, no
network, no filesystem.
Several codes asserted here also appear in `06_diagnostics`. That is not
duplication: `06` drives whole configs through the pipeline, these call the
engine directly, and a fault in config plumbing would show in one and not the
other.
"""

import itertools
import logging
import math
import re
from types import MappingProxyType
from typing import Any

import numpy as np
import pytest

from clmsynth.byoc_source import fetch_byoc_data
from clmsynth.clm_errors import MissingConfigKey, collect_codes
from clmsynth.clm_label_engine import (
    InfeasibleAllocationError,
    build_rules,
    generate_clm_labels,
    resolve_label_counts,
    validate_matching_ids,
)
from clmsynth.labeling import LabelGenerator
from clmsynth.metrics import (
    MetricCeilings,
    clustering_ari,
    clustering_ari_pair,
    clustering_mcc,
    clustering_mcc_pair,
)
from clmsynth.spatial_placement import assign_points_in_cluster

# Fixture geometry: K=4, deliberately unequal (400/300/200/100) so that
# capacity boundaries differ per cluster and a split rule has something to
# divide unevenly.
N = 1000
CLUSTERS = np.concatenate([np.full(400, 0), np.full(300, 1), np.full(200, 2), np.full(100, 3)])
CLUSTER_SIZES = {0: 400, 1: 300, 2: 200, 3: 100}

# Each cluster nudged around a distinct centroid, so centroid-distance maths is
# non-degenerate rather than operating on one indistinct blob.
_rng = np.random.default_rng(0)
COORDS = _rng.normal(size=(N, 2))
for _k, (_dx, _dy) in {0: (0, 0), 1: (10, 0), 2: (0, 10), 3: (10, 10)}.items():
    COORDS[CLUSTERS == _k] += (_dx, _dy)


def base_custom_cfg(**overrides):
    """One rule per cluster at high recall; feasible against the sizes above."""
    cfg = {
        "num_classes": 4,
        "balance": "unbalanced",
        "proportions": [0.4, 0.3, 0.2, 0.1],
        "matching_mode": "custom",
        "assignment_matrix": [
            {"label": i, "clusters": [i], "recall_target": 0.9} for i in range(4)
        ],
        "split_rule": "proportional_to_size",
        "spillover_rule": "proportional_to_marginal",
    }
    cfg.update(overrides)
    return cfg


def assert_contingency_invariant(out, M):
    """Every point labeled, exactly N labels, all in range.

    `-1` is the engine's internal unassigned sentinel; one surviving into the
    output means a point fell through allocation and placement both.
    """
    arr = np.asarray(out)
    assert arr.min() >= 0, f"unlabelled (-1) points survived: min={arr.min()}"
    assert arr.max() < M, f"label outside [0,{M}): max={arr.max()}"
    assert len(arr) == N, f"length changed: {len(arr)} != {N}"


# ---------------------------------------------------------------------------
# Regression pins
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target", [None, {}], ids=["null", "empty-mapping"])
def test_empty_target_metric_under_random_is_a_noop(target):
    """`target_metric:` left empty in YAML parses to None, meaning "unset".

    Verifies whether a target is requested. Testing
    the key's presence instead made an empty block a [CLM-114] rejection under
    `random`, which is a config that asks for nothing.
    """
    out = generate_clm_labels(
        CLUSTERS,
        COORDS,
        {
            "num_classes": 4,
            "balance": "balanced",
            "matching_mode": "random",
            "target_metric": target,
        },
        rng=1,
    )
    assert_contingency_invariant(out.to_numpy(), 4)


@pytest.mark.parametrize(
    "single_match,tag",
    [
        ({"cluster": 999, "label": 0}, "[CLM-105]"),
        ({"cluster": 0, "label": 99}, "[CLM-104]"),
    ],
    ids=["unknown-cluster", "out-of-range-label"],
)
def test_pair_scope_validates_single_match_before_indexing(single_match, tag):
    """`scope: pair` must check the ids before `_pair_label_counts` uses them.

    That function indexes `cluster_sizes[cluster]` and `m_counts[label]`
    directly, so without an up-front check a bad id surfaces as a raw KeyError
    or IndexError from inside the engine rather than as a config error.
    """
    with pytest.raises(ValueError) as excinfo:
        generate_clm_labels(
            CLUSTERS,
            COORDS,
            {
                "num_classes": 2,
                "balance": "balanced",
                "matching_mode": "single",
                "single_match": single_match,
                "target_metric": {"type": "mcc", "value": 0.5, "scope": "pair"},
            },
            rng=1,
        )
    assert tag in str(excinfo.value)


def test_pair_scope_with_the_only_other_label_at_zero():
    """The `o_sum == 0` rescue path in the pair-scope resize.

    `scope: pair` resizes the target label and rescales the others to keep the
    counts summing to N. With M=2 and the other label's proportion at 0 there
    is nothing to rescale -- the branch that has to notice and fall back to a
    uniform split. Getting it wrong leaves `-1` sentinels in the output and a
    total that is not N, which is why this is asserted on the invariant rather
    than on an error.
    """
    out = generate_clm_labels(
        CLUSTERS,
        COORDS,
        {
            "num_classes": 2,
            "balance": "unbalanced",
            "proportions": [1.0, 0.0],
            "matching_mode": "single",
            "single_match": {"cluster": 0, "label": 0},
            "target_metric": {"type": "mcc", "value": 0.5, "scope": "pair"},
        },
        rng=1,
    )
    assert_contingency_invariant(out.to_numpy(), 2)
    assert (out == 0).any() and (out == 1).any()
    assert clustering_mcc_pair(CLUSTERS, out, cluster=0, label=0) == pytest.approx(0.5, abs=0.05)


# ---------------------------------------------------------------------------
# Order of execution: the guard must precede the code it protects
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "coords",
    [None, np.array([]), np.zeros((len(CLUSTERS), 1)), np.zeros(len(CLUSTERS))],
    ids=["none", "empty", "one-feature", "flat"])
def test_centroid_placement_without_coords_is_coded(coords):
    """Placement needs geometry with at least two features; asking for it without
    coords, or with one feature per point, is a config error.

    The point is the *type*: reaching the placement stage without coords would
    raise AttributeError on a None, which tells the user nothing.
    """
    with pytest.raises(ValueError) as excinfo:
        generate_clm_labels(
            CLUSTERS,
            coords,
            base_custom_cfg(
                centroid_dependence={"enabled": True, "profile": "linear", "favors": "core"},
            ),
            rng=1,
        )
    assert "[CLM-125]" in str(excinfo.value)


def test_a_block_that_passes_the_check_before_the_first_dataset_can_still_be_refused():
    """The check before the first dataset reads the block alone. A row too large
    for its cluster passes it and is [CLM-150] when the dataset is counted."""
    cfg = base_custom_cfg(
        assignment_matrix=[{"label": 0, "clusters": [3], "recall_target": 0.9}])
    LabelGenerator(cfg).check()
    with pytest.raises(InfeasibleAllocationError) as excinfo:
        generate_clm_labels(CLUSTERS, COORDS, cfg, rng=1)
    assert getattr(excinfo.value, "code", None) == 150


def test_a_direct_call_meets_a_dataset_problem_before_a_config_problem():
    """`feature_dependence` beside an enabled `centroid_dependence` is [CLM-141] at
    the check before the first dataset, which a run meets first. A direct call
    without coordinates is refused for them first, with [CLM-125]."""
    cfg = base_custom_cfg(centroid_dependence={"enabled": True, "favors": "core"},
                          feature_dependence=[{"label": 0, "feature": "f1"}])
    with pytest.raises(ValueError) as at_check:
        LabelGenerator(cfg).check()
    assert getattr(at_check.value, "code", None) == 141
    with pytest.raises(ValueError) as direct:
        generate_clm_labels(CLUSTERS, None, cfg, rng=1)
    assert getattr(direct.value, "code", None) == 125


def test_perfect_mode_cardinality_is_refused_at_the_entry_point():
    """M != K under `perfect` is refused early."""
    with pytest.raises(ValueError) as excinfo:
        generate_clm_labels(
            CLUSTERS, COORDS, {"num_classes": 10, "matching_mode": "perfect"}, rng=1
        )
    assert "[CLM-102]" in str(excinfo.value)


def test_perfect_mode_cardinality_guard_precedes_indexing():
    """`perfect` pairs cluster i with label i, so M must equal K.

    The guard has to fire before `cluster_ids[i]` runs off the end of a K-long
    list, or M>K is an IndexError instead of an explained mismatch.
    Driven through build_rules; the entry point masks it.
    """
    with pytest.raises(ValueError) as excinfo:
        build_rules({"num_classes": 10, "matching_mode": "perfect"}, [0, 1, 2, 3])
    assert "[CLM-102]" in str(excinfo.value)


def test_perfect_mode_refuses_a_recall_override():
    """[CLM-111] in build_rules: a direct call under `perfect` with a recall
    override is refused, not run with the override ignored.
    Driven through build_rules; the entry point refuses target_metric first.
    """
    with pytest.raises(ValueError) as excinfo:
        build_rules({"num_classes": 4, "matching_mode": "perfect"}, [0, 1, 2, 3],
                    recall_target_override=0.5)
    assert "[CLM-111]" in str(excinfo.value)


# ---------------------------------------------------------------------------
# Branching: mutually exclusive combinations
# ---------------------------------------------------------------------------


def test_skew_guard_lives_at_the_entry_point_not_in_the_helper():
    """[CLM-131] guards `generate_clm_labels`, and deliberately not below it.

    Both halves are asserted together because the boundary is the design
    decision, not an accident of where the code was written. The engine guards
    once at the entry point -- the same choice `[CLM-126]` and `_ensure_coords`
    make -- and `engine_internals.md` states that lower-level helpers like
    `resolve_label_counts` stay uncapped when called directly.

    If a future change pushes the guard down into the helper, the first half
    fails and this docstring is the argument to weigh before "fixing" it.
    """
    cfg = {
        "num_classes": 3,
        "balance": "unbalanced",
        "skew_rule": "dirichlet",
        "skew_params": {"alpha": 0.0},
        "matching_mode": "random",
    }

    with pytest.raises(ZeroDivisionError):
        resolve_label_counts(cfg, N, np.random.default_rng(0))

    with pytest.raises(ValueError) as excinfo:
        generate_clm_labels(CLUSTERS, COORDS, cfg, rng=1)
    assert getattr(excinfo.value, "code", None) == 131


@pytest.mark.parametrize(
    "overrides,why",
    [
        ({"proportions": [0.4, 0.3, 0.2, 0.1]}, "explicit proportions supersede the skew rule"),
        ({"balance": "balanced"}, "a balanced split never consults the skew rule"),
    ],
    ids=["proportions-given", "balanced"],
)
def test_skew_params_are_unvalidated_when_they_are_never_read(overrides, why):
    """The guard uses the same predicate `resolve_label_counts` branches on.

    A config carrying a stale or nonsensical `skew_params` block it never
    consults must not be failed for it -- otherwise adding the guard would
    reject configurations that were always correct.
    """
    # Recall 0.4, not the helper's 0.9: under `balanced` every label's budget is
    # N/4 = 250, which at 0.9 over-claims the 200- and 100-point clusters for
    # reasons that have nothing to do with the skew parameters under test.
    cfg = base_custom_cfg(
        skew_rule="dirichlet",
        skew_params={"alpha": -99},
        assignment_matrix=[{"label": i, "clusters": [i], "recall_target": 0.4} for i in range(4)],
        **overrides,
    )
    out = generate_clm_labels(CLUSTERS, COORDS, cfg, rng=1)
    assert_contingency_invariant(out, 4)


@pytest.mark.parametrize(
    "tolerance,expect_warning", [(0.0, True), (0.5, False)], ids=["tight", "loose"]
)
def test_pair_scope_honours_the_requested_tolerance(tolerance, expect_warning, caplog):
    """`scope: pair` used to hardcode 0.01 for its delivered-value check.

    So a requested 0.001 was silently widened and a requested 0.05 silently
    narrowed. The label is sized to an integer number of points, so the achieved
    coefficient essentially never equals the request exactly: at tolerance 0.0
    the miss must be reported, and at 0.5 it must not.
    """
    cfg = {
        "num_classes": 2,
        "balance": "balanced",
        "matching_mode": "single",
        "single_match": {"cluster": 1, "label": 0},
        "spillover_rule": "proportional_to_marginal",
        "target_metric": {"type": "mcc", "value": 0.5, "scope": "pair", "tolerance": tolerance},
    }
    with caplog.at_level(logging.WARNING, logger="clmsynth"):
        generate_clm_labels(CLUSTERS, COORDS, cfg, rng=1)
    assert ("[CLM-310]" in caplog.text) is expect_warning, (
        f"tolerance={tolerance} should {'' if expect_warning else 'not '}have reported a miss"
    )
    assert ("holds a whole number of points" in caplog.text) is expect_warning, caplog.text


def test_balanced_ignores_explicit_proportions():
    """`balance: balanced` enforces uniform 1/M and ignores proportions.

    Asserted on the resulting counts, not on the [CLM-301] warning: the warning
    firing while the proportions were honored anyway is the failure this is
    here to catch.
    """
    counts = resolve_label_counts(
        {"num_classes": 4, "balance": "balanced", "proportions": [0.7, 0.1, 0.1, 0.1]},
        N,
        np.random.default_rng(0),
    )
    assert list(counts) == [250, 250, 250, 250], list(counts)


@pytest.mark.parametrize(
    "value, mode",
    [
        (None, "random"),
        ("", "single"),
        ("Balanced", "custom"),
        ("unbalance", "random"),
        (1, "single"),
        (["unbalanced"], "custom"),
    ],
    ids=["bare", "empty", "case", "typo", "int", "list"],
)
def test_balance_outside_its_two_values_is_refused(value, mode):
    """[CLM-132]: balance used to be compared only against 'balanced'.

    Every other value was read as 'unbalanced', so with proportions the typo
    'Balanced' delivered the split it was meant to ignore. An absent key is
    still the default, 'balanced'.

    The check runs before the mode is consulted, so each value is tried once,
    and the three modes that read balance take two values each.
    """
    cfg = base_custom_cfg(
        matching_mode=mode, single_match={"cluster": 0, "label": 0}, balance=value
    )
    with pytest.raises(ValueError) as excinfo:
        generate_clm_labels(CLUSTERS, COORDS, cfg, rng=1)
    assert getattr(excinfo.value, "code", None) == 132


def test_balance_typo_without_proportions_is_not_blamed_on_skew_rule():
    """Without proportions, a valueless `balance:` used to read as 'unbalanced'
    and report [CLM-203], skew_rule missing: a per-dataset skip that named the
    wrong key."""
    cfg = {"num_classes": 4, "matching_mode": "random", "balance": None}
    with pytest.raises(ValueError) as excinfo:
        generate_clm_labels(CLUSTERS, COORDS, cfg, rng=1)
    assert getattr(excinfo.value, "code", None) == 132


_NAN, _INF = float("nan"), float("inf")
_ARRAY = np.array([0.5, 0.5])
_TM = {"type": "mcc", "value": 0.5}
_ROW0 = {"label": 0, "clusters": [0], "recall_target": 0.9}


def _rows(**row0):
    """base_custom_cfg's matrix with row 0 patched."""
    return [{**_ROW0, **row0}] + [
        {"label": i, "clusters": [i], "recall_target": 0.9} for i in range(1, 4)
    ]


@pytest.mark.parametrize(
    "overrides, code",
    [
        ({"centroid_dependence": {"enabled": "false"}}, 141),
        ({"centroid_dependence": {"enabled": "no"}}, 141),
        ({"matching_mode": "single", "single_match": {"cluster": True, "label": 0}}, 141),
        ({"assignment_matrix": _rows(clusters=[True])}, 141),
        ({"assignment_matrix": _rows(clusters="01")}, 141),
        ({"assignment_matrix": _rows(clusters=1)}, 141),
        ({"assignment_matrix": _rows(recall_target=True)}, 141),
        ({"assignment_matrix": _rows(recall_target=_NAN)}, 141),
        ({"assignment_matrix": _rows(recall_target=_INF)}, 141),
        ({"assignment_matrix": _rows(recall_target="0.9")}, 141),
        ({"competing_noise": [{"cluster": 0, "label": 1, "share": True}]}, 117),
        ({"competing_noise": [{"cluster": 0, "label": 1, "share": "0.5"}]}, 117),
        ({"competing_noise": [{"cluster": True, "label": 1, "favors": "random"}]}, 141),
        ({"target_metric": {**_TM, "value": True}}, 113),
        ({"target_metric": {**_TM, "tolerance": _NAN}}, 141),
        ({"target_metric": {**_TM, "tolerance": _INF}}, 141),
        ({"target_metric": {**_TM, "tolerance": True}}, 141),
        ({"target_metric": {**_TM, "max_iter": True}}, 141),
        ({"target_metric": {**_TM, "max_iter": 20.0}}, 141),
        ({"target_metric": {**_TM, "max_iter": -5}}, 141),
        ({"target_metric": {**_TM, "probe_seed": True}}, 141),
        ({"target_metric": {**_TM, "probe_seed": 7.0}}, 141),
        ({"target_metric": {**_TM, "probe_seed": -1}}, 141),
        ({"target_metric": {**_TM, "probe_seed": "7"}}, 141),
        ({"target_metric": {**_TM, "strict": "yes"}}, 141),
        (
            {"centroid_dependence": {"enabled": True, "profile": "exponential",
                                     "steepness": _NAN}},
            141,
        ),
        (
            {"centroid_dependence": {"enabled": True, "profile": "exponential",
                                     "steepness": True}},
            141,
        ),
        ({"proportions": [0.4, _NAN, 0.2, 0.1]}, 141),
        ({"proportions": [0.4, "0.3", 0.2, 0.1]}, 141),
        ({"proportions": [True, 0.0, 0.0, 0.0]}, 141),
        ({"proportions": None, "skew_rule": "geometric", "skew_params": {"ratio": _NAN}}, 131),
        ({"proportions": None, "skew_rule": "geometric", "skew_params": {"ratio": _INF}}, 131),
        ({"proportions": None, "skew_rule": "dirichlet", "skew_params": {"alpha": _INF}}, 131),
        ({"spillover_rule": "concentrated", "concentrated_labels": [_INF]}, 128),
        ({"spillover_rule": "concentrated", "concentrated_labels": [-1]}, 128),
        ({"target_metric": [_TM]}, 141),
        ({"target_metric": 0.5}, 141),
        ({"centroid_dependence": True}, 141),
        ({"centroid_dependence": [{"enabled": True}]}, 141),
        ({"competing_noise": {"cluster": 0, "label": 1, "favors": "random"}}, 141),
        ({"competing_noise": [None]}, 141),
        ({"competing_noise": [{"cluster": [0], "label": 1, "favors": "random"}]}, 141),
        ({"assignment_matrix": _ROW0}, 141),
        ({"assignment_matrix": [None, *_rows()[1:]]}, 141),
        ({"assignment_matrix": _rows(clusters=[[0]])}, 141),
        ({"matching_mode": "single", "single_match": [{"cluster": 0, "label": 0}]}, 141),
        ({"matching_mode": "single", "single_match": {"cluster": [0], "label": 0}}, 141),
        ({"matching_mode": "random", "competing_noise": "x"}, 141),
        ({"matching_mode": "perfect", "centroid_dependence": True}, 141),
        ({"proportions": [0.5, 0.6, -0.1, 0.0]}, 141),
        ({"assignment_matrix": _rows(recall_target=-0.5)}, 141),
        ({"target_metric": {**_TM, "tolerance": -0.1}}, 141),
        (
            {"centroid_dependence": {"enabled": True, "profile": "exponential", "steepness": -2.0}},
            141,
        ),
        (
            {"centroid_dependence": {"enabled": False, "profile": "exponential",
                                     "steepness": -2.0},
             "competing_noise": [{"cluster": 0, "label": 1, "share": 0.5,
                                  "favors": "boundary"}]},
            141,
        ),
        ({"matching_mode": "single", "single_match": {"cluster": None, "label": 0}}, 141),
        ({"matching_mode": "single", "single_match": {"cluster": _NAN, "label": 0}}, 141),
        ({"assignment_matrix": _rows(clusters=[None])}, 141),
        ({"competing_noise": [{"cluster": None, "label": 1, "favors": "random"}]}, 141),
        ({"assignment_matrix": _rows(clusters=[])}, 141),
        ({"assignment_matrix": _rows(clusters=[], recall_target=0.0)}, 141),
        ({"proportions": _ARRAY}, 141),
        ({"competing_noise": _ARRAY}, 141),
        ({"target_metric": _ARRAY}, 141),
        ({"centroid_dependence": _ARRAY}, 141),
        ({"matching_mode": _ARRAY}, 101),
        ({"balance": _ARRAY}, 132),
        ({"spillover_rule": _ARRAY}, 109),
        ({"split_rule": _ARRAY}, 108),
        ({"spillover_rule": "concentrated", "concentrated_labels": [np.True_]}, 128),
    ],
    ids=[
        "enabled-quoted-false",
        "enabled-quoted-no",
        "single-cluster-true",
        "clusters-true",
        "clusters-string",
        "clusters-int",
        "recall-true",
        "recall-nan",
        "recall-inf",
        "recall-string",
        "share-true",
        "share-string",
        "noise-cluster-true",
        "value-true",
        "tolerance-nan",
        "tolerance-inf",
        "tolerance-true",
        "max-iter-true",
        "max-iter-float",
        "max-iter-negative",
        "probe-seed-true",
        "probe-seed-float",
        "probe-seed-negative",
        "probe-seed-string",
        "strict-string",
        "steepness-nan",
        "steepness-true",
        "proportions-nan",
        "proportions-string",
        "proportions-true",
        "ratio-nan",
        "ratio-inf",
        "alpha-inf",
        "concentrated-inf",
        "concentrated-negative",
        "target-list",
        "target-number",
        "centroid-true",
        "centroid-list",
        "noise-mapping",
        "noise-entry-null",
        "noise-cluster-list",
        "matrix-mapping",
        "matrix-row-null",
        "clusters-nested",
        "single-match-list",
        "single-cluster-list",
        "random-noise-string",
        "perfect-centroid-true",
        "proportions-negative",
        "recall-negative",
        "tolerance-negative",
        "steepness-negative",
        "steepness-negative-read-by-noise-alone",
        "single-cluster-null",
        "single-cluster-nan",
        "clusters-null-id",
        "noise-cluster-null",
        "clusters-empty",
        "clusters-empty-asks-none",
        "array-proportions",
        "array-competing-noise",
        "array-target",
        "array-centroid",
        "array-mode",
        "array-balance",
        "array-spillover",
        "array-split",
        "concentrated-numpy-true",
    ],
)
def test_a_value_of_the_wrong_type_is_refused(overrides, code):
    """Each value here used to run as something else, crash uncoded, or get the
    wrong code.

    true passed as 1 (and matched cluster 1), a quoted "false" switched placement
    on, NaN passed every range check, and a negative max_iter skipped the search
    refinement. Any other probe_seed that is not an integer >= 0 crashed uncoded
    in numpy at the first search probe. An array has no single truth value, and
    stopped at numpy's "ambiguous" ValueError; np.True_ was written as label 1
    where True is refused. Other negatives were refused with an
    uncoded ValueError, a per-dataset "unexpected error", even in keys the run
    never read. A block of the wrong shape crashed on its first read, or, as a
    mapping without its YAML dash, was reported as a missing key ([CLM-207],
    [CLM-205]); a cluster id given as a list, or written as null, was a cluster
    the dataset lacks ([CLM-105], [CLM-119]). Both of those skip one dataset.
    Each is now refused where the key is read.
    """
    cfg = base_custom_cfg(**overrides)
    with pytest.raises(ValueError) as excinfo:
        generate_clm_labels(CLUSTERS, COORDS, cfg, rng=1)
    assert getattr(excinfo.value, "code", None) == code


@pytest.mark.parametrize("key,wrong_container", [
    ("target_metric", []), ("centroid_dependence", []),
    ("competing_noise", {}), ("feature_dependence", {}), ("proportions", {}),
])
def test_falsy_values_of_the_wrong_type_are_refused(key, wrong_container):
    for value in (False, 0, "", wrong_container):
        cfg = base_custom_cfg(**{key: value})
        with pytest.raises(ValueError, match=r"\[CLM-141\]") as preflight:
            LabelGenerator(cfg).check()
        with pytest.raises(ValueError, match=r"\[CLM-141\]") as direct:
            generate_clm_labels(CLUSTERS, COORDS, cfg, rng=1)
        assert key in str(preflight.value) and key in str(direct.value)


def test_random_refuses_a_false_target():
    cfg = {"num_classes": 4, "matching_mode": "random", "target_metric": False}
    with pytest.raises(ValueError, match=r"\[CLM-114\]"):
        generate_clm_labels(CLUSTERS, None, cfg, rng=1)


@pytest.mark.parametrize("key,values", [
    ("centroid_dependence", (False, 0, "", [], "yes")),
    ("feature_dependence", (False, 0, "", {}, "not a list")),
])
def test_random_refuses_malformed_placement_block_shapes(key, values):
    for value in values:
        cfg = {"num_classes": 4, "matching_mode": "random", key: value}
        with pytest.raises(ValueError, match=r"\[CLM-141\]") as preflight:
            LabelGenerator(cfg).check()
        with pytest.raises(ValueError, match=r"\[CLM-141\]") as direct:
            generate_clm_labels(CLUSTERS, None, cfg, rng=1)
        assert key in str(preflight.value) and str(preflight.value) == str(direct.value)


def test_empty_proportions_list_matches_omitted_proportions_under_skew():
    clusters = np.repeat([0, 1, 2], [400, 300, 300])
    base = {"num_classes": 3, "matching_mode": "random", "balance": "unbalanced",
            "skew_rule": "geometric"}
    with_empty = generate_clm_labels(clusters, None, {**base, "proportions": []}, rng=7)
    without_key = generate_clm_labels(clusters, None, base, rng=7)
    assert with_empty.equals(without_key)
    assert with_empty.value_counts().sort_index().tolist() == [571, 286, 143]


@pytest.mark.parametrize("cfg", [None, [1, 2], "x", 5], ids=["none", "list", "string", "int"])
def test_a_clm_label_that_is_not_a_mapping_is_refused(cfg):
    """None or a number crashed uncoded; a list or a string was reported as a
    missing num_classes ([CLM-201]), which writes the dataset unlabelled."""
    with pytest.raises(ValueError) as excinfo:
        generate_clm_labels(CLUSTERS, COORDS, cfg, rng=1)
    assert getattr(excinfo.value, "code", None) == 141


def test_proportions_in_an_array_are_ignored_under_balanced(caplog):
    """balanced ignores proportions with [CLM-301], an array as it does a list."""
    cfg = base_custom_cfg(
        balance="balanced", proportions=_ARRAY,
        assignment_matrix=[{"label": i, "clusters": [i], "recall_target": 0.3} for i in range(4)])
    with caplog.at_level(logging.WARNING):
        assert_contingency_invariant(generate_clm_labels(CLUSTERS, COORDS, cfg, rng=1), 4)
    assert "[CLM-301]" in caplog.text


def test_the_id_precheck_reads_a_numpy_num_classes():
    """generate_clm_labels takes np.int64(2), and the precheck of the ids returned
    at once for it, so an id the dataset lacks passed."""
    cfg = {"num_classes": np.int64(2), "matching_mode": "single",
           "single_match": {"cluster": 9, "label": 0}}
    with pytest.raises(ValueError) as excinfo:
        validate_matching_ids(cfg, [0, 1])
    assert getattr(excinfo.value, "code", None) == 105


@pytest.mark.parametrize("overrides", [
    {"centroid_dependence": MappingProxyType({"enabled": True, "favors": "core"})},
    {"proportions": None, "skew_rule": "geometric",
     "skew_params": MappingProxyType({"ratio": 0.5}),
     "assignment_matrix": [{"label": i, "clusters": [i], "recall_target": 0.1}
                           for i in range(4)]},
], ids=["centroid", "skew-params"])
def test_a_read_only_mapping_is_accepted_as_a_block(overrides):
    """The shape checks ask for a mapping, not a dict: a read-only mapping ran
    before they existed, as the whole clm_label block and as a block inside it.
    A read-only skew_params was refused with [CLM-131] for not being a dict."""
    cfg: Any = MappingProxyType(base_custom_cfg(**overrides))
    out = generate_clm_labels(CLUSTERS, COORDS, cfg, rng=1)
    assert len(out) == N


def test_a_read_only_row_is_read_as_a_row(caplog):
    """The [CLM-303] scan and the precheck of the ids asked a row to be a dict, and
    skipped a read-only one."""
    row = MappingProxyType({"clusters": [0], "label": 0, "recall_target": 0.8})
    with caplog.at_level(logging.WARNING, logger="clmsynth"):
        generate_clm_labels(CLUSTERS, COORDS,
                            base_custom_cfg(assignment_matrix=[row], target_metric=_TM), rng=1)
    assert "[CLM-303]" in caplog.text
    unknown = MappingProxyType({"clusters": [9], "label": 0, "recall_target": 0.8})
    with pytest.raises(ValueError) as excinfo:
        validate_matching_ids(base_custom_cfg(assignment_matrix=[unknown]), [0, 1, 2, 3])
    assert getattr(excinfo.value, "code", None) == 105


def test_proportions_given_as_a_mapping_are_refused():
    """A mapping is iterated by its keys: {0: 0.8, 1: 0.2} summed 0 + 1 = 1, passed
    [CLM-106], and every point got label 1. Replaces the 0.7.1 pin that a mapping
    with string keys crashed uncoded."""
    for proportions in ({0: 0.8, 1: 0.2}, {"a": 0.5, "b": 0.5}):
        cfg = {
            "num_classes": 2,
            "matching_mode": "random",
            "balance": "unbalanced",
            "proportions": proportions,
        }
        with pytest.raises(ValueError) as excinfo:
            generate_clm_labels(CLUSTERS, COORDS, cfg, rng=1)
        assert getattr(excinfo.value, "code", None) == 141


# ---------------------------------------------------------------------------
# An empty setting is absent, and a setting given where it is not read warns
# where clmsynth-config never writes it. Two clusters of 100 points.
# ---------------------------------------------------------------------------

_TWO = np.repeat([0, 1], 100)
_TWO_COORDS = np.random.default_rng(0).normal(size=(200, 2))


def _two_labels(recall=0.8, **extra):
    """label k on cluster k of _TWO at `recall`, balanced."""
    return {"num_classes": 2, "matching_mode": "custom", "balance": "balanced",
            "assignment_matrix": [{"clusters": [k], "label": k, "recall_target": recall}
                                  for k in range(2)], **extra}


_SKEWED = {"balance": "unbalanced"}
_EMPTY = {
    "split_rule": _two_labels(split_rule=None),
    "centroid-profile": _two_labels(centroid_dependence={"enabled": True, "profile": None}),
    "centroid-favors": _two_labels(centroid_dependence={"enabled": True, "favors": None}),
    "centroid-enabled": _two_labels(centroid_dependence={"enabled": None}),
    "steepness": _two_labels(centroid_dependence={"enabled": True, "profile": "exponential",
                                                  "steepness": None}),
    "noise-share": _two_labels(0.5, competing_noise=[{"cluster": 1, "label": 0, "share": None,
                                                      "favors": "random"}]),
    "noise-favors": _two_labels(0.5, competing_noise=[{"cluster": 1, "label": 0, "share": 0.5,
                                                       "favors": None}]),
    "target-scope": _two_labels(target_metric={"type": "mcc", "value": 0.5, "scope": None}),
    "target-tolerance": _two_labels(target_metric={"type": "mcc", "value": 0.5,
                                                   "tolerance": None}),
    "target-max-iter": _two_labels(target_metric={"type": "mcc", "value": 0.5,
                                                  "max_iter": None}),
    "target-strict": _two_labels(target_metric={"type": "mcc", "value": 0.5, "strict": None}),
    # Recall 0.5: the skewed label 0 holds more points than its 100-point cluster.
    "skew-ratio": _two_labels(0.5, **_SKEWED, skew_rule="geometric",
                              skew_params={"ratio": None}),
    "skew-share": _two_labels(**_SKEWED, skew_rule="dominant_minority",
                              skew_params={"dominant_share": None}),
    "skew-index": _two_labels(**_SKEWED, skew_rule="dominant_minority",
                              skew_params={"dominant_index": None}),
    "skew-alpha": _two_labels(0.5, **_SKEWED, skew_rule="dirichlet",
                              skew_params={"alpha": None}),
    "skew-params-block": _two_labels(0.5, **_SKEWED, skew_rule="geometric", skew_params=None),
    "centroid-block": _two_labels(centroid_dependence=None),
}


def _without_nones(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _without_nones(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [_without_nones(v) for v in obj]
    return obj


@pytest.mark.parametrize("cfg", _EMPTY.values(), ids=_EMPTY.keys())
def test_an_empty_optional_setting_takes_its_default(cfg):
    """`key:` with no value in YAML (null in JSON) takes the setting's default."""
    got = generate_clm_labels(_TWO, _TWO_COORDS, cfg, rng=1)
    expected = generate_clm_labels(_TWO, _TWO_COORDS, _without_nones(cfg), rng=1)
    assert got.equals(expected)


@pytest.mark.parametrize(("cfg", "code"), [
    ({"num_classes": None, "matching_mode": "perfect"}, 201),
    (_two_labels(**_SKEWED, skew_rule=None), 203),
    (_two_labels(target_metric={"type": "mcc", "value": None}), 209),
], ids=["num_classes", "skew_rule", "target-value"])
def test_an_empty_required_setting_reports_its_missing_key_code(cfg, code):
    """An empty required setting raises MissingConfigKey with its 2xx code."""
    with pytest.raises(MissingConfigKey) as excinfo:
        generate_clm_labels(_TWO, _TWO_COORDS, cfg, rng=1)
    assert getattr(excinfo.value, "code", None) == code


_UNREAD = {
    "concentrated_labels-outside-concentrated": (_two_labels(concentrated_labels=[1]),
                                                 "concentrated_labels", 312),
    "steepness-outside-exponential": (
        _two_labels(centroid_dependence={"enabled": True, "steepness": 4.0}), "steepness", 312),
    "max_iter-under-pair": ({"num_classes": 2, "matching_mode": "single",
                             "single_match": {"cluster": 0, "label": 0},
                             "target_metric": {"type": "mcc", "value": 0.7, "scope": "pair",
                                               "max_iter": 5}}, "max_iter", 312),
    "probe_seed-under-pair": ({"num_classes": 2, "matching_mode": "single",
                               "single_match": {"cluster": 0, "label": 0},
                               "target_metric": {"type": "mcc", "value": 0.7, "scope": "pair",
                                                 "probe_seed": 5}}, "probe_seed", 312),
    "concentrated_labels-under-random": ({"num_classes": 2, "matching_mode": "random",
                                          "concentrated_labels": [99]},
                                         "concentrated_labels", 311),
}


@pytest.mark.parametrize(("cfg", "key", "code"), _UNREAD.values(), ids=_UNREAD.keys())
def test_a_setting_that_is_not_read_is_warned_about(cfg, key, code, caplog):
    """Warns only where clmsynth-config never writes the setting; what its
    template writes whatever the mode stays silent."""
    with caplog.at_level(logging.WARNING, logger="clmsynth"):
        generate_clm_labels(_TWO, _TWO_COORDS, cfg, rng=1)
    assert any(f"[CLM-{code}]" in r.getMessage() and key in r.getMessage()
               for r in caplog.records), caplog.text


def test_a_competing_noise_entry_without_a_cluster_names_the_key():
    """A bare KeyError used to log only 'cluster'. It stays a missing key (a
    per-dataset skip), now coded and naming the entry."""
    cfg = base_custom_cfg(competing_noise=[{"label": 1, "share": 0.5, "favors": "random"}])
    with pytest.raises(KeyError) as excinfo:
        generate_clm_labels(CLUSTERS, COORDS, cfg, rng=1)
    assert getattr(excinfo.value, "code", None) == 207
    assert "competing_noise entry 0: 'cluster'" in str(excinfo.value)


_NOISE = {"cluster": 0, "label": 1, "share": 0.3}


@pytest.mark.parametrize(
    "overrides, fix",
    [
        ({"competing_noise": [{**_NOISE, "favors": "core"}, {**_NOISE, "favors": "boundary"}]},
         "entry 0 places it at 'core' and entry 1 at 'boundary'; choose one."),
        ({"competing_noise": [{**_NOISE, "favors": "core"}, {**_NOISE, "favors": "core"}]},
         "write one entry with share 0.6."),
        ({"competing_noise": [{**_NOISE, "share": 0.7}, {**_NOISE, "share": 0.7}]},
         "together they ask for share 1.4"),
        ({"assignment_matrix": [*_rows(), {"label": 0, "clusters": [1, 0], "recall_target": 0.05}]},
         "assignment_matrix rows 0 and 4"),
        ({"assignment_matrix": _rows(clusters=[0, 0])}, "list each cluster once in a row."),
    ],
    ids=["noise-core-and-boundary", "noise-same-placement", "noise-shares-past-1",
         "matrix-two-rows", "matrix-one-row-twice"],
)
def test_a_cluster_is_named_once_per_label(overrides, fix):
    """[CLM-142]. Two noise entries for one label and cluster kept only the last
    favors and summed the points, so 0.3 core plus 0.3 boundary put all of it at
    the boundary. Two matrix rows added their points, and a row listing a cluster
    twice lost half of what it routed there."""
    with pytest.raises(ValueError) as excinfo:
        generate_clm_labels(CLUSTERS, COORDS, base_custom_cfg(**overrides), rng=1)
    assert getattr(excinfo.value, "code", None) == 142, str(excinfo.value)
    assert fix in str(excinfo.value)


@pytest.mark.parametrize(
    "overrides",
    [
        {"proportions": [0.5, 0.2, 0.2, 0.1],
         "competing_noise": [{**_NOISE, "favors": "core"}, {**_NOISE, "favors": "boundary"}]},
        {"target_metric": {"type": "mcc", "value": 0.5},
         "assignment_matrix": [{"label": 0, "clusters": [0, 1]}, {"label": 0, "clusters": [1]}]},
    ],
    ids=["before-an-infeasible-rule", "before-the-search"],
)
def test_a_cluster_named_twice_is_refused_whatever_the_dataset(overrides):
    """[CLM-142] holds for every dataset, so it must not hide behind this one's
    [CLM-150] (label 0 needs 450 of cluster 0's 400 points), or under
    target_metric behind a search over levels."""
    with pytest.raises(ValueError) as excinfo:
        generate_clm_labels(CLUSTERS, COORDS, base_custom_cfg(**overrides), rng=1)
    assert getattr(excinfo.value, "code", None) == 142, str(excinfo.value)


@pytest.mark.parametrize(
    "cfg, source",
    [
        (base_custom_cfg(competing_noise=[{"cluster": 1, "label": 1, "share": 0.5}]),
         "assignment_matrix row 1"),
        ({"num_classes": 4, "matching_mode": "single", "single_match": {"cluster": 0, "label": 3},
          "competing_noise": [{"cluster": 0, "label": 3, "share": 0.5, "favors": "random"}]},
         "single_match"),
    ],
    ids=["custom", "single"],
)
def test_noise_on_a_clusters_own_target_label_is_refused(cfg, source):
    """[CLM-144]. Competing noise places another label in a cluster; on the
    cluster's own target label, the entry's favors moved the target's points too."""
    with pytest.raises(ValueError) as excinfo:
        generate_clm_labels(CLUSTERS, COORDS, cfg, rng=1)
    assert getattr(excinfo.value, "code", None) == 144, str(excinfo.value)
    assert f"({source})" in str(excinfo.value)


@pytest.mark.parametrize(
    "noise",
    [
        [{**_NOISE, "favors": "core"}, {"cluster": 0, "label": 2, "share": 0.3, "favors": "boundary"}],
        [{**_NOISE, "favors": "core"}, {"cluster": 2, "label": 1, "share": 0.3, "favors": "boundary"}],
    ],
    ids=["two-labels-one-cluster", "one-label-two-clusters"],
)
def test_one_entry_per_label_and_cluster_is_accepted(noise):
    """Another label in the same cluster, or the same label in another cluster:
    each cluster is still named once per label."""
    out = generate_clm_labels(CLUSTERS, COORDS, base_custom_cfg(competing_noise=noise), rng=1)
    assert len(out) == N


def test_target_labels_pick_their_points_before_competing_noise():
    """The target is set by the matching, and noise is placed in what it leaves.
    With both placed at the core of cluster 0 under profile step, label 0's 360
    target points hold the 360 most central points and the noise's 20 the ring
    after them. Noise used to pick first, and took the core."""
    cfg = base_custom_cfg(
        centroid_dependence={"enabled": True, "profile": "step", "favors": "core"},
        competing_noise=[{"cluster": 0, "label": 1, "share": 0.5, "favors": "core"}],
    )
    out = generate_clm_labels(CLUSTERS, COORDS, cfg, rng=1).to_numpy()
    idx = np.where(CLUSTERS == 0)[0]
    rank = np.argsort(np.argsort(np.linalg.norm(COORDS[idx] - COORDS[idx].mean(axis=0), axis=1)))
    assert (out[idx][rank < 360] == 0).all(), "noise took points of cluster 0's core"
    assert (out[idx][(rank >= 360) & (rank < 380)] == 1).all(), "noise is not the next ring"


@pytest.mark.parametrize(
    "overrides",
    [
        {"centroid_dependence": {"enabled": True, "profile": "bogus"}, "assignment_matrix": []},
        {
            "centroid_dependence": {"enabled": False, "profile": "bogus"},
            "competing_noise": [{"cluster": 0, "label": 1, "share": 0.0, "favors": "boundary"}],
        },
    ],
    ids=["enabled-nothing-placed", "noise-places-nothing"],
)
def test_a_profile_typo_is_refused_even_when_nothing_is_placed(overrides):
    """[CLM-110] used to fire only when a label was actually placed by profile."""
    with pytest.raises(ValueError) as excinfo:
        generate_clm_labels(CLUSTERS, COORDS, base_custom_cfg(**overrides), rng=1)
    assert getattr(excinfo.value, "code", None) == 110


@pytest.mark.parametrize(
    "overrides",
    [
        {"centroid_dependence": {"enabled": np.True_, "favors": "core"}},
        {"centroid_dependence": {"enabled": False, "profile": "bogus", "steepness": True}},
        {
            "centroid_dependence": {"profile": "bogus"},
            "competing_noise": [{"cluster": 0, "label": 1, "share": 0.5, "favors": "random"}],
        },
        {"centroid_dependence": {"enabled": True, "profile": "linear", "steepness": "x"}},
        {"target_metric": {**_TM, "max_iter": np.int64(0), "tolerance": 0}},
        {"target_metric": {**_TM, "value": np.float64(0.5)}},
        {"assignment_matrix": _rows(clusters=(0,), recall_target=1)},
        {"single_match": "x"},
        {
            "matching_mode": "single",
            "single_match": {"cluster": 0, "label": 0},
            "assignment_matrix": [None],
            "target_metric": _TM,
        },
        {"centroid_dependence": {"enabled": True, "profile": "linear", "steepness": -2.0}},
        {"assignment_matrix": _rows(recall_target=-0.5), "target_metric": _TM},
        {"matching_mode": "random", "balance": "balanced", "proportions": [0.5, 0.6, -0.1, 0.0]},
    ],
    ids=[
        "numpy-bool",
        "unread-profile-and-steepness",
        "random-noise-reads-no-profile",
        "linear-reads-no-steepness",
        "numpy-int-max-iter",
        "numpy-float-value",
        "tuple-clusters-int-recall",
        "custom-reads-no-single-match",
        "single-reads-no-matrix",
        "linear-reads-no-negative-steepness",
        "target-reads-no-negative-recall",
        "balanced-reads-no-negative-proportions",
    ],
)
def test_values_of_the_right_type_or_unread_keys_still_run(overrides):
    """The [CLM-141] checks refuse only what is read, and accept numpy scalars."""
    out = generate_clm_labels(CLUSTERS, COORDS, base_custom_cfg(**overrides), rng=1)
    assert len(out) == N


@pytest.mark.parametrize(
    "sizing",
    [
        {"balance": "unbalanced", "proportions": [0.5, 0.5]},
        {"balance": "unbalanced", "proportions": [0.3, 0.3, 0.2, 0.1]},
        {"balance": "unbalanced", "proportions": [0.5, 0.6, -0.1, 0.0]},
        {"balance": "unbalanced"},
        {"balance": "unbalanced", "skew_rule": "bogus"},
        {"balance": "unbalanced", "skew_rule": "geometric", "skew_params": {"ratio": -0.5}},
        {"balance": "Balanced"},
        {"skew_params": {"alpha": 0}},
    ],
    ids=[
        "length-121",
        "sum-106",
        "negative",
        "no-skew-rule-203",
        "unknown-skew-107",
        "skew-params-131",
        "balance-typo-132",
        "skew-params-only",
    ],
)
def test_perfect_never_reads_the_sizing_keys(sizing, caplog):
    """'perfect' pairs label i with cluster i, so its counts are the cluster sizes.

    It used to resolve and validate balance/proportions/skew first and then
    discard the result, so keys [CLM-302] calls ignored could still abort the
    run, or leave the dataset unlabelled ([CLM-203]).
    """
    cfg = {"num_classes": 4, "matching_mode": "perfect", **sizing}
    with caplog.at_level(logging.WARNING, logger="clmsynth"):
        out = generate_clm_labels(CLUSTERS, COORDS, cfg, rng=1)
    assert np.array_equal(np.asarray(out), CLUSTERS)
    assert "[CLM-302]" in caplog.text


def test_random_never_reads_centroid_dependence(caplog):
    """'random' places no point by its distance to a centroid, so data without
    features is labelled, the block is not validated, and [CLM-311] says so
    unless it is switched off. Both used to be refused with [CLM-125], spatial
    competing_noise too, which is [CLM-115] under random."""
    cfg = {"num_classes": 4, "matching_mode": "random", "balance": "balanced"}
    expected = generate_clm_labels(CLUSTERS, None, cfg, rng=1)
    for cd, warns in (({"enabled": True}, True), ({"enabled": "no", "favors": "x"}, True),
                      ({"enabled": False, "favors": "x"}, False)):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="clmsynth"):
            out = generate_clm_labels(CLUSTERS, None, {**cfg, "centroid_dependence": cd},
                                      rng=1)
        assert out.equals(expected), cd
        assert ("[CLM-311]" in caplog.text) is warns, cd

    noise = {**cfg, "competing_noise": [{"cluster": 0, "label": 1, "favors": "core"}]}
    with pytest.raises(ValueError) as excinfo:
        generate_clm_labels(CLUSTERS, None, noise, rng=1)
    assert getattr(excinfo.value, "code", None) == 115


@pytest.mark.parametrize(
    "cfg,expected",
    [
        ({"num_classes": 4, "balance": "unbalanced"}, 202),
        ({"num_classes": 4, "matching_mode": None, "balance": "unbalanced"}, 202),
        (
            {
                "num_classes": 4,
                "matching_mode": "bogus",
                "balance": "unbalanced",
                "proportions": [0.5, 0.5],
            },
            101,
        ),
        (
            {
                "num_classes": 4,
                "matching_mode": "Single",
                "target_metric": {"type": "mcc", "value": 0.5},
            },
            101,
        ),
        (
            {
                "num_classes": 3,
                "matching_mode": "perfect",
                "balance": "unbalanced",
                "proportions": [0.5, 0.5],
            },
            102,
        ),
    ],
    ids=["missing-mode", "valueless-mode", "unknown-mode", "unknown-mode-with-target",
         "perfect-M-ne-K"],
)
def test_mode_errors_are_reported_before_sizing_errors(cfg, expected):
    """The mode decides which keys are read at all, so it is checked first.

    A sizing error used to stand in for the real one: [CLM-203] for a missing
    mode, [CLM-121] for an unknown one or for 'perfect' with M != K, and
    [CLM-111] for a misspelled mode that carries a target_metric. A mode written
    with no value is missing ([CLM-202]), not an unknown mode named None
    ([CLM-101]).
    """
    with pytest.raises((ValueError, KeyError)) as excinfo:
        generate_clm_labels(CLUSTERS, COORDS, cfg, rng=1)
    assert getattr(excinfo.value, "code", None) == expected


@pytest.mark.parametrize(
    "rule,deviates",
    [
        ("proportional_to_marginal", False),
        ("uniform", True),
        ("concentrated", True),
    ],
    ids=["marginal", "uniform", "concentrated"],
)
def test_spillover_reports_a_broken_marginal(rule, deviates, caplog):
    """[CLM-304] fires exactly when the delivered counts left their target.

    The catalog holds one fixture per code, a uniform run, so the other two rules
    are covered here.
    """
    cfg = base_custom_cfg(spillover_rule=rule)
    with caplog.at_level(logging.WARNING, logger="clmsynth"):
        out = generate_clm_labels(CLUSTERS, COORDS, cfg, rng=1)
    counts = list(np.bincount(np.asarray(out), minlength=4))
    assert (counts != [400, 300, 200, 100]) is deviates, counts
    assert ("[CLM-304]" in caplog.text) is deviates, caplog.text


@pytest.mark.parametrize(
    "label1_recall,shares,placed,warned",
    [
        (0.9, {0: 0.75}, {0: 30}, None),
        (0.95, {0: 0.75}, {0: 15}, "places 15 of the 30 points its share asks"),
        (1.0, {0: 0.75}, {0: 0}, "has no effect: label 1 has 0 of its 300 points left"),
        (0.99, {0: 0.0375, 2: 0.075}, {0: 2, 2: 1}, None),
    ],
    ids=["all-left", "part-left", "none-left", "rounding"],
)
def test_competing_noise_takes_what_its_label_has_left(
    label1_recall, shares, placed, warned, caplog
):
    """Under proportional_to_marginal the label counts come before competing_noise.

    Label 1 holds 300 points and its rule places label1_recall of them in cluster
    1. Its entries convert a share of the 40 points cluster 0 leaves unclaimed
    (20 of 200 in cluster 2), and together they place at most what the rule left:
    30 of 30, 15 of 15, none of 0. They used to place their whole share and take
    the label past its target ([CLM-304]); [CLM-305] now says what an entry did
    not place. Rounding never passes what is left: 1.5 + 1.5 of 3 is 2 + 1, not
    2 + 2, the earlier entry keeping the tie. Each case leaves label 1 nothing for
    spillover, so every label-1 point outside cluster 1 is an entry's.
    """
    matrix = [{"label": i, "clusters": [i], "recall_target": 0.9} for i in range(4)]
    matrix[1]["recall_target"] = label1_recall
    noise = [{"cluster": k, "label": 1, "share": s, "favors": "random"} for k, s in shares.items()]
    cfg = base_custom_cfg(assignment_matrix=matrix, competing_noise=noise)
    with caplog.at_level(logging.WARNING, logger="clmsynth"):
        out = np.asarray(generate_clm_labels(CLUSTERS, COORDS, cfg, rng=1))
    assert list(np.bincount(out, minlength=4)) == [400, 300, 200, 100]
    assert "[CLM-304]" not in caplog.text, caplog.text
    assert ("[CLM-305]" in caplog.text) is (warned is not None), caplog.text
    assert warned is None or warned in caplog.text, caplog.text
    assert {k: int(np.sum(out[CLUSTERS == k] == 1)) for k in placed} == placed


# The target_metric search cases below run on four clusters of 200, the catalog's
# geometry, where the band of recall levels a claim blocks is easy to read off.
EQUAL = np.repeat([0, 1, 2, 3], 200)
EQUAL_COORDS = np.random.default_rng(0).normal(size=(800, 2))

# The line the search logs per [CLM-15x] code among its blocked recall levels,
# before [CLM-120] or [CLM-306]. It quotes the code although nothing was raised.
BLOCKED_LINE = re.compile(
    r"target_metric: (\d+) probed recall level\(s\) in \[([\d.]+), ([\d.]+)\] are "
    r"infeasible; at alpha=[\d.]+: \[CLM-(\d+)\]"
)


def equal_cfg(**overrides):
    """`base_custom_cfg` sized for EQUAL: four labels of 200."""
    return base_custom_cfg(**{"proportions": [0.25] * 4, **overrides})


def over_claiming_noise():
    """Two entries each converting 70% of cluster 0's unclaimed points."""
    return [
        {"cluster": 0, "label": 1, "share": 0.7, "favors": "random"},
        {"cluster": 0, "label": 2, "share": 0.7, "favors": "random"},
    ]


def blocked_lines(caplog):
    """(code, levels, lowest alpha, highest alpha) per blocked-level line, in log order."""
    found = [BLOCKED_LINE.match(r.getMessage()) for r in caplog.records]
    return [(int(m[4]), int(m[1]), m[2], m[3]) for m in found if m]


def reported_by_306(caplog) -> float:
    """The achieved value [CLM-306] quotes for the closest level."""
    match = re.search(r"\[CLM-306\].*achieved=(-?[\d.]+)", caplog.text)
    assert match, f"no [CLM-306] logged. Captured:\n{caplog.text}"
    return float(match[1])


@pytest.mark.parametrize(
    "overrides,blocked",
    [
        (
            {
                "assignment_matrix": [
                    {"label": i, "clusters": [i], "recall_target": 0.9} for i in (1, 2, 3)
                ]
            },
            [(152, 11, "0.000", "1.000")],
        ),
        (
            {"proportions": [0.275, 0.45, 0.15, 0.125]},
            [(152, 10, "0.000", "0.558"), (150, 9, "0.559", "1.000")],
        ),
    ],
    ids=["one-code", "two-codes"],
)
def test_a_target_with_no_feasible_level_names_what_blocked_the_levels(
    overrides, blocked, caplog
):
    """[CLM-120] used to arrive alone. The search dropped each probe's
    [CLM-15x], so the user learned that no recall level fits, not why.

    Every blocked probe now keeps its error, and before [CLM-120] the search
    logs one line per code, lowest alpha first, naming the levels it blocked.
    one-code: no rule touches cluster 0, so the two entries over-claim its 200
    unclaimed points at every level. two-codes: the entries over-claim what
    label 0's rule leaves of cluster 0 until it fills the cluster at alpha 0.91,
    but from 0.559 up label 1's rule needs more than cluster 1's 200 points. The
    search probes between 0.5 and 0.6, where the code changes, down to half a point
    of the dataset, finds no level that fits, and the lines count those probes too.
    Nothing is delivered, and no [CLM-306] is logged: there is no closest level to
    report.
    """
    cfg = equal_cfg(
        competing_noise=over_claiming_noise(),
        target_metric={"type": "mcc", "value": 0.5},
        **overrides,
    )
    with caplog.at_level(logging.WARNING, logger="clmsynth"):
        with pytest.raises(ValueError) as excinfo:
            generate_clm_labels(EQUAL, EQUAL_COORDS, cfg, rng=42)
    assert not isinstance(excinfo.value, InfeasibleAllocationError), str(excinfo.value)
    assert getattr(excinfo.value, "code", None) == 120, str(excinfo.value)
    assert blocked_lines(caplog) == blocked, caplog.text
    assert "[CLM-306]" not in caplog.text, caplog.text


@pytest.mark.parametrize(
    "overrides,target",
    [
        (
            {"proportions": [0.375, 0.25, 0.25, 0.125], "competing_noise": over_claiming_noise()},
            0.635,
        ),
        ({"proportions": [0.3625, 0.2125, 0.2125, 0.2125]}, 0.6945),
    ],
    ids=["band", "edge"],
)
def test_the_search_finds_the_levels_that_fit_between_grid_levels(overrides, target, caplog):
    """The refinement stays between grid levels that fit, so a target reached only
    between two grid levels was lost. band: label 0 holds 300 points; below alpha
    0.665 the entries over-claim what its rule leaves of cluster 0 ([CLM-152]),
    above 0.67 the rule needs more than the cluster's 200 points ([CLM-150]), so
    no grid level fits and the run ended in [CLM-120]. edge: label 0 holds 290
    points, levels fit up to 0.693, and the grid's last that fits, 0.6, leaves
    the search at 0.6035 with [CLM-306]. The search now probes the grid step where
    the outcome changes and delivers the target.
    """
    cfg = equal_cfg(target_metric={"type": "mcc", "value": target}, **overrides)
    with caplog.at_level(logging.WARNING, logger="clmsynth"):
        out = generate_clm_labels(EQUAL, EQUAL_COORDS, cfg, rng=42).to_numpy()
    assert clustering_mcc(EQUAL, out) == pytest.approx(target, abs=0.01)
    assert "[CLM-306]" not in caplog.text and "[CLM-120]" not in caplog.text, caplog.text


def test_over_claiming_noise_without_a_target_still_raises_152():
    """Without target_metric there is one recall level, the configured one, and an
    over-claim there is what it always was: an InfeasibleAllocationError coded
    [CLM-152] (cluster 0 keeps 20 of its 200 points unclaimed at recall 0.9, and
    the entries claim 14 each). Making the search report its blocked levels
    must not have touched this path; test_04_failure_modes covers the pipeline
    half, a dataset written without the label.
    """
    cfg = equal_cfg(competing_noise=over_claiming_noise())
    with pytest.raises(InfeasibleAllocationError) as excinfo:
        generate_clm_labels(EQUAL, EQUAL_COORDS, cfg, rng=42)
    assert getattr(excinfo.value, "code", None) == 152, str(excinfo.value)
    assert "jointly claim 28 points but only 20" in str(excinfo.value), str(excinfo.value)


def test_the_gap_search_reaches_a_band_on_labels_of_five_points():
    """Five labels of 5 points, three rows and two competing_noise entries on a
    cluster of 8: 0.5 is [CLM-152], 0.6 is [CLM-151], and 0.51 to 0.58 fit. The gap
    search stops at half a point of the largest label, here 0.1, the grid step
    itself, so it made no probe and the run ended in [CLM-120]. When no level fits
    it now goes on to half a point of the dataset."""
    truth = np.repeat([0, 1], [8, 17])
    coords = np.random.default_rng(0).normal(size=(25, 2))
    cfg = {"num_classes": 5, "matching_mode": "custom", "balance": "balanced",
           "assignment_matrix": [{"clusters": [0], "label": j, "recall_target": 0.55}
                                 for j in range(3)],
           "competing_noise": [{"cluster": 0, "label": j, "share": 0.7, "favors": "random"}
                               for j in (3, 4)],
           "target_metric": {"type": "mcc", "value": 0.2}}
    report: dict[str, Any] = {}
    out = generate_clm_labels(truth, coords, cfg, rng=1, report=report)
    assert 0.5 < report["alpha"] < 0.6
    assert abs(clustering_mcc(truth, out.to_numpy()) - 0.2) <= 0.01


def test_a_missed_target_delivers_the_closest_label_and_names_the_blocked_levels(caplog):
    """Label 0 holds 776 of 800 points, so from alpha 0.259 up its rule needs more
    than cluster 0's 200 points ([CLM-150]), and no feasible level reaches 0.5.
    The search probes between the grid levels 0.2 and 0.3, where that starts.

    The miss used to be reported twice and without its cause: [CLM-306] and
    [CLM-309] for the same value, nothing about the blocked levels. Now the
    [CLM-150] line names them, [CLM-306] follows, and the closest label is
    delivered with the value [CLM-306] quotes: on the run seed the search scores
    the labeling it delivers. No [CLM-309], nothing diverged; no [CLM-120], some
    level was feasible.
    """
    cfg = equal_cfg(
        proportions=[0.97, 0.01, 0.01, 0.01], target_metric={"type": "mcc", "value": 0.5}
    )
    with caplog.at_level(logging.WARNING, logger="clmsynth"):
        out = generate_clm_labels(EQUAL, EQUAL_COORDS, cfg, rng=42).to_numpy()

    assert blocked_lines(caplog) == [(150, 11, "0.259", "1.000")], caplog.text
    messages = [r.getMessage() for r in caplog.records]
    first_blocked = next(i for i, m in enumerate(messages) if BLOCKED_LINE.match(m))
    missed = [i for i, m in enumerate(messages) if "[CLM-306]" in m]
    assert len(missed) == 1 and first_blocked < missed[0], caplog.text
    assert "[CLM-120]" not in caplog.text and "[CLM-309]" not in caplog.text, caplog.text
    assert list(np.bincount(out, minlength=4)) == [776, 8, 8, 8]
    assert clustering_mcc(EQUAL, out) == pytest.approx(reported_by_306(caplog), abs=5e-5)


def test_150_under_a_target_names_the_search_level_not_a_recall_target(caplog):
    """Under target_metric a [CLM-150] comes from a search probe, whose recall is
    the level being probed: recall_target is not read ([CLM-303]).

    Its advice used to say "The rule's recall_target=0.3 is feasible up to ...
    Lower it", pointing at a key the search ignores, and printed a grid level
    raw (0.7000000000000001). It now names the level, to three places (the lowest
    one blocked, 0.259375, found between the grid levels 0.2 and 0.3), and the
    highest level that fits: 0.259 x 776 = 200.98, which rounds down to the 200
    points the cluster holds.
    """
    cfg = equal_cfg(
        proportions=[0.97, 0.01, 0.01, 0.01], target_metric={"type": "mcc", "value": 0.5}
    )
    with caplog.at_level(logging.WARNING, logger="clmsynth"):
        generate_clm_labels(EQUAL, EQUAL_COORDS, cfg, rng=42)

    line = next(r.getMessage() for r in caplog.records if BLOCKED_LINE.match(r.getMessage()))
    assert "search's recall level alpha=0.259" in line, line
    assert "levels up to 0.259 fit here" in line, line
    assert "Lower it" not in line, line
    assert not re.search(r"\d\.\d{5,}", line), line


@pytest.mark.parametrize(
    "probe_seed,diverges",
    [(None, False), (42, False), (7, True)],
    ids=["empty", "run-seed", "other-seed"],
)
def test_309_reports_only_a_probe_seed_divergence(probe_seed, diverges, caplog):
    """[CLM-309] used to fire on every delivered value outside tolerance, so each
    missed target came with [CLM-306] and [CLM-309] at once.

    It now reports one thing: the delivered labeling is not the one the search
    scored at that alpha. That takes a target_metric.probe_seed other than the
    run seed (42 here); left out, empty, or set to the run seed, the search scores
    the labeling it delivers. The missed config above: the label is delivered
    every time, and only the divergent run delivers a value [CLM-306] did not quote.

    An empty probe_seed (`probe_seed:`, None) seeded each probe from fresh OS
    entropy, so the search scored labelings on no stream the run could deliver.
    """
    tm: dict[str, Any] = {"type": "mcc", "value": 0.5, "probe_seed": probe_seed}
    cfg = equal_cfg(proportions=[0.97, 0.01, 0.01, 0.01], target_metric=tm)
    with caplog.at_level(logging.WARNING, logger="clmsynth"):
        out = generate_clm_labels(EQUAL, EQUAL_COORDS, cfg, rng=42).to_numpy()

    assert list(np.bincount(out, minlength=4)) == [776, 8, 8, 8]
    assert ("[CLM-309]" in caplog.text) is diverges, caplog.text
    delivered = clustering_mcc(EQUAL, out)
    assert (abs(delivered - reported_by_306(caplog)) > 5e-5) is diverges, caplog.text


def test_305_is_not_warned_by_a_search_probe(caplog):
    """[CLM-305] says an entry had no effect: its cluster had no unclaimed point.

    Every search probe used to warn it too, so the probe at alpha 1, where rule 0
    fills cluster 0, reported an entry that the delivered alpha 0.5 applies:
    the rule leaves 100 of cluster 0's points unclaimed and the entry converts
    half of them to label 1. Probes no longer warn it; the delivered labeling
    has the entry's points and the log says nothing against them.
    """
    cfg = equal_cfg(
        competing_noise=[{"cluster": 0, "label": 1, "share": 0.5, "favors": "random"}],
        target_metric={"type": "mcc", "value": 0.5, "tolerance": 0.05},
    )
    with caplog.at_level(logging.WARNING, logger="clmsynth"):
        out = generate_clm_labels(EQUAL, EQUAL_COORDS, cfg, rng=42).to_numpy()
    assert "[CLM-305]" not in caplog.text, caplog.text
    assert int(np.sum(out[EQUAL == 0] == 1)) >= 50, "the entry placed nothing in cluster 0"


def test_305_is_still_warned_when_the_delivered_alpha_fills_the_cluster(caplog):
    """The other half: the warning is true of the delivered labeling, so it stays.

    Four clusters of 50, two entries claiming 90% of cluster 0's unclaimed points
    each: below alpha 1 they over-claim ([CLM-152]), so the search delivers alpha
    1, where rule 0 takes the whole cluster and both entries have nothing left.
    One [CLM-305] per entry, and cluster 0 holds label 0 only.
    """
    clusters = np.repeat([0, 1, 2, 3], 50)
    cfg = equal_cfg(
        competing_noise=[
            {"cluster": 0, "label": 1, "share": 0.9, "favors": "random"},
            {"cluster": 0, "label": 2, "share": 0.9, "favors": "random"},
        ],
        target_metric={"type": "mcc", "value": 0.5},
    )
    with caplog.at_level(logging.WARNING, logger="clmsynth"):
        out = generate_clm_labels(clusters, EQUAL_COORDS[:200], cfg, rng=42).to_numpy()
    assert re.search(r"\[CLM-306\].*alpha=1\.0000", caplog.text), caplog.text
    assert caplog.text.count("[CLM-305]") == 2, caplog.text
    assert set(out[clusters == 0].tolist()) == {0}


# ---------------------------------------------------------------------------
# Size ceiling: the highest value any labeling with the label counts can score
# ---------------------------------------------------------------------------


def three_label_cfg(**overrides):
    """Three labels of 272/264/264 on EQUAL, label i in cluster i, cluster 3 left
    to spillover. No recall_target: every case here sets a target_metric."""
    return base_custom_cfg(
        **{
            "num_classes": 3,
            "proportions": [0.34, 0.33, 0.33],
            "assignment_matrix": [{"label": i, "clusters": [i]} for i in range(3)],
            **overrides,
        }
    )


def every_labeling(sizes, M):
    """(clusters, labeling, sorted label counts) for every K x M table with row sums `sizes`."""
    clusters = np.repeat(np.arange(len(sizes)), sizes)
    rows = [[r for r in itertools.product(range(n + 1), repeat=M) if sum(r) == n] for n in sizes]
    for table in itertools.product(*rows):
        labeling = np.concatenate([np.repeat(np.arange(M), row) for row in table])
        yield clusters, labeling, tuple(sorted(np.sum(table, axis=0).tolist(), reverse=True))


@pytest.mark.parametrize(
    "sizes,M",
    [pytest.param((3, 2, 1), 3, marks=pytest.mark.slow), ((2, 2, 2), 2),
     pytest.param((2, 2, 2), 3, marks=pytest.mark.slow),
     pytest.param((4, 2), 3, marks=pytest.mark.slow), ((2, 2, 1, 1), 2),
     pytest.param((2, 2, 1, 1), 3, marks=pytest.mark.slow)],
)
def test_rk_ceiling_is_the_highest_mcc_any_labeling_with_the_counts_scores(sizes, M):
    """The size ceiling the engine reports is MetricCeilings.rk_ceiling.

    Every labeling of a small geometry, scored by the engine's own
    clustering_mcc: for each set of label counts the highest value equals the
    ceiling, never more and never less. ari_bound is only a bound: no labeling
    exceeds it, and some counts never reach it.
    """
    best_mcc: dict[tuple[int, ...], float] = {}
    best_ari: dict[tuple[int, ...], float] = {}
    for clusters, labeling, counts in every_labeling(sizes, M):
        best_mcc[counts] = max(best_mcc.get(counts, -1.0), clustering_mcc(clusters, labeling))
        best_ari[counts] = max(best_ari.get(counts, -1.0), clustering_ari(clusters, labeling))
    for counts, top in best_mcc.items():
        assert top == pytest.approx(MetricCeilings.rk_ceiling(sizes, counts), abs=1e-12), counts
        assert best_ari[counts] <= MetricCeilings.ari_bound(sizes, counts) + 1e-12, counts


@pytest.mark.parametrize("ceiling", [MetricCeilings.rk_ceiling, MetricCeilings.ari_bound],
                         ids=["rk_ceiling", "ari_bound"])
@pytest.mark.parametrize("sizes", [[1.5, 2.5], ["1", "2"]], ids=["fractions", "text"])
def test_a_ceiling_takes_counts_only(ceiling, sizes):
    """1.5 was truncated to 1 and "1" parsed, and the ceiling of other sizes came
    back."""
    with pytest.raises(ValueError, match="lists of counts"):
        ceiling(sizes, [1, 2])


@pytest.mark.parametrize("score,selectors", [
    (clustering_ari, ()), (clustering_mcc, ()),
    (clustering_ari_pair, (1, 1)), (clustering_mcc_pair, (1, 1)),
])
def test_metrics_refuse_ragged_label_vectors(score, selectors):
    flat = [1, 2, 3, 4]
    ragged = [1, [2, 3], 3, 4]
    for true, pred in ((flat, ragged), (ragged, flat)):
        with pytest.raises(ValueError, match="labels_true and labels_pred must be 1-D"):
            score(true, pred, *selectors)


@pytest.mark.parametrize("score", [clustering_ari_pair, clustering_mcc_pair])
def test_pair_metrics_refuse_array_like_selectors(score):
    ids = [1, 2, 1, 2]
    for cluster, label in (([1], 1), (1, [1, 2, 1, 2]), ([1, [2]], 1)):
        with pytest.raises(ValueError, match="scalar ID"):
            score(ids, ids, cluster, label)
    assert score(ids, ids, np.array(1), np.int64(1)) == 1.0


@pytest.mark.parametrize("ceiling", [MetricCeilings.rk_ceiling, MetricCeilings.ari_bound])
def test_ceiling_checks_large_counts_and_totals_separately(ceiling):
    with pytest.raises(ValueError, match="lists of counts"):
        ceiling([2**63], [2**62, 2**62])
    with pytest.raises(ValueError, match=f"got {2**64} and 0"):
        ceiling([2**62] * 4, [0])
    assert ceiling([2**62, 2**62], [2**62, 2**62]) == 1.0


def test_rk_ceiling_stays_in_range_for_large_counts():
    sizes = [880260973, 3066284567, 945589051]
    score = MetricCeilings.rk_ceiling(sizes, [sizes[0], sizes[2], sizes[1]])
    assert score <= 1.0
    assert score == pytest.approx(1.0)
    assert MetricCeilings.rk_ceiling([2**63 - 1, 1], [1, 2**63 - 1]) == pytest.approx(1.0)
    assert MetricCeilings.rk_ceiling([2**63 - 1], [0, 2**63 - 1]) == 0.0


@pytest.mark.parametrize("draws", [[1], [1, 1, 0, 1, 0]], ids=["one-for-three", "five-for-three"])
def test_placement_takes_one_spillover_draw_per_point_left(draws):
    """Called directly, one draw was spread over the three points the targets leave,
    and of five draws two were dropped. A run passes one draw per point left."""
    coords = np.arange(10, dtype=float).reshape(5, 2)
    with pytest.raises(ValueError, match="spillover draws"):
        assign_points_in_cluster(coords, {0: 2}, draws, {}, np.random.default_rng(0))


def test_placement_refuses_more_demand_than_the_cluster_holds():
    """Eight points of label 0 asked of a cluster of five came back as five."""
    coords = np.arange(10, dtype=float).reshape(5, 2)
    with pytest.raises(ValueError, match="ask for 8 points of a cluster of 5"):
        assign_points_in_cluster(coords, {0: 8}, [], {}, np.random.default_rng(0))


def test_the_size_ceiling_follows_the_label_counts_not_m_and_k():
    """sqrt(M(M-1)/(K(K-1))) is the ceiling of a balanced merge of equal clusters
    only. Four clusters of 100 merged 3+1 into two labels score 0.4714, above its
    0.4082. The size ceiling reads the label counts: it is 0.4082 for 200/200 and
    0.4714 for 300/100, and the 3+1 merge reaches it.
    """
    clusters = np.repeat([0, 1, 2, 3], 100)
    merged = np.where(clusters < 3, 0, 1)
    closed_form = math.sqrt(2 * 1 / (4 * 3))
    assert clustering_mcc(clusters, merged) > closed_form + 0.06
    assert MetricCeilings.rk_ceiling([100] * 4, [300, 100]) == pytest.approx(
        clustering_mcc(clusters, merged), abs=1e-12
    )
    assert MetricCeilings.rk_ceiling([100] * 4, [200, 200]) == pytest.approx(closed_form, abs=1e-12)


@pytest.mark.parametrize(
    "kind,name,ceiling",
    [("mcc", "ceiling", MetricCeilings.rk_ceiling), ("ari", "bound", MetricCeilings.ari_bound)],
    ids=["mcc", "ari"],
)
def test_a_missed_target_names_the_size_ceiling(kind, name, ceiling, caplog):
    """[CLM-306] used to name only the closest value it found, so a target no
    labeling can reach read like a search that ran out of iterations. With the
    label counts fixed it now also names their size ceiling (a bound for ari),
    and says when the target is above it. It fires exactly as before.
    """
    cfg = three_label_cfg(target_metric={"type": kind, "value": 0.99, "tolerance": 0.001})
    with caplog.at_level(logging.WARNING, logger="clmsynth"):
        generate_clm_labels(EQUAL, EQUAL_COORDS, cfg, rng=42)
    value = ceiling([200] * 4, [272, 264, 264])
    line = next(r.getMessage() for r in caplog.records if "[CLM-306]" in r.getMessage())
    assert line.endswith(
        f"Size {name} for these label counts: {kind}={value:.4f}; the target is above "
        "it, so no labeling with these counts reaches it."
    ), line


@pytest.mark.parametrize(
    "overrides,ceiling",
    [({}, True), ({"spillover_rule": "uniform"}, False)],
    ids=["counts-fixed", "counts-can-move"],
)
def test_a_negative_mcc_target_is_named_as_unreachable(overrides, ceiling, caplog):
    """The matching maximises R_K and R_K averages 0 over all matchings, so no
    labeling scores below 0 whatever its counts. [CLM-306] says so for a target
    below 0, with or without a size ceiling to name. It fires as before.
    """
    cfg = three_label_cfg(target_metric={"type": "mcc", "value": -0.3}, **overrides)
    with caplog.at_level(logging.WARNING, logger="clmsynth"):
        out = generate_clm_labels(EQUAL, EQUAL_COORDS, cfg, rng=42).to_numpy()
    line = next(r.getMessage() for r in caplog.records if "[CLM-306]" in r.getMessage())
    assert line.endswith(" mcc is never below 0, so no labeling reaches the target."), line
    assert ("Size ceiling" in line) is ceiling, line
    assert clustering_mcc(EQUAL, out) >= 0


def test_the_report_names_the_request_the_delivery_the_highest_and_the_ceiling(caplog):
    """`report` receives what was only logged: the request, the delivered value,
    the highest value the search's probes scored, and the size ceiling.

    The target 0.5 is met at alpha 0.527; the probes saw 0.6594 at alpha 0.7,
    which is recorded too. The ceiling of 272/264/264 on four clusters of 200 is
    0.7071. Reported only: a run without `report` delivers the same labels.
    """
    cfg = three_label_cfg(target_metric={"type": "mcc", "value": 0.5})
    report: dict[str, Any] = {}
    with caplog.at_level(logging.INFO, logger="clmsynth"):
        out = generate_clm_labels(EQUAL, EQUAL_COORDS, cfg, rng=42, report=report).to_numpy()

    assert report["scope"] == "global" and report["type"] == "mcc"
    assert report["requested"] == 0.5
    assert report["achieved"] == pytest.approx(clustering_mcc(EQUAL, out), abs=1e-12)
    assert abs(report["achieved"] - 0.5) <= 0.01
    assert report["highest"] == pytest.approx(0.6594, abs=1e-4)
    assert report["highest_alpha"] == pytest.approx(0.7)
    assert report["ceiling"] == pytest.approx(
        MetricCeilings.rk_ceiling([200] * 4, np.bincount(out)), abs=1e-12
    )
    assert report["achieved"] < report["highest"] < report["ceiling"]
    assert "highest mcc the search found is 0.6594 (alpha=0.7000); size ceiling 0.7071" in (
        caplog.text
    ), caplog.text
    assert np.array_equal(out, generate_clm_labels(EQUAL, EQUAL_COORDS, cfg, rng=42).to_numpy())


@pytest.mark.parametrize(
    "overrides,cause",
    [
        ({"spillover_rule": "uniform"}, "spillover_rule 'uniform'"),
        (
            {"spillover_rule": "concentrated", "concentrated_labels": [1]},
            "spillover_rule 'concentrated'",
        ),
    ],
    ids=["uniform", "concentrated"],
)
def test_no_size_ceiling_is_reported_when_the_counts_can_move(overrides, cause, caplog):
    """A size ceiling holds for one set of label counts. These spillover rules can
    deliver other counts at other recall levels, so none is reported: the log
    names the rule, [CLM-306] names no ceiling, and `report` holds None.
    competing_noise cannot move them: it places at most what a label has left.
    """
    cfg = three_label_cfg(target_metric={"type": "mcc", "value": 0.99}, **overrides)
    report: dict[str, Any] = {}
    with caplog.at_level(logging.INFO, logger="clmsynth"):
        generate_clm_labels(EQUAL, EQUAL_COORDS, cfg, rng=42, report=report)
    assert report["ceiling"] is None
    assert f"no size ceiling, since {cause} can move the label counts" in caplog.text, caplog.text
    assert "[CLM-306]" in caplog.text and "Size ceiling" not in caplog.text, caplog.text


def test_moved_counts_can_score_above_the_ceiling_of_their_targets():
    """Why the counts must be fixed. Two labels of 500 on 400/300/200/100, label 0
    in cluster 0 and the rest concentrated on label 1: at alpha 0.8 label 0 fills
    cluster 0 and the delivered counts are 400/600, scoring 0.6211, above 0.5916,
    the ceiling of the 500/500 targets.
    """
    cfg = {
        "num_classes": 2,
        "balance": "balanced",
        "matching_mode": "custom",
        "assignment_matrix": [{"label": 0, "clusters": [0]}],
        "spillover_rule": "concentrated",
        "concentrated_labels": [1],
        "target_metric": {"type": "mcc", "value": 1.0},
    }
    report: dict[str, Any] = {}
    out = generate_clm_labels(CLUSTERS, COORDS, cfg, rng=42, report=report).to_numpy()
    assert list(np.bincount(out)) == [400, 600]
    assert report["achieved"] == pytest.approx(0.6211, abs=1e-4)
    assert report["achieved"] > MetricCeilings.rk_ceiling([400, 300, 200, 100], [500, 500]) + 0.02
    assert report["ceiling"] is None


def test_the_target_keys_are_filled_only_under_a_target():
    """scope 'pair' reports its request and delivery and no ceiling: its range is
    [CLM-307]'s. Without a target_metric the report has only what each
    assignment_matrix row placed."""
    pair: dict[str, Any] = {}
    cfg = {
        "num_classes": 4,
        "balance": "balanced",
        "matching_mode": "single",
        "single_match": {"cluster": 0, "label": 0},
        "target_metric": {"type": "mcc", "value": 0.6, "scope": "pair"},
    }
    out = generate_clm_labels(EQUAL, EQUAL_COORDS, cfg, rng=42, report=pair).to_numpy()
    assert pair == {
        "scope": "pair",
        "type": "mcc",
        "requested": 0.6,
        "achieved": clustering_mcc_pair(EQUAL, out, 0, 0),
    }

    no_target: dict[str, Any] = {}
    generate_clm_labels(EQUAL, EQUAL_COORDS, equal_cfg(), rng=42, report=no_target)
    assert list(no_target) == ["assignment_matrix"]


def test_a_seedless_call_runs_on_one_drawn_seed(monkeypatch):
    """rng=None draws one seed for the call. Passed on as None, every probe of the
    target search and the delivery drew a stream of their own, so the search scored
    labelings it never delivered ([CLM-309])."""
    seeds = []
    real = np.random.default_rng

    def spy(seed=None):
        seeds.append(seed)
        return real(seed)

    monkeypatch.setattr(np.random, "default_rng", spy)
    tm = {"type": "mcc", "value": 0.5}
    generate_clm_labels(EQUAL, EQUAL_COORDS, three_label_cfg(target_metric=tm), rng=None)
    assert seeds.count(None) == 1
    # A Generator passed on comes back as it is: it starts no stream of its own.
    started = [s for s in seeds if s is not None and not isinstance(s, np.random.Generator)]
    assert len(set(started)) == 1, seeds


def test_strict_refuses_a_delivered_value_outside_the_tolerance():
    """target_metric.strict: a value inside the tolerance is delivered with the
    same labels as without it; outside, [CLM-154] refuses the label after
    `report` is filled. An absent tolerance is 0 under strict, which an exact
    pair value meets."""
    from clmsynth.resolved_config import _resolve_target

    tm = {"type": "mcc", "value": 0.5, "tolerance": 0.01}
    plain = generate_clm_labels(EQUAL, EQUAL_COORDS, three_label_cfg(target_metric=tm), rng=42)
    strict = generate_clm_labels(EQUAL, EQUAL_COORDS,
                                 three_label_cfg(target_metric={**tm, "strict": True}), rng=42)
    assert np.array_equal(plain.to_numpy(), strict.to_numpy())

    exact = {"type": "mcc", "value": 0.5, "strict": True}
    report: dict[str, Any] = {}
    with pytest.raises(InfeasibleAllocationError, match=r"\[CLM-154\].*\(tolerance 0\.0\)"):
        generate_clm_labels(EQUAL, EQUAL_COORDS, three_label_cfg(target_metric=exact), rng=42,
                            report=report)
    assert report["achieved"] != 0.5 and report["ceiling"] is not None
    assert _resolve_target(exact)["tolerance"] == 0.0

    pair = {"num_classes": 4, "balance": "balanced", "matching_mode": "single",
            "single_match": {"cluster": 0, "label": 0}}
    pair_tm = {"type": "mcc", "scope": "pair", "strict": True}
    generate_clm_labels(EQUAL, EQUAL_COORDS, {**pair, "target_metric": {**pair_tm, "value": 1.0}},
                        rng=42)
    with pytest.raises(InfeasibleAllocationError, match=r"\[CLM-154\].*pair mcc"):
        generate_clm_labels(EQUAL, EQUAL_COORDS,
                            {**pair, "target_metric": {**pair_tm, "value": 0.6}}, rng=42)


@pytest.mark.parametrize(
    "cfg,tag",
    [
        (
            {
                "num_classes": 4,
                "matching_mode": "perfect",
                "target_metric": {"type": "mcc", "value": 0.5},
            },
            "[CLM-111]",
        ),
        (
            {
                "num_classes": 1,
                "matching_mode": "custom",
                "assignment_matrix": [{"clusters": [0], "label": 0}],
                "target_metric": {"type": "mcc", "value": 0.5},
            },
            "[CLM-111]",
        ),
        (
            {
                "num_classes": 4,
                "balance": "balanced",
                "matching_mode": "random",
                "target_metric": {"type": "mcc", "value": 0.5},
            },
            "[CLM-114]",
        ),
        (
            {
                "num_classes": 4,
                "balance": "balanced",
                "matching_mode": "random",
                "competing_noise": [{"cluster": 0, "label": 1, "share": 0.5}],
            },
            "[CLM-115]",
        ),
        (
            {
                "num_classes": 4,
                "balance": "balanced",
                "matching_mode": "single",
                "single_match": {"cluster": 0, "label": 0},
                "target_metric": {"type": "ari", "value": 0.5, "scope": "pair"},
            },
            "[CLM-123]",
        ),
    ],
    ids=["perfect+target", "one-class+target", "random+target", "random+competing", "pair+ari"],
)
def test_incompatible_mode_combinations_are_rejected(cfg, tag):
    with pytest.raises(ValueError) as excinfo:
        generate_clm_labels(CLUSTERS, COORDS, cfg, rng=1)
    assert tag in str(excinfo.value)


# Pair ARI. The engine refuses it with [CLM-123]: setting ARI to a target has no
# closed-form solution. The search below stays in the package, unused, and is
# tested on its own.


@pytest.mark.slow
def test_the_pair_ari_curve_is_sklearns_ari():
    """The pair ARI of the single-dominant construction over the label size
    m = 1..n_k (all of l* inside k*). Every point of it equals sklearn's
    adjusted_rand_score on the two binary partitions, and clustering_ari_pair,
    including the degenerate sizes: a cluster of one point, and a cluster
    holding every point. clustering_ari_pair refuses the one size where both
    partitions hold one group.
    """
    from sklearn.metrics import adjusted_rand_score

    from clmsynth.clm_label_engine import _pair_ari_curve

    for N in (2, 3, 7, 40):
        for n_k in range(1, N + 1):
            curve = _pair_ari_curve(N, n_k)
            cluster = np.r_[np.ones(n_k), np.zeros(N - n_k)]
            for m in range(1, n_k + 1):
                label = np.r_[np.ones(m), np.zeros(N - m)]
                assert curve[m - 1] == pytest.approx(
                    adjusted_rand_score(cluster, label), abs=1e-12
                ), (N, n_k, m)
                if n_k == m == N:
                    with pytest.raises(ValueError, match="each hold one group"):
                        clustering_ari_pair(cluster, label, 1, 1)
                    continue
                assert curve[m - 1] == pytest.approx(
                    clustering_ari_pair(cluster, label, 1, 1), abs=1e-12
                ), (N, n_k, m)


def test_the_pair_ari_floor_is_the_bottom_of_its_curve():
    """pair_reachable_range(kind='ari') reports the bottom of the curve, which is
    not at m = 1 when the cluster holds more than half the points: 600 of 1000
    bottom out below their value at m = 1, itself below 0.
    """
    from clmsynth.clm_label_engine import _pair_ari_curve, pair_reachable_range

    floor, top = pair_reachable_range(1000, 600, "ari")
    curve = _pair_ari_curve(1000, 600)
    assert top == 1.0 and floor == curve.min() < curve[0] < 0


def test_pair_scope_outside_single_mode_is_rejected():
    """The closed form is defined for one cluster/label pair, so `custom` has no pair."""
    with pytest.raises(ValueError) as excinfo:
        generate_clm_labels(
            CLUSTERS,
            COORDS,
            base_custom_cfg(target_metric={"type": "mcc", "value": 0.5, "scope": "pair"}),
            rng=1,
        )
    assert "[CLM-124]" in str(excinfo.value)


@pytest.mark.parametrize(
    "cfg,tag",
    [
        ({"num_classes": 4, "matching_mode": "bogus"}, "[CLM-101]"),
        (
            {
                "num_classes": 3,
                "matching_mode": "random",
                "balance": "unbalanced",
                "skew_rule": "bogus",
            },
            "[CLM-107]",
        ),
        ({"num_classes": 3, "matching_mode": "random", "balance": "Balanced"}, "[CLM-132]"),
        (
            {
                "num_classes": 2,
                "balance": "balanced",
                "matching_mode": "custom",
                "assignment_matrix": [{"label": 0, "clusters": [0, 1], "recall_target": 0.5}],
                "split_rule": "bogus",
                "spillover_rule": "proportional_to_marginal",
            },
            "[CLM-108]",
        ),
        (base_custom_cfg(spillover_rule="bogus"), "[CLM-109]"),
        (base_custom_cfg(centroid_dependence={"enabled": True, "profile": "bogus"}), "[CLM-110]"),
    ],
    ids=["matching_mode", "skew_rule", "balance", "split_rule", "spillover_rule", "profile"],
)
def test_unknown_rule_names_are_rejected(cfg, tag):
    with pytest.raises(ValueError) as excinfo:
        generate_clm_labels(CLUSTERS, COORDS, cfg, rng=1)
    assert tag in str(excinfo.value)


def test_split_rule_is_validated_wherever_custom_reads_it():
    """[CLM-108] fires under 'custom' even when every rule names one cluster.

    `_split_row_allocation` short-circuits a single-cluster rule without
    consulting `split_rule`, so a typo in that common shape used to pass
    silently, and a user correcting a `split_rule` they believed was active saw
    no change. It is now checked up front under 'custom', the one mode that
    reads it. Under the other modes it is still not read, so still not checked.
    """
    with pytest.raises(ValueError) as excinfo:
        generate_clm_labels(CLUSTERS, COORDS, base_custom_cfg(split_rule="bogus"), rng=1)
    assert "[CLM-108]" in str(excinfo.value)

    single = {
        "num_classes": 4,
        "balance": "balanced",
        "matching_mode": "single",
        "single_match": {"cluster": 0, "label": 0},
        "split_rule": "bogus",
    }
    out = generate_clm_labels(CLUSTERS, COORDS, single, rng=1)
    assert_contingency_invariant(out.to_numpy(), 4)


# ---------------------------------------------------------------------------
# Exact boundaries
# ---------------------------------------------------------------------------


def test_allocation_exceeding_capacity_by_one_point_is_infeasible():
    """The very next integer: 101 points demanded of a 100-point cluster."""
    with pytest.raises(InfeasibleAllocationError) as excinfo:
        generate_clm_labels(
            CLUSTERS,
            COORDS,
            {
                "num_classes": 2,
                "balance": "unbalanced",
                "proportions": [0.101, 0.899],
                "matching_mode": "custom",
                "assignment_matrix": [{"label": 0, "clusters": [3], "recall_target": 1.0}],
                "split_rule": "equal",
                "spillover_rule": "proportional_to_marginal",
            },
            rng=1,
        )
    assert "[CLM-150]" in str(excinfo.value)
    assert "proportions[0] = 0.101" in str(excinfo.value)


@pytest.mark.parametrize(
    ("sizes", "proportions", "rows", "split_rule", "expected"),
    [
        # 5.5 + 3.5 + 1 = 10 of 10 points round to 6 + 4 + 1: the later label at the
        # same fraction rounds down, and spillover gives it the point back.
        ((10, 30), [0.275, 0.175, 0.025, 0.525],
         [(0, [0], 0.5), (1, [0], 0.5), (2, [0], 1.0)], "proportional_to_size",
         [[6, 3, 1, 0], [5, 4, 0, 21]]),
        # 5.5/5.5 and 4.5/4.5 over two 10-point clusters: the later rule moves a point.
        ((10, 10, 20), [0.275, 0.225, 0.5], [(0, [0, 1], 1.0), (1, [0, 1], 1.0)], "equal",
         [[6, 4, 0], [5, 5, 0], [0, 0, 20]]),
        # 5.6 + 4.8 = 10.4 of 10 points: rounded down, 5 + 5 fits.
        ((10, 90), [0.14, 0.12, 0.74], [(0, [0], 0.4), (1, [0], 0.4)], "proportional_to_size",
         [[5, 5, 0], [9, 7, 74]]),
        # 12.75 of 12 points: rounded down, 12 fits.
        ((12, 88), [0.17, 0.83], [(0, [0], 0.75)], "proportional_to_size", [[12, 0], [5, 83]]),
        ((12, 88), [0.17, 0.83], [(0, [0], 0.8)], "proportional_to_size", "[CLM-150]"),
        ((10, 90), [0.14, 0.12, 0.74], [(0, [0], 0.6), (1, [0], 0.6)], "proportional_to_size",
         "[CLM-151]"),
    ],
)
def test_counts_take_any_rounding_that_fits(sizes, proportions, rows, split_rule, expected):
    """Each count may be its claim rounded down or up. [CLM-150] and [CLM-151]
    refuse only when no rounding fits: 13.6 of 12 points, 8.4 + 7.2 of 10."""
    clusters = np.repeat(np.arange(len(sizes)), sizes)
    cfg = {
        "num_classes": len(proportions),
        "balance": "unbalanced",
        "proportions": proportions,
        "matching_mode": "custom",
        "assignment_matrix": [
            {"label": label, "clusters": ks, "recall_target": r} for label, ks, r in rows
        ],
        "split_rule": split_rule,
    }
    if isinstance(expected, str):
        with pytest.raises(InfeasibleAllocationError, match=re.escape(expected)):
            generate_clm_labels(clusters, None, cfg, rng=1)
        return
    out = generate_clm_labels(clusters, None, cfg, rng=1).to_numpy()
    table = [np.bincount(out[clusters == k], minlength=len(proportions)).tolist()
             for k in range(len(sizes))]
    assert table == expected


def test_infeasible_single_blames_the_label_size_not_recall_target():
    """'single' has no recall_target key: it places the whole label in its cluster.

    [CLM-150] used to advise a 'max feasible recall_target', a key the user
    cannot set in this mode. Only a smaller label helps, so the message names
    the setting the label's size came from.
    """
    cfg = {
        "num_classes": 4,
        "balance": "unbalanced",
        "proportions": [0.1, 0.2, 0.3, 0.4],
        "matching_mode": "single",
        "single_match": {"cluster": 3, "label": 3},
        "spillover_rule": "proportional_to_marginal",
    }
    with pytest.raises(InfeasibleAllocationError) as excinfo:
        generate_clm_labels(CLUSTERS, COORDS, cfg, rng=1)
    message = str(excinfo.value)
    assert "[CLM-150]" in message
    assert "recall_target" not in message
    assert "proportions[3] = 0.4" in message


def test_infeasible_advice_is_itself_feasible():
    """The advised recall_target must work when the user applies it.

    2000 / 3000 = 0.6667 rounded to three places is 0.667, and 0.667 x 3000 =
    2001 points, one more than the cluster holds; the advice is rounded down.
    A recall_target above 1 (80 meant as 80 %) used to be told it was feasible
    up to capacity / budget, itself above 1 and refused by [CLM-153].
    """
    clusters = np.repeat([0, 1], [2000, 1000])
    cfg: dict[str, Any] = {
        "num_classes": 2,
        "balance": "unbalanced",
        "proportions": [1.0, 0.0],
        "matching_mode": "custom",
        "assignment_matrix": [{"label": 0, "clusters": [0], "recall_target": 0.8}],
        "spillover_rule": "proportional_to_marginal",
    }
    with pytest.raises(InfeasibleAllocationError) as excinfo:
        generate_clm_labels(clusters, None, cfg, rng=1)
    assert "feasible up to 0.666" in str(excinfo.value), str(excinfo.value)
    cfg["assignment_matrix"][0]["recall_target"] = 0.666
    generate_clm_labels(clusters, None, cfg, rng=1)

    over_one = base_custom_cfg()
    over_one["assignment_matrix"][3]["recall_target"] = 80
    with pytest.raises(InfeasibleAllocationError) as excinfo:
        generate_clm_labels(CLUSTERS, COORDS, over_one, rng=1)
    assert "must be at most 1.0" in str(excinfo.value), str(excinfo.value)


@pytest.mark.parametrize("value", [0.0, 1.0], ids=["independence", "ceiling"])
def test_solver_grid_endpoints_are_evaluable(value):
    """The coarse scan is the tenths 0.0, 0.1, ..., 1.0, so both endpoints are probed.

    Both are reached on this geometry, where the proportions equal the cluster
    sizes, so [CLM-306] does not appear; both must be evaluable rather than
    crashing the bracket search.
    """
    with collect_codes() as codes:
        out = generate_clm_labels(
            CLUSTERS,
            COORDS,
            base_custom_cfg(
                target_metric={"type": "mcc", "value": value, "tolerance": 0.05, "max_iter": 20}
            ),
            rng=1,
        )
    assert_contingency_invariant(out.to_numpy(), 4)
    assert 306 not in codes
    assert clustering_mcc(CLUSTERS, out) == pytest.approx(value, abs=0.05)


def test_dirichlet_alpha_controls_concentration():
    """Verify that `alpha` controls Dirichlet concentration.

    Small `alpha` concentrates mass on one label. Large `alpha` approaches a
    uniform split. The general invariants at `alpha=1.0` do not detect a
    fixed `alpha`. Comparing several seeds reduces sensitivity to any one draw.
    """

    def spread(alpha, seed):
        counts = resolve_label_counts(
            {
                "num_classes": 5,
                "balance": "unbalanced",
                "skew_rule": "dirichlet",
                "skew_params": {"alpha": alpha},
            },
            N,
            np.random.default_rng(seed),
        )
        assert sum(counts) == N, "dirichlet draw did not partition N"
        return max(counts) - min(counts)

    for seed in range(5):
        concentrated = spread(0.1, seed)
        near_uniform = spread(100.0, seed)
        assert concentrated > near_uniform, (
            "alpha=0.1 should be more lopsided than alpha=100 "
            f"(seed {seed}: spread {concentrated} vs {near_uniform})"
        )


def test_dirichlet_is_stochastic_across_seeds():
    """Reproducible per seed, different between seeds.

    `00_contract` asserts the first half for every rule. The second half is
    specific to dirichlet: it is the only skew rule that draws, so it is the
    only one where two seeds are expected to disagree. `geometric` and
    `dominant_minority` are deterministic functions of their parameters.
    """

    def counts(seed):
        return list(
            resolve_label_counts(
                {
                    "num_classes": 5,
                    "balance": "unbalanced",
                    "skew_rule": "dirichlet",
                    "skew_params": {"alpha": 0.5},
                },
                N,
                np.random.default_rng(seed),
            )
        )

    assert counts(1) == counts(1)
    assert counts(1) != counts(2)


# ---------------------------------------------------------------------------
# Data-source degradation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dataset_name": "does_not_exist"},
        {"dataset_name": None},
    ],
    ids=["missing-file", "no-name"],
)
def test_byoc_returns_none_rather_than_raising(kwargs):
    """The source contract: unusable input is None (logged), never an exception.

    `run_pipeline` treats None as "skip this dataset"; a raised
    FileNotFoundError would instead abort the batch.
    """
    assert fetch_byoc_data(cluster_column="c", **kwargs) is None
