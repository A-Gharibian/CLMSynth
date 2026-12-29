"""Category 2: Edge cases and boundary conditions.

Where `01_logic` probes named suspicions in the engine's logic, this probes the
edges of its inputs and duplicates.

Runs against the engine and the BYOC loader in-process. No network, no optional
dependencies; the only filesystem use is CSV fixtures written to pytest's
`tmp_path`.
"""

import inspect
import logging
from typing import Any

import numpy as np
import pandas as pd
import pytest

from clmsynth import run_pipeline
from clmsynth.byoc_source import SOURCE, fetch_byoc_data, validate_import
from clmsynth.clm_label_engine import generate_clm_labels, resolve_label_counts
from clmsynth.labeling import build_context, generate_additional_labels
from clmsynth.spatial_placement import assign_points_in_cluster

N = 1000
CLUSTERS = np.concatenate([np.full(400, 0), np.full(300, 1), np.full(200, 2), np.full(100, 3)])
COORDS = np.random.default_rng(0).normal(size=(N, 2))


def write_byoc_csv(directory, name, frame):
    """Write a BYOC fixture and load it back through the real source adapter."""
    frame.to_csv(directory / f"{name}.csv", index=False, encoding="utf-8")
    return fetch_byoc_data(dataset_name=name, input_dir=str(directory), cluster_column="cluster")


# ---------------------------------------------------------------------------
# Null, empty, zero
# ---------------------------------------------------------------------------


def test_empty_dataset_under_random_mode_returns_an_empty_series():
    """N=0 is a legitimate input: nothing to label, so nothing comes back."""
    out = generate_clm_labels(
        np.array([], dtype=int),
        np.empty((0, 2)),
        {
            "num_classes": 2,
            "balance": "balanced",
            "matching_mode": "random",
        },
        rng=1,
    )
    assert len(out) == 0


def test_empty_dataset_under_custom_mode_rejects_the_referenced_cluster():
    """With no points there are no cluster ids, so any rule names an unknown one."""
    with pytest.raises(ValueError) as excinfo:
        generate_clm_labels(
            np.array([], dtype=int),
            np.empty((0, 2)),
            {
                "num_classes": 2,
                "balance": "balanced",
                "matching_mode": "custom",
                "assignment_matrix": [{"label": 0, "clusters": [0], "recall_target": 0.5}],
            },
            rng=1,
        )
    assert "[CLM-105]" in str(excinfo.value)


def test_empty_proportions_list_falls_through_to_the_skew_rule():
    """`proportions: []` is falsy, so it means "not given", not "all zero".

    Treating an empty list as an explicit setting would hand the allocator a
    zero-length distribution instead of consulting `skew_rule`.
    """
    counts = resolve_label_counts(
        {
            "num_classes": 3,
            "balance": "unbalanced",
            "proportions": [],
            "skew_rule": "geometric",
            "skew_params": {"ratio": 0.5},
        },
        N,
        np.random.default_rng(0),
    )
    assert list(counts) == [571, 286, 143]


def test_proportions_length_mismatch_is_rejected():
    """[CLM-121]: one entry per label, no more and no fewer.

    Before 0.6.0 a short or long list silently resized the label space, six
    proportions under `num_classes: 4` wrote labels 4 and 5 into the dataset,
    and only `proportional_to_marginal` noticed, with an uncoded numpy
    broadcasting error. This is the guard for that.
    """
    with pytest.raises(ValueError) as excinfo:
        generate_clm_labels(
            CLUSTERS,
            COORDS,
            {
                "num_classes": 4,
                "balance": "unbalanced",
                "proportions": [0.5, 0.5],
                "matching_mode": "random",
            },
            rng=1,
        )
    assert "[CLM-121]" in str(excinfo.value)


def test_empty_assignment_matrix_leaves_spillover_to_cover_everything():
    """Zero rules is not an error: nothing is claimed, so spillover places all N."""
    out = generate_clm_labels(
        CLUSTERS,
        COORDS,
        {
            "num_classes": 3,
            "balance": "balanced",
            "matching_mode": "custom",
            "assignment_matrix": [],
            "spillover_rule": "proportional_to_marginal",
        },
        rng=1,
    ).to_numpy()
    assert len(out) == N
    assert out.min() >= 0


def test_labels_only_dataset_has_no_features_and_still_labels(tmp_path):
    """Zero feature columns is a legitimate dataset, not a broken one.

    The engine has always accepted a labels-only run, cluster ids with no
    feature space, because recall, proportions, allocation and spillover are
    pure counting. Until the `labels_only` fabricator preset existed, no config
    could produce one, so the capability was reachable only from Python.

    The complementary half, that requesting spatial placement over this dataset
    raises [CLM-125], is the catalog's `CLM-125` fixture.
    """
    csv_dir, png_dir, txt_dir = tmp_path / "csv", tmp_path / "png", tmp_path / "txt"
    for d in (csv_dir, png_dir, txt_dir):
        d.mkdir()

    n_ok = run_pipeline(
        "fabricated_data",
        {
            "global_settings": {"data_source": "fabricated_data", "output_dir": str(tmp_path)},
            "fabricated_data_suite": {
                "batteries": ["fabricated"],
                "datasets": ["labels_only_4class"],
                "seed": 42,
            },
            "label_generation": {
                "n_labels": 1,
                "source_labeling": "labels0",
                "noise": 0.1,
                "seed": 42,
                "clm_label": {
                    "num_classes": 4,
                    "balance": "balanced",
                    "matching_mode": "custom",
                    "assignment_matrix": [
                        {"label": i, "clusters": [i], "recall_target": 0.5} for i in range(4)
                    ],
                    "split_rule": "equal",
                    "spillover_rule": "proportional_to_marginal",
                },
            },
        },
        csv_dir,
        png_dir,
        txt_dir,
    )

    assert n_ok == 1
    written = pd.read_csv(csv_dir / "fabricated_data-fabricated-labels_only_4class.csv")
    assert list(written.columns) == ["Cluster_0", "Label_0"], (
        "a labels-only dataset should carry clusters and labels and nothing else"
    )
    assert len(written) == 800
    assert not list(png_dir.glob("*.png")), "fewer than 2 features: plots must be skipped"


@pytest.mark.parametrize(
    "scope,value",
    [("pair", 0.6), ("pair", -0.5), ("global", 0.6)],
    ids=["pair-inside", "pair-clamped", "global"],
)
def test_the_reachable_pair_range_is_reported_under_scope_pair(
    scope, value, tmp_path, caplog, no_plots
):
    """Under target_metric scope 'pair' the reachable pair MCC is known before the
    label is built: [phi_min, 1], from N and the single_match cluster's size.

    It was computed and discarded, and reported only by [CLM-307] when a target
    fell outside it. It is now logged and written to the summary txt on every
    pair run, whether the target lies inside the range or is clamped to it. The
    global scope has no such range, and the plot's info box shows none.
    baseline_4class: N = 800 and cluster 0 holds 200, so
    phi_min = sqrt(600 / (200 * 799)) = 0.0613.
    """
    clm = {
        "num_classes": 4,
        "balance": "balanced",
        "matching_mode": "single",
        "single_match": {"cluster": 0, "label": 0},
        "target_metric": {"type": "mcc", "value": value, "scope": scope},
    }
    csv_dir, png_dir, txt_dir = tmp_path / "csv", tmp_path / "png", tmp_path / "txt"
    for d in (csv_dir, png_dir, txt_dir):
        d.mkdir()
    with caplog.at_level(logging.INFO, logger="clmsynth"):
        n_ok = run_pipeline(
            "fabricated_data",
            {
                "global_settings": {"data_source": "fabricated_data", "output_dir": str(tmp_path)},
                "fabricated_data_suite": {
                    "batteries": ["fabricated"],
                    "datasets": ["baseline_4class"],
                    "seed": 42,
                },
                "label_generation": {
                    "n_labels": 1,
                    "source_labeling": "labels0",
                    "seed": 42,
                    "clm_label": clm,
                },
            },
            csv_dir,
            png_dir,
            txt_dir,
        )
    assert n_ok == 1

    summary = (txt_dir / "fabricated_data-fabricated-baseline_4class.txt").read_text(
        encoding="utf-8"
    )
    line = "cluster 0, label 0: [0.0613, 1.0000]   (N = 800, cluster size = 200)"
    logged = "reachable pair mcc for cluster 0, label 0 is [0.0613, 1.0000]"
    if scope == "pair":
        assert "Reachable pair MCC" in summary and line in summary, summary
        assert logged in caplog.text, caplog.text
        assert ("[CLM-307]" in caplog.text) == (value < 0), caplog.text
    else:
        assert "Reachable pair MCC" not in summary, summary
        assert "reachable pair mcc" not in caplog.text, caplog.text


THREE_LABELS = {
    "num_classes": 3,
    "balance": "unbalanced",
    "proportions": [0.34, 0.33, 0.33],
    "matching_mode": "custom",
    "assignment_matrix": [{"label": i, "clusters": [i]} for i in range(3)],
}


@pytest.mark.parametrize(
    "clm,present,absent",
    [
        (
            {**THREE_LABELS, "target_metric": {"type": "mcc", "value": 0.99}},
            [
                "    target_metric = mcc 0.99 requested, 0.6948 achieved (scope global)",
                "    highest found = 0.6948 (alpha 0.7314)",
                "    size ceiling  = 0.7071 (no labeling with these label counts scores higher)",
                "      row 0: clusters [0] -> label 0, alpha 0.7375: 200 points (asks 200.6)",
            ],
            [],
        ),
        (
            {**THREE_LABELS, "target_metric": {"type": "ari", "value": 0.99}},
            [("    size bound    = 0.7993 (no labeling with these label counts scores higher; "
              "not always reached)")],
            ["size ceiling"],
        ),
        (
            {**THREE_LABELS, "spillover_rule": "uniform",
             "target_metric": {"type": "mcc", "value": 0.99}},
            ["    highest found = ", "    size ceiling  = none: the label counts can move"],
            [],
        ),
        (
            {"num_classes": 4, "balance": "balanced", "matching_mode": "single",
             "single_match": {"cluster": 0, "label": 0},
             "target_metric": {"type": "mcc", "value": 0.6, "scope": "pair"}},
            # 86 points of label 0 in cluster 0: the closed form, rounded to a count.
            ["    target_metric = mcc 0.6 requested, 0.6011 achieved (scope pair)"],
            ["highest found", "size ceiling"],
        ),
        (
            {"num_classes": 4, "balance": "balanced", "matching_mode": "perfect"},
            [],
            ["target_metric =", "highest found", "size ceiling", "placed:"],
        ),
        (
            {"num_classes": 4, "balance": "unbalanced",
             "proportions": [0.25125, 0.25, 0.25, 0.24875], "matching_mode": "custom",
             "assignment_matrix": [{"clusters": [0], "label": 0, "recall_target": 0.4},
                                   {"clusters": [1], "label": 0, "recall_target": 0.4}],
             "competing_noise": [{"cluster": 2, "label": 0, "share": 0.5, "favors": "random"},
                                 {"cluster": 3, "label": 1, "share": 0.1, "favors": "random"}]},
            [("    assignment_matrix placed:\n"
              "      row 0: clusters [0] -> label 0, recall_target 0.4: 81 points (asks 80.4)\n"
              "      row 1: clusters [1] -> label 0, recall_target 0.4: 80 points (asks 80.4)\n"
              "    competing_noise placed:\n"
              "      entry 0: cluster 2 -> label 0, share 0.5: 40 points (asks 100)\n"
              "      entry 1: cluster 3 -> label 1, share 0.1: 20 points (asks 20)\n")],
            ["target_metric ="],
        ),
    ],
    ids=["global-mcc", "global-ari", "counts-can-move", "pair", "no-target", "placed"],
)
def test_the_report_is_written_to_the_summary(clm, present, absent, tmp_path, no_plots):
    """The summary txt lists, below each label's counts, what the engine
    reported: the points each assignment_matrix row and competing_noise entry
    asks for and places, and under target_metric the request and the delivered
    value, and under scope 'global' the highest value the search found and the
    size ceiling of the label counts (a bound for ari, none when the counts can
    move). baseline_4class is four clusters of 200, so three labels of
    272/264/264 have the ceiling 0.7071, and row 0 asks 0.7375 x 272 = 200.6
    points at the solved level, the last one that fits cluster 0's 200 points. A label made without a target lists no target lines,
    and 'perfect' has no rows to list. Two rows of 0.4 of a 201-point label ask
    80.4 + 80.4 and take 81 + 80; entry 0 asks half of cluster 2's 200 points
    but label 0 has 40 left ([CLM-305]).
    """
    csv_dir, png_dir, txt_dir = tmp_path / "csv", tmp_path / "png", tmp_path / "txt"
    for d in (csv_dir, png_dir, txt_dir):
        d.mkdir()
    n_ok = run_pipeline(
        "fabricated_data",
        {
            "global_settings": {"data_source": "fabricated_data", "output_dir": str(tmp_path)},
            "fabricated_data_suite": {
                "batteries": ["fabricated"],
                "datasets": ["baseline_4class"],
                "seed": 42,
            },
            "label_generation": {"n_labels": 1, "source_labeling": "labels0", "seed": 42,
                                 "clm_label": clm},
        },
        csv_dir,
        png_dir,
        txt_dir,
    )
    assert n_ok == 1
    summary = (txt_dir / "fabricated_data-fabricated-baseline_4class.txt").read_text(
        encoding="utf-8"
    )
    for text in present:
        assert text in summary, summary
    for text in absent:
        assert text not in summary, summary


def test_single_point_dataset():
    """N=1, M=K=1: the smallest well-formed input the engine can be given."""
    out = generate_clm_labels(
        np.array([0]),
        np.array([[0.0, 0.0]]),
        {"num_classes": 1, "matching_mode": "perfect"},
        rng=1,
    )
    assert list(out.to_numpy()) == [0]


# ---------------------------------------------------------------------------
# Extreme ranges
# ---------------------------------------------------------------------------


def test_large_dataset_preserves_the_invariant():
    """N=80,000 with centroid weighting.

    Stresses weighted sampling without replacement and largest-remainder
    rounding at a scale where an O(N^2) mistake or a rounding drift would show.
    Runs in well under a second, so it is not a slow test despite the size.
    """
    big_n = 80_000
    sizes = [big_n // 5] * 4 + [big_n - 4 * (big_n // 5)]
    labels = np.concatenate([np.full(s, k) for k, s in enumerate(sizes)])
    coords = np.random.default_rng(7).normal(size=(big_n, 2))

    out = generate_clm_labels(
        labels,
        coords,
        {
            "num_classes": 5,
            "balance": "balanced",
            "matching_mode": "custom",
            "assignment_matrix": [
                {"label": i, "clusters": [i], "recall_target": 0.7} for i in range(5)
            ],
            "split_rule": "proportional_to_size",
            "spillover_rule": "proportional_to_marginal",
            "centroid_dependence": {
                "enabled": True,
                "profile": "exponential",
                "favors": "core",
                "steepness": 4.0,
            },
        },
        rng=1,
    ).to_numpy()

    assert len(out) == big_n
    assert out.min() >= 0 and out.max() < 5


def test_float_rounding_in_proportions_is_tolerated():
    """[1/3, 1/3, 1/3] sums to 0.9999999999999999 in binary float.

    A naive `sum(p) != 1.0` check rejects the most natural way to write an even
    three-way split, so the sum test has to carry a tolerance. The counts still
    partition the points where the tolerance amounts to whole points.
    """
    for proportions, n in (
        ([1 / 3, 1 / 3, 1 / 3], N),
        ([0.5000005, 0.5], 4_000_000),
        ([0.5000005, 0.5, 0.0], 4_000_000),
        ([0.4999999, 0.25, 0.25], 100_000_000),
    ):
        counts = resolve_label_counts(
            {
                "num_classes": len(proportions),
                "balance": "unbalanced",
                "proportions": proportions,
            },
            n,
            np.random.default_rng(0),
        )
        assert sum(counts) == n, (proportions, n, list(counts))


@pytest.mark.parametrize(
    "cfg",
    [
        {"proportions": [0.7, 0.3]},
        {"skew_rule": "dominant_minority", "skew_params": {"dominant_share": 0.7}},
    ],
)
def test_a_tie_between_written_values_goes_to_the_earlier_label(cfg):
    """0.7 and 0.3 of 1435 points are 1004.5 and 430.5 as written; in floats 0.3's
    share came out larger. The tie goes to the earlier label."""
    counts = resolve_label_counts(
        {"num_classes": 2, "balance": "unbalanced", **cfg}, 1435, np.random.default_rng(0)
    )
    assert counts.tolist() == [1005, 430]


def test_proportions_that_are_clearly_wrong_are_still_rejected():
    """The other side of the tolerance above: 1.5 is not a rounding artifact."""
    with pytest.raises(ValueError) as excinfo:
        resolve_label_counts(
            {
                "num_classes": 3,
                "balance": "unbalanced",
                "proportions": [0.5, 0.5, 0.5],
            },
            N,
            np.random.default_rng(0),
        )
    assert "[CLM-106]" in str(excinfo.value)


@pytest.mark.parametrize(
    "skew_rule,params,note",
    [
        ("dirichlet", {"alpha": 1e-4}, "near-degenerate draw, almost all mass on one label"),
    ],
    ids=["dirichlet-tiny-alpha"],
)
def test_degenerate_skew_parameters_still_partition_n(skew_rule, params, note):
    """Extreme skew settings must still produce counts summing to exactly N.

    Each of these drives the distribution to a corner where one label takes
    everything; the largest-remainder split still has to account for every row.
    """
    counts = resolve_label_counts(
        {
            "num_classes": 4 if skew_rule != "dirichlet" else 5,
            "balance": "unbalanced",
            "skew_rule": skew_rule,
            "skew_params": params,
        },
        N,
        np.random.default_rng(0),
    )
    assert sum(counts) == N, note


def _skew_cfg(skew_rule, params, num_classes=4):
    """A config whose ONLY interesting property is its skew parameters.

    `random` mode reaches `resolve_label_counts` and returns immediately, so an
    allocation that happens to be infeasible cannot be mistaken for the rejection
    under test.
    """
    return {
        "num_classes": num_classes,
        "balance": "unbalanced",
        "skew_rule": skew_rule,
        "skew_params": params,
        "matching_mode": "random",
    }


@pytest.mark.parametrize(
    "num_classes,skew_rule,params,was",
    [
        (4, "geometric", {"ratio": -0.5}, "returned [1600, -800, 400, -200]"),
        (
            4,
            "dominant_minority",
            {"dominant_index": 0, "dominant_share": 1.5},
            "returned [1500, -166, -167, -167]",
        ),
        (
            4,
            "dominant_minority",
            {"dominant_index": 0, "dominant_share": -1},
            "returned [-1000, 667, 667, 666]",
        ),
        (4, "dominant_minority", {"dominant_index": 99, "dominant_share": 0.5}, "IndexError"),
        (4, "dominant_minority", {"dominant_index": -1, "dominant_share": 0.5},
         "accepted, where the lower bound is not checked"),
        (1, "dominant_minority", {"dominant_index": 0, "dominant_share": 0.9}, "ZeroDivisionError"),
        (4, "dirichlet", {"alpha": 0.0}, "ZeroDivisionError"),
        (4, "dirichlet", {"alpha": -1}, "numpy's bare ValueError: alpha < 0"),
        (4, "dirichlet", {"alpha": 1e308}, "ZeroDivisionError: the draws' sum overflowed"),
        (4, "geometric", [0.5], "AttributeError, .get() on a list"),
    ],
    ids=[
        "ratio-negative",
        "share-above-1",
        "share-below-0",
        "index-past-end",
        "index-negative",
        "one-class",
        "alpha-zero",
        "alpha-negative",
        "alpha-overflows",
        "params-not-a-mapping",
    ],
)
def test_out_of_range_skew_params_are_coded(num_classes, skew_rule, params, was):
    """[CLM-131]: every way `skew_params` could go wrong now says so.

    The first three are the ones that matter. They did not crash, they
    **returned**. The counts still summed to N, so largest-remainder rounding was
    satisfied and a negative label count flowed into allocation with nothing
    downstream objecting. The rest crashed, but uncoded.
    """
    with pytest.raises(ValueError) as excinfo:
        generate_clm_labels(CLUSTERS, COORDS, _skew_cfg(skew_rule, params, num_classes), rng=1)
    assert getattr(excinfo.value, "code", None) == 131, (
        f"expected [CLM-131] where the engine previously gave: {was}"
    )


@pytest.mark.parametrize(
    "skew_rule,params",
    [
        ("geometric", {"ratio": 0.0}),
        ("dominant_minority", {"dominant_index": 0, "dominant_share": 1.0}),
        ("dominant_minority", {"dominant_index": 3, "dominant_share": 0.0}),
        ("dirichlet", {"alpha": 1e-300}),
        ("dirichlet", {"alpha": 4e307}),
    ],
    ids=["ratio-0", "share-1", "share-0", "alpha-denormal", "alpha-huge"],
)
def test_legal_extremes_are_not_swept_up_by_the_guard(skew_rule, params):
    """The boundaries themselves stay valid.

    `[CLM-131]` rejects `ratio < 0`, not `<= 0`, and `alpha <= 0`, not `< 1`.
    A guard that over-reaches here would break the degenerate-but-legal
    configurations asserted directly above. Through a full labelling call too, whose
    entry guard is the one a run meets.
    """
    counts = resolve_label_counts(_skew_cfg(skew_rule, params), N, np.random.default_rng(0))
    assert sum(counts) == N
    assert min(counts) >= 0, f"negative count survived: {list(counts)}"
    labels = generate_clm_labels(CLUSTERS, COORDS, _skew_cfg(skew_rule, params), rng=1)
    assert len(labels) == N


def test_unreachable_tolerance_reports_non_convergence(caplog):
    """`tolerance: 0.0` cannot be met, so the solver must give up and say so.

    The failure mode being guarded is a solver that either loops forever or
    quietly reports success. It does neither: it exhausts `max_iter` and emits
    [CLM-306] with its best effort. Previously asserted as `elapsed < 10`,
    which passed with a hundredfold margin and told you nothing.
    """
    with caplog.at_level(logging.DEBUG, logger="clmsynth"):
        generate_clm_labels(
            CLUSTERS,
            COORDS,
            {
                "num_classes": 4,
                "balance": "unbalanced",
                "proportions": [0.4, 0.3, 0.2, 0.1],
                "matching_mode": "custom",
                "assignment_matrix": [
                    {"label": i, "clusters": [i], "recall_target": 0.5} for i in range(4)
                ],
                "split_rule": "proportional_to_size",
                "spillover_rule": "proportional_to_marginal",
                "target_metric": {
                    "type": "mcc",
                    "value": 0.55555,
                    "tolerance": 0.0,
                    "max_iter": 15,
                },
            },
            rng=1,
        )
    assert any(getattr(r, "clm_code", None) == 306 and r.levelno == logging.WARNING
               for r in caplog.records)


# ---------------------------------------------------------------------------
# Duplicates and collisions
# ---------------------------------------------------------------------------


def test_byoc_duplicate_rows_are_not_silently_deduplicated(tmp_path):
    """Identical rows are more points, not a data error to be cleaned up.

    Deduplicating would change the cluster sizes the CLM maths is built on.
    """
    result = write_byoc_csv(
        tmp_path,
        "dup_rows",
        pd.DataFrame(
            {
                "f1": [1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
                "f2": [1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
                "cluster": [0, 0, 0, 1, 1, 1],
            }
        ),
    )
    assert result is not None
    assert len(result) == 6


@pytest.mark.parametrize("start", ["", "\ufeff", "\n"], ids=["plain", "a-BOM", "a-blank-line"])
def test_byoc_duplicate_column_names_are_rejected(tmp_path, caplog, start):
    """pandas renames the second `f1` to `f1.1`, so the column you meant is ambiguous.

    Previously this only had to load without tripping. Since the import
    requirements landed it is a rejection: silently working with `f1.1` means
    the geometry is built from a column the user never named, and which of the
    two originals it holds depends on their order in the file. A BOM or a blank
    line before the header, both of which pandas skips, does not hide the repeat.
    """
    (tmp_path / "dup_cols.csv").write_text(
        f"{start}f1,f1,cluster\n1.0,2.0,0\n3.0,4.0,1\n5.0,6.0,0\n7.0,8.0,0\n9.0,1.0,1\n2.0,3.0,1\n",
        encoding="utf-8",
    )
    with caplog.at_level(logging.ERROR, logger="clmsynth"):
        result = fetch_byoc_data(
            dataset_name="dup_cols", input_dir=str(tmp_path), cluster_column="cluster"
        )
    assert result is None
    assert "duplicate column name(s)" in caplog.text


# ---------------------------------------------------------------------------
# Encoding and formatting
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("start", "step"), [(0, 1), (5, 3)], ids=["default-index", "offset-index"])
def test_byoc_refuses_a_first_data_record_wider_than_the_header(tmp_path, caplog, start, step):
    rows = "".join(f"{start + i * step},{i + 10},{i // 3},{1 - i // 3}\n" for i in range(6))
    (tmp_path / "wide.csv").write_text(f"f1,f2,cluster\n \t\n{rows}", encoding="utf-8")

    result = fetch_byoc_data(
        dataset_name="wide", input_dir=str(tmp_path), cluster_column="cluster"
    )
    assert result is None
    assert "more fields than" in caplog.text
    assert SOURCE.cluster_ids is not None
    assert SOURCE.cluster_ids(
        "local", "wide", input_dir=str(tmp_path), cluster_column="cluster"
    ) is None


def test_byoc_refuses_overwide_first_data_record_with_embedded_bom(tmp_path, caplog):
    # A BOM here is part of a data field. Treating it as a file prefix would
    # make the first two fields look like one quoted field to the width check.
    rows = '\ufeff"a,b",10,0\n' + "".join(f"word,site,{10 + i},{i // 3}\n" for i in range(1, 6))
    (tmp_path / "embedded_bom.csv").write_text(f"tag,f1,cluster\n{rows}", encoding="utf-8")

    result = fetch_byoc_data(
        dataset_name="embedded_bom", input_dir=str(tmp_path), cluster_column="cluster",
        tag_columns=["tag"],
    )
    assert result is None
    assert "more fields than" in caplog.text
    assert SOURCE.cluster_ids is not None
    assert SOURCE.cluster_ids(
        "local", "embedded_bom", input_dir=str(tmp_path), cluster_column="cluster"
    ) is None


@pytest.mark.parametrize("tag", ["north,\n \nwest", "x" * 131_073], ids=["multiline-tag", "long-tag"])
def test_byoc_skips_blank_lines_outside_quoted_records(tmp_path, tag):
    feature = "f1,\n \ncoordinate"
    rows = f'1,"{tag}",0\n2,south,0\n3,south,0\n4,south,1\n5,south,1\n6,south,1\n'
    (tmp_path / "blank_lines.csv").write_text(
        f'\ufeff   \n\t\n"{feature}",tag,cluster\n \t\n{rows}', encoding="utf-8", newline=""
    )

    result = fetch_byoc_data(
        dataset_name="blank_lines", input_dir=str(tmp_path), cluster_column="cluster",
        tag_columns=["tag"],
    )
    assert result is not None
    assert result[feature].tolist() == [1, 2, 3, 4, 5, 6]
    assert result["GroundTruth_labels0"].tolist() == [0, 0, 0, 1, 1, 1]
    assert build_context("byoc", "local", "blank_lines", result).to_dataframe()["tag"].iat[0] == tag
    assert SOURCE.cluster_ids is not None
    assert SOURCE.cluster_ids(
        "local", "blank_lines", input_dir=str(tmp_path), cluster_column="cluster"
    ) == [0, 1]


@pytest.mark.parametrize(
    ("header", "row", "cluster_column", "unnamed"),
    [('"   "', "0", "   ", [1]), (",,", "1,2,0", "Unnamed: 2", [1, 2, 3])],
    ids=["quoted-whitespace", "delimiters-only"],
)
def test_byoc_checks_unnamed_header_cells_in_nonblank_records(
    tmp_path, caplog, header, row, cluster_column, unnamed
):
    (tmp_path / "unnamed.csv").write_text(f"{header}\n{row}\n", encoding="utf-8")

    result = fetch_byoc_data(
        dataset_name="unnamed", input_dir=str(tmp_path), cluster_column=cluster_column
    )
    assert result is None
    assert f"header cell(s) {unnamed} have no name" in caplog.text


@pytest.mark.parametrize(
    "frame,expect",
    [
        (
            pd.DataFrame(
                {"f1": [1.0] * 6, "cluster": [0] * 3 + [1] * 3, "Cohort_Class": [0] * 6}
            ),
            "reserved",
        ),
        (
            pd.DataFrame(
                {"f1": [1.0] * 6, "cluster": [0] * 3 + [1] * 3, "GroundTruth_labels0": [0] * 6}
            ),
            "reserved",
        ),
        (
            pd.DataFrame({"f1": [1.0] * 6, "cluster": [0] * 3 + [1] * 3, "Label_0": [0] * 6}),
            "reserved",
        ),
        (pd.DataFrame({"f1": [1.0] * 6, "cluster": [0] * 5 + [1]}), "fewer than 3"),
        (pd.DataFrame({"f1": [1.0] * 6, "cluster": [0] * 6}), "distinct value"),
        (
            pd.DataFrame({"f1": [1.0] * 6, "cluster": [0, 0, 0, 1, 1, None]}),
            "[CLM-133]",
        ),
        (
            pd.DataFrame({"f1": [1.0, 1.0, 1.0, 2.0, 2.0, None], "cluster": [0] * 3 + [1] * 3}),
            "missing value",
        ),
        (
            pd.DataFrame({"f1": [1.0, 1.0, float("inf"), 2.0, 2.0, float("-inf")],
                          "cluster": [0] * 3 + [1] * 3}),
            "infinite value",
        ),
        (
            pd.DataFrame({"": range(6), "f1": [1.0] * 6, "cluster": [0] * 3 + [1] * 3}),
            "header cell(s) [1] have no name",
        ),
        (
            pd.DataFrame({"f1": ["a", "b", "c", "d", "e", "f"], "cluster": [0] * 3 + [1] * 3}),
            "non-numeric",
        ),
        (
            pd.DataFrame({"f1": [1.0] * 6, "cluster": ["A"] * 3 + ["B"] * 3}),
            "are not integers, such as 'A'",
        ),
        (
            pd.DataFrame({"f1": [1.0] * 6, "cluster": [1.0] * 3 + [2.0] * 3}),
            "are not integers, such as 1.0",
        ),
    ],
    ids=[
        "reserved-cohort",
        "reserved-groundtruth",
        "reserved-label",
        "undersized-cluster",
        "single-cluster",
        "nan-cluster",
        "nan-feature",
        "inf-feature",
        "unnamed-column",
        "non-numeric-feature",
        "string-cluster-ids",
        "float-cluster-ids",
    ],
)
def test_byoc_import_requirements_are_enforced(tmp_path, caplog, frame, expect):
    """BYOC is an import path, so a file that is not a usable clustering is refused.

    Deliberately not `[CLM-###]` diagnostics: those describe the cluster-label
    matching model, while these describe whether the file is a clustering at
    all. The list is expected to grow, and the manual carries the same one. One
    exception: a missing cluster id is `[CLM-133]`, the code the engine gives the
    same ids through the Python API.
    """
    with caplog.at_level(logging.ERROR, logger="clmsynth"):
        result = write_byoc_csv(tmp_path, "bad_import", frame)
    assert result is None, f"expected rejection for: {expect}"
    assert expect in caplog.text, f"rejection did not mention {expect!r}:\n{caplog.text}"


@pytest.mark.parametrize(
    "tags,expect",
    [
        (["typo"], "not in the file"),
        (["cluster"], "cannot be both"),
    ],
    ids=["absent-tag", "cluster-as-tag"],
)
def test_byoc_tag_columns_are_refused_when_they_make_no_sense(tmp_path, caplog, tags, expect):
    """A tag that is not there is a typo, and the cluster column cannot be one."""
    frame = pd.DataFrame(
        {"f1": np.linspace(0, 1, 6), "site": list("aabbcc"), "cluster": [0] * 3 + [1] * 3}
    )
    frame.to_csv(tmp_path / "tagged.csv", index=False)
    with caplog.at_level(logging.ERROR, logger="clmsynth"):
        result = fetch_byoc_data(
            dataset_name="tagged",
            input_dir=str(tmp_path),
            cluster_column="cluster",
            tag_columns=tags,
        )
    assert result is None
    assert expect in caplog.text


def test_byoc_tag_columns_ride_along_outside_the_geometry(tmp_path):
    """A declared tag leaves the feature set and reaches the CSV unchanged."""
    site = ["north", "north", "north", "south", "south", "south"]
    frame = pd.DataFrame(
        {
            "f1": np.linspace(0, 1, 6),
            "f2": np.linspace(1, 0, 6),
            "site": site,
            "cluster": [0] * 3 + [1] * 3,
        }
    )
    frame.to_csv(tmp_path / "tagged.csv", index=False)

    # Undeclared, the same string column refuses the whole file.
    assert (
        fetch_byoc_data(dataset_name="tagged", input_dir=str(tmp_path), cluster_column="cluster")
        is None
    )

    result = fetch_byoc_data(
        dataset_name="tagged",
        input_dir=str(tmp_path),
        cluster_column="cluster",
        tag_columns=["site"],
    )
    assert result is not None
    ctx = build_context("byoc", "local", "tagged", result)
    assert list(ctx.features.columns) == ["f1", "f2"], "a tag entered the geometry"
    out = build_context("byoc", "local", "tagged", result).to_dataframe()
    assert out["site"].tolist() == site, "the carried column was not left alone"


def test_byoc_standardize_leaves_a_tag_alone(tmp_path):
    """Min-max rescaling is a feature operation; a passenger is not rescaled, and
    is carried as the text the file holds."""
    outcome = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    frame = pd.DataFrame(
        {"f1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "outcome": outcome, "cluster": [0] * 3 + [1] * 3}
    )
    frame.to_csv(tmp_path / "scaled.csv", index=False)
    result = fetch_byoc_data(
        dataset_name="scaled",
        input_dir=str(tmp_path),
        cluster_column="cluster",
        tag_columns=["outcome"],
        standardize=True,
    )
    assert result is not None
    out = build_context("byoc", "local", "scaled", result).to_dataframe()
    assert out["f1"].min() == 0.0 and out["f1"].max() == 1.0
    assert out["outcome"].tolist() == [str(value) for value in outcome]


@pytest.mark.parametrize("values", [("007", "010"), ("NA", "x"), ("1.50", "2")],
                         ids=["leading-zeros", "the-text-NA", "trailing-zero"])
def test_byoc_tag_values_are_carried_as_written(tmp_path, values):
    """A tag is copied to the output unchanged, an identifier among them. Read with
    the features, it went through type inference: 007 became 7, the text NA a blank."""
    rows = "".join(f"{i / 10},{values[i % 2]},{i % 2}\n" for i in range(6))
    (tmp_path / "tagged.csv").write_text(f"f1,tag,cluster\n{rows}", encoding="utf-8")
    result = fetch_byoc_data(
        dataset_name="tagged", input_dir=str(tmp_path), cluster_column="cluster",
        tag_columns=["tag"],
    )
    assert result is not None
    out = build_context("byoc", "local", "tagged", result).to_dataframe()
    assert out["tag"].tolist() == [values[i % 2] for i in range(6)]


def test_a_frame_with_numbered_columns_builds_a_context():
    """pd.DataFrame(X) names its columns 0, 1, ...: a name that is not text carries
    no prefix, so it is a feature."""
    frame = pd.DataFrame(np.arange(12.0).reshape(6, 2))
    frame["GroundTruth_labels0"] = [0] * 3 + [1] * 3
    ctx = build_context("unit", "battery", "dataset", frame)
    assert ctx.features.shape == (6, 2)
    assert list(ctx.ground_truths) == ["labels0"]


def test_byoc_boolean_column_is_a_feature_not_a_dropped_column(tmp_path):
    """bool passes the numeric requirement, so it must also survive as geometry.

    validate_import and the feature split used to disagree on exactly this dtype.
    """
    frame = pd.DataFrame(
        {
            "f1": np.linspace(0, 1, 6),
            "flagged": [True, False, True, False, True, False],
            "cluster": [0] * 3 + [1] * 3,
        }
    )
    frame.to_csv(tmp_path / "boolean.csv", index=False)
    result = fetch_byoc_data(
        dataset_name="boolean", input_dir=str(tmp_path), cluster_column="cluster"
    )
    assert result is not None
    assert "flagged" in result.columns, "a validated column was dropped anyway"
    assert result["flagged"].tolist() == [1, 0, 1, 0, 1, 0]


def test_byoc_import_reports_every_problem_at_once(tmp_path, caplog):
    """One pass names everything wrong, rather than one problem per attempt."""
    with caplog.at_level(logging.ERROR, logger="clmsynth"):
        result = write_byoc_csv(
            tmp_path,
            "many_problems",
            pd.DataFrame(
                {
                    "f1": ["a", "b", "c", "d"],
                    "cluster": [0, 0, 0, 1],
                    "Cohort_Class": [0, 1, 2, 3],
                }
            ),
        )
    assert result is None
    for expect in ("reserved", "fewer than 3", "non-numeric"):
        assert expect in caplog.text, f"missing {expect!r} from:\n{caplog.text}"


def test_byoc_accepts_a_well_formed_import(tmp_path):
    """The complement: nothing above fires on a file that meets every requirement."""
    result = write_byoc_csv(
        tmp_path,
        "clean",
        pd.DataFrame(
            {
                "f1": np.linspace(0, 1, 9),
                "f2": np.linspace(1, 0, 9),
                "cluster": [0] * 3 + [1] * 3 + [2] * 3,
            }
        ),
    )
    assert result is not None
    assert len(result) == 9


def _six_rows(cluster_column="cluster"):
    return pd.DataFrame({"f1": np.linspace(0, 1, 6), "f2": np.linspace(1, 0, 6),
                         cluster_column: [0] * 3 + [1] * 3})


def test_byoc_cluster_column_s_name_is_free(tmp_path):
    """A reserved name is refused for a feature, not for the cluster column, which
    never reaches the output under its own name. Cluster_0 is what a CLMSynth
    output calls it, so an output can be read back in."""
    _six_rows("Cluster_0").to_csv(tmp_path / "data.csv", index=False)
    result = fetch_byoc_data(dataset_name="data", input_dir=str(tmp_path),
                             cluster_column="Cluster_0")
    assert result is not None
    assert result["GroundTruth_labels0"].nunique() == 2


def test_byoc_stem_0_is_a_dataset(tmp_path):
    """`datasets: [0]` names 0.csv: the number 0 read as "no CSV given"."""
    _six_rows().to_csv(tmp_path / "0.csv", index=False)
    assert fetch_byoc_data(dataset_name=0, input_dir=str(tmp_path),  # type: ignore[arg-type]
                           cluster_column="cluster") is not None


@pytest.mark.parametrize(("key", "value"), [("standardize", "false"), ("tag_columns", 5)])
def test_byoc_setting_of_the_wrong_type_is_refused(tmp_path, key, value):
    """[CLM-141], which stops the run. A quoted "false" is truthy and rescaled the
    features; a number for tag_columns skipped each dataset with "'int' object is
    not iterable"."""
    _six_rows().to_csv(tmp_path / "data.csv", index=False)
    with pytest.raises(ValueError) as excinfo:
        fetch_byoc_data(dataset_name="data", input_dir=str(tmp_path), cluster_column="cluster",
                        **{key: value})
    assert getattr(excinfo.value, "code", None) == 141
    assert f"byoc_suite.{key}" in str(excinfo.value)


def test_validate_import_reports_a_cluster_column_the_frame_lacks():
    """It returns every reason a frame is not a usable import, and a frame without
    the cluster column gave none: only the fetcher checked that."""
    frame = _six_rows("c")
    problems = validate_import(frame, list(frame.columns), "cluster")
    assert any("cluster column 'cluster'" in problem for problem in problems)


def test_only_the_prefix_of_a_ground_truth_comes_off():
    """Two columns landed on one key, and a ground truth was lost without a word,
    when every occurrence of the prefix was stripped."""
    frame = _six_rows("GroundTruth_a")
    frame["GroundTruth_GroundTruth_a"] = [1] * 3 + [0] * 3
    ctx = build_context("unit", "battery", "dataset", frame)
    assert set(ctx.ground_truths) == {"a", "GroundTruth_a"}


def test_emoji_feature_column_name_loads(tmp_path):
    """Feature names are carried through to the output CSV and plot axes verbatim."""
    result = write_byoc_csv(
        tmp_path,
        "emoji_columns",
        pd.DataFrame(
            {
                "\U0001f4c8_feature": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                "cluster": [0, 0, 0, 1, 1, 1],
            }
        ),
    )
    assert result is not None
    assert "\U0001f4c8_feature" in result.columns


def test_config_value_with_trailing_space_is_rejected():
    """
    A trailing space in `matching_mode: "custom "` makes the value invalid.

    Config values are matched exactly. Trimming them would be leniency that
    hides the mistake, and the same leniency would have to be decided for
    every other enumerated value in the schema.
    """
    with pytest.raises(ValueError) as excinfo:
        generate_clm_labels(
            CLUSTERS,
            COORDS,
            {
                "num_classes": 4,
                "matching_mode": "custom ",
            },
            rng=1,
        )
    assert "[CLM-101]" in str(excinfo.value)


# ---------------------------------------------------------------------------
# Unusable dataset input ([CLM-133]) and a valueless assignment_matrix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cluster_labels,coords,problem",
    [
        (np.concatenate([CLUSTERS[:980].astype(float), np.full(20, np.nan)]), COORDS, "missing"),
        (np.concatenate([CLUSTERS[:980].astype(float), np.full(20, np.inf)]), COORDS, "infinite"),
        ([0] * 500 + ["0"] * 500, COORDS, "500 of the 1000 cluster ids are not integers, such as '0'"),
        (CLUSTERS.astype(str), COORDS, "are not integers, such as '0'"),
        (CLUSTERS.astype(float), COORDS, "are not integers, such as 0.0"),
        ([*CLUSTERS[:999].tolist(), True], COORDS, "1 of the 1000 cluster ids are not integers"),
        (CLUSTERS, COORDS[:900], "coords has 900 rows"),
        (CLUSTERS[:, None], COORDS, "cluster_labels must be 1-D, got shape (1000, 1)"),
        (np.column_stack([CLUSTERS, CLUSTERS]), COORDS, "cluster_labels must be 1-D"),
        ([0, [1, 2], 1], None, "cluster_labels must be 1-D"),
        (CLUSTERS, np.float64(1.0), "coords has no rows"),
    ],
    ids=["nan-ids", "inf-ids", "mixed-list", "string-ids", "float-ids", "bool-in-list",
         "short-coords", "ids-in-one-column", "ids-in-two-columns", "ragged-ids", "scalar-coords"],
)
@pytest.mark.parametrize("mode", ["random", "custom"])
def test_unusable_dataset_input_is_refused(cluster_labels, coords, problem, mode):
    """[CLM-133], judged per dataset like [CLM-127].

    NaN ids used to be merged into one zero-size cluster whose points were never
    labelled (a numpy 'negative elements' crash, or labels under random), and
    extra coords rows were silently dropped. Ids are integers: numpy turned a
    list holding 0 and "0" into one cluster, and a list holding True into one
    cluster with 1. byoc refuses missing and non-integer ids itself, so this
    guards the Python API.
    """
    cfg = {
        "num_classes": 2,
        "balance": "balanced",
        "matching_mode": mode,
        "assignment_matrix": [{"label": 0, "clusters": [0], "recall_target": 0.5}],
        "spillover_rule": "proportional_to_marginal",
    }
    with pytest.raises(ValueError) as excinfo:
        generate_clm_labels(cluster_labels, coords, cfg, rng=1)
    assert getattr(excinfo.value, "code", None) == 133
    assert problem in str(excinfo.value)


@pytest.mark.parametrize("profile", ["step", "linear", "exponential"])
@pytest.mark.parametrize("bad", [np.nan, np.inf], ids=["nan", "inf"])
def test_coordinates_that_placement_reads_must_be_finite(bad, profile):
    """[CLM-133]. One NaN or infinite coordinate turns every distance of its cluster
    into NaN: `step` would place arbitrary points without a word, and the other
    profiles end in numpy's "Probabilities contain NaN". Coordinates that nothing
    reads are not checked."""
    coords = COORDS.astype(float)
    coords[0, 0] = bad
    cfg = {
        "num_classes": 2,
        "balance": "balanced",
        "matching_mode": "custom",
        "assignment_matrix": [{"label": 0, "clusters": [0], "recall_target": 0.5}],
        "centroid_dependence": {"enabled": True, "favors": "core", "profile": profile},
    }
    with pytest.raises(ValueError) as excinfo:
        generate_clm_labels(CLUSTERS, coords, cfg, rng=1)
    assert getattr(excinfo.value, "code", None) == 133
    assert "1 value(s) in coords are NaN or infinite" in str(excinfo.value)

    del cfg["centroid_dependence"]
    assert len(generate_clm_labels(CLUSTERS, coords, cfg, rng=1)) == len(CLUSTERS)


@pytest.mark.parametrize("profile", ["step", "linear", "exponential"])
@pytest.mark.parametrize(
    "scale,dtype", [(1e160, np.float64), (1e20, np.float32), (100, np.float16)],
    ids=["float64-1e160", "float32-1e20", "float16-100"],
)
def test_coordinates_too_large_for_a_distance_are_refused(scale, dtype, profile):
    """[CLM-133]. A distance squares the coordinates, which overflows above 1e154,
    or 1e19 in float32 and 255 in float16: `step` would place arbitrary points and
    the other profiles end in numpy's "Probabilities contain NaN". The refusal says
    to standardize or rescale; coordinates that nothing reads are not checked."""
    coords = (COORDS.astype(float) * scale).astype(dtype)
    cfg = {
        "num_classes": 2,
        "balance": "balanced",
        "matching_mode": "custom",
        "assignment_matrix": [{"label": 0, "clusters": [0], "recall_target": 0.5}],
        "centroid_dependence": {"enabled": True, "favors": "core", "profile": profile},
    }
    with pytest.raises(ValueError) as excinfo:
        generate_clm_labels(CLUSTERS, coords, cfg, rng=1)
    assert getattr(excinfo.value, "code", None) == 133
    assert "Standardize or rescale the features" in str(excinfo.value)

    del cfg["centroid_dependence"]
    assert len(generate_clm_labels(CLUSTERS, coords, cfg, rng=1)) == len(CLUSTERS)


@pytest.mark.parametrize("coords", [COORDS.astype(object), COORDS.astype(str)],
                         ids=["object", "text"])
def test_coordinates_that_are_not_numbers_are_refused(coords):
    """[CLM-133]. An object array has no square root and text reached numpy's mean,
    both uncoded. Values are not converted; coordinates that nothing reads are not
    checked."""
    cfg = {
        "num_classes": 2,
        "balance": "balanced",
        "matching_mode": "custom",
        "assignment_matrix": [{"label": 0, "clusters": [0], "recall_target": 0.5}],
        "centroid_dependence": {"enabled": True, "favors": "core", "profile": "linear"},
    }
    with pytest.raises(ValueError) as excinfo:
        generate_clm_labels(CLUSTERS, coords, cfg, rng=1)
    assert getattr(excinfo.value, "code", None) == 133
    assert "not numbers" in str(excinfo.value)

    del cfg["centroid_dependence"]
    assert len(generate_clm_labels(CLUSTERS, coords, cfg, rng=1)) == len(CLUSTERS)


# ---------------------------------------------------------------------------
# Units, dtypes and numpy values a direct caller may pass
# ---------------------------------------------------------------------------

TWO = np.repeat([0, 1], 100)
TWO_COORDS = np.random.default_rng(0).normal(size=(200, 2))


def two_labels(**extra):
    """Label i on cluster i at recall 0.8, balanced."""
    return {"num_classes": 2, "balance": "balanced", "matching_mode": "custom",
            "assignment_matrix": [{"label": i, "clusters": [i], "recall_target": 0.8}
                                  for i in range(2)], **extra}


def placed_by_centroid(profile):
    return two_labels(
        centroid_dependence={"enabled": True, "favors": "core", "profile": profile})


@pytest.mark.parametrize(("profile", "scale"), [("step", 1e-10), ("exponential", 1e-13),
                                                ("linear", 1e-24)])
def test_placement_does_not_depend_on_the_units(profile, scale):
    """Nanometres written in metres keep their order. The pick breaks ties with an
    absolute 1e-9 and divides by span + 1e-12, so a score whose span is below 1e-6
    is rescaled to 0..1 first; any other score takes the pick as it is."""
    cfg = placed_by_centroid(profile)
    plain = generate_clm_labels(TWO, TWO_COORDS, cfg, rng=1).to_numpy()
    small = generate_clm_labels(TWO, TWO_COORDS * scale, cfg, rng=1).to_numpy()
    assert (plain == small).mean() > 0.99


def test_a_constant_cluster_in_float16_is_placed():
    """Points at one place tie, whatever their dtype: float16 cannot hold the 1e-12
    the weights add to a span of 0, which divided 0 by 0."""
    coords = np.ones((200, 2), dtype=np.float16)
    cfg = placed_by_centroid("linear")
    pd.testing.assert_series_equal(
        generate_clm_labels(TWO, coords, cfg, rng=1),
        generate_clm_labels(TWO, coords.astype(float), cfg, rng=1))


@pytest.mark.parametrize("placement", [{"profile": "linear"}, {"profile": "exponential", "steepness": 32}],
                         ids=["linear", "exponential"])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_weighted_placement_can_draw_from_tied_minima(placement, dtype):
    """Each cluster needs two draws. Only its centre has appreciable weight."""
    truth = np.repeat([0, 1], 3)
    coords = np.array([[-1, 0], [1, 0], [0, 0], [9, 0], [11, 0], [10, 0]], dtype=dtype)
    cfg = two_labels(centroid_dependence={"enabled": True, "favors": "core", **placement})
    labels = generate_clm_labels(truth, coords, cfg, rng=3)
    # The original float32 and float64 draws each select the centre and one tied point.
    assert labels.tolist() == [1, 0, 0, 1, 0, 1]


@pytest.mark.parametrize(("dtype", "steepness"), [(np.float64, 1e9), (np.float32, 1e300)])
def test_steep_exponential_placement_keeps_its_preference_on_a_small_span(dtype, steepness):
    coords = np.array([[-1e-5], [0.0], [1e-5]], dtype=dtype)
    placement = {"enabled": True, "favors": "core", "profile": "exponential", "steepness": steepness}
    out = assign_points_in_cluster(coords, {1: 1}, [0, 0], placement, np.random.default_rng(3))
    assert out.tolist() == [0, 1, 0]


@pytest.mark.parametrize("mode", ["custom", "random"])
def test_a_series_input_keeps_its_index(mode):
    """The labels of a Series carry its index, so they align on the caller's frame."""
    truth = pd.Series(TWO, index=np.arange(200) + 1000)
    labels = generate_clm_labels(truth, TWO_COORDS, two_labels(matching_mode=mode), rng=1)
    assert labels.index.equals(truth.index)


@pytest.mark.parametrize(("kind", "per_cluster"), [(np.int8, 100), (np.uint8, 200),
                                                   (np.int16, 20000)])
def test_a_numpy_num_classes_gives_the_labels_of_an_int(kind, per_cluster):
    """A numpy integer kept its width in the counts, where a share times N
    overflowed: "Python integer 200 out of bounds for int8"."""
    truth = np.repeat([0, 1], per_cluster)
    pd.testing.assert_series_equal(
        generate_clm_labels(truth, None, two_labels(num_classes=kind(2)), rng=1),
        generate_clm_labels(truth, None, two_labels(), rng=1))


def recall_in_two_rows(kind):
    return {"num_classes": 3, "matching_mode": "custom", "balance": "balanced",
            "assignment_matrix": [{"clusters": [0], "label": 0, "recall_target": kind(0.6)},
                                  {"clusters": [1], "label": 0, "recall_target": kind(0.4)}]}


def shares_of_two_entries(kind):
    return {"num_classes": 3, "matching_mode": "custom", "balance": "balanced",
            "assignment_matrix": [{"clusters": [0], "label": 0, "recall_target": 0.5}],
            "competing_noise": [
                {"cluster": 1, "label": 1, "share": kind(0.6), "favors": "random"},
                {"cluster": 1, "label": 2, "share": kind(0.4), "favors": "random"}]}


def tied_proportions(kind):
    return {"num_classes": 2, "matching_mode": "custom", "balance": "unbalanced",
            "proportions": [kind(0.7), kind(0.3)], "assignment_matrix": []}


@pytest.mark.parametrize(("build", "truth"), [
    (recall_in_two_rows, TWO), (shares_of_two_entries, TWO),
    (tied_proportions, np.repeat([0, 1], [717, 718])),
], ids=["recall-0.6+0.4", "share-0.6+0.4", "proportions-0.7+0.3-of-1435"])
def test_float32_values_count_as_written(build, truth):
    """np.float32(0.6) is 0.6 as written, not the 0.6000000238 float() widens it
    to: 0.6 + 0.4 passed 1 ([CLM-153], [CLM-152]) and a 1004.5 tie was lost."""
    pd.testing.assert_series_equal(
        generate_clm_labels(truth, None, build(np.float32), rng=1),
        generate_clm_labels(truth, None, build(float), rng=1))


def test_a_search_budget_past_a_c_int_is_not_a_smaller_search():
    """scipy takes max_iter as a C int: from 2**31 its "Unable to parse arguments"
    read as a spent budget, and the search stopped at the grid."""
    truth = np.repeat([0, 1, 2], 40)
    coords = np.random.default_rng(0).normal(size=(120, 2))

    def achieved(max_iter):
        report: dict[str, object] = {}
        cfg = {"num_classes": 3, "balance": "balanced", "matching_mode": "custom",
               "assignment_matrix": [{"label": i, "clusters": [i], "recall_target": 0.8}
                                     for i in range(3)],
               "target_metric": {"type": "mcc", "value": 0.54, "tolerance": 0.005,
                                 "max_iter": max_iter}}
        generate_clm_labels(truth, coords, cfg, rng=1, report=report)
        return report["achieved"]

    assert achieved(2**31) == achieved(40)


@pytest.mark.parametrize("container", [list, tuple])
@pytest.mark.parametrize(
    "cfg",
    [
        {"num_classes": 4, "matching_mode": "perfect"},
        {"num_classes": 4, "balance": "balanced", "matching_mode": "single",
         "single_match": {"cluster": 0, "label": 0}},
        {"num_classes": 4, "balance": "balanced", "matching_mode": "custom",
         "assignment_matrix": [{"label": 0, "clusters": [0], "recall_target": 0.5}]},
        {"num_classes": 4, "balance": "balanced", "matching_mode": "random"},
    ],
    ids=["perfect", "single", "custom", "random"],
)
def test_ids_as_a_list_or_tuple_give_the_array_labels(cfg, container):
    """Integer ids passed as a list or tuple give the labels they give as an
    array. Every mode but random read each cluster as empty: perfect crashed, and
    single and custom were refused as if the cluster held no points."""
    out = generate_clm_labels(container(CLUSTERS.tolist()), COORDS, cfg, rng=1)
    pd.testing.assert_series_equal(out, generate_clm_labels(CLUSTERS, COORDS, cfg, rng=1))


def test_valueless_assignment_matrix_with_a_target_is_a_missing_key():
    """A bare `assignment_matrix:` is None. With a target_metric it crashed
    with TypeError instead of [CLM-206], which it already got without one. Under
    'single', which never reads the matrix, the stray key is ignored."""
    target = {"type": "mcc", "value": 0.5}
    custom = {
        "num_classes": 4,
        "balance": "balanced",
        "matching_mode": "custom",
        "assignment_matrix": None,
        "target_metric": target,
    }
    with pytest.raises(KeyError) as excinfo:
        generate_clm_labels(CLUSTERS, COORDS, custom, rng=1)
    assert getattr(excinfo.value, "code", None) == 206

    single = dict(custom, matching_mode="single", single_match={"cluster": 0, "label": 0})
    out = generate_clm_labels(CLUSTERS, COORDS, single, rng=1)
    assert len(out) == N


# ---------------------------------------------------------------------------
# SPEC 7 rng contract and removed seed / noise errors
# ---------------------------------------------------------------------------


def _sample_context():
    df = pd.DataFrame({
        "Feature_1": TWO_COORDS[:, 0],
        "Feature_2": TWO_COORDS[:, 1],
        "GroundTruth_labels0": TWO,
    })
    return build_context("byoc", "local", "two", df)


def test_public_label_signatures_expose_keyword_only_rng_and_report():
    engine_params = inspect.signature(generate_clm_labels).parameters
    assert list(engine_params) == ["cluster_labels", "coords", "cfg", "report", "rng"]
    assert engine_params["report"].kind is inspect.Parameter.KEYWORD_ONLY
    assert engine_params["rng"].kind is inspect.Parameter.KEYWORD_ONLY

    add_params = inspect.signature(generate_additional_labels).parameters
    assert list(add_params) == ["context", "n_labels", "source_labeling", "clm_config", "rng"]
    assert add_params["rng"].kind is inspect.Parameter.KEYWORD_ONLY


def test_removed_seed_and_noise_arguments_raise_explicit_type_errors():
    cfg = two_labels()
    call_engine: Any = generate_clm_labels
    call_additional: Any = generate_additional_labels

    seed_kw = r"generate_clm_labels: 'seed' was removed in 0\.8\.0; use 'rng'"
    with pytest.raises(TypeError, match=seed_kw):
        call_engine(TWO, TWO_COORDS, cfg, seed=42)
    with pytest.raises(TypeError, match=seed_kw):
        call_engine(TWO, TWO_COORDS, cfg, seed=None)
    with pytest.raises(TypeError, match=seed_kw):
        call_engine(TWO, TWO_COORDS, cfg, seed=42, rng=42)
    with pytest.raises(TypeError, match=r"positional 'seed' was removed in 0\.8\.0; use 'rng'"):
        call_engine(TWO, TWO_COORDS, cfg, 42)
    with pytest.raises(TypeError, match=r"positional 'seed' was removed in 0\.8\.0 and 'report' "
                                        r"is keyword-only; use 'rng=' and 'report='"):
        call_engine(TWO, TWO_COORDS, cfg, 42, {})

    ctx = _sample_context()
    with pytest.raises(TypeError, match=r"generate_additional_labels: 'seed' was removed in "
                                        r"0\.8\.0; use 'rng'"):
        call_additional(ctx, clm_config=cfg, seed=42)
    with pytest.raises(TypeError, match=r"generate_additional_labels: 'noise' was removed in "
                                        r"0\.8\.0; use 'clm_config'"):
        call_additional(ctx, clm_config=cfg, noise=0.2)
    with pytest.raises(TypeError, match=r"positional 'noise' was removed in 0\.8\.0; use 'clm_config'"):
        call_additional(ctx, 1, "labels0", cfg, 0.2)
    with pytest.raises(TypeError, match=r"positional 'noise' and 'seed' were removed in 0\.8\.0; "
                                        r"use 'clm_config' and 'rng'"):
        call_additional(ctx, 1, "labels0", cfg, 0.2, 42)


@pytest.mark.parametrize("bad_rng", [True, False, np.bool_(True)])
def test_boolean_rng_is_rejected(bad_rng):
    cfg = two_labels()
    with pytest.raises(TypeError, match="rng cannot be a boolean"):
        generate_clm_labels(TWO, TWO_COORDS, cfg, rng=bad_rng)
    with pytest.raises(TypeError, match="rng cannot be a boolean"):
        generate_additional_labels(_sample_context(), clm_config=cfg, rng=bad_rng)


def test_rng_supports_integers_advancing_generators_entropy_and_column_offsets():
    cfg = two_labels()
    report: dict[str, Any] = {}
    first = generate_clm_labels(TWO, TWO_COORDS, cfg, rng=42, report=report)
    second = generate_clm_labels(TWO, TWO_COORDS, cfg, rng=42)
    pd.testing.assert_series_equal(first, second)
    assert "assignment_matrix" in report

    gen = np.random.default_rng(7)
    before = gen.bit_generator.state
    draw_a = generate_clm_labels(TWO, TWO_COORDS, cfg, rng=gen)
    after_first = gen.bit_generator.state
    draw_b = generate_clm_labels(TWO, TWO_COORDS, cfg, rng=gen)
    assert after_first != before
    assert not draw_a.equals(draw_b)

    unseeded = {
        tuple(generate_clm_labels(CLUSTERS, COORDS, {"num_classes": 4, "matching_mode": "random"}).tolist())
        for _ in range(3)
    }
    assert len(unseeded) > 1

    ctx = _sample_context()
    generate_additional_labels(ctx, n_labels=3, clm_config=cfg, rng=10)
    for idx in range(3):
        expected = generate_clm_labels(TWO, TWO_COORDS, cfg, rng=10 + idx)
        pd.testing.assert_series_equal(
            ctx.generated_labels[f"Label_{idx}"], expected, check_names=False
        )
