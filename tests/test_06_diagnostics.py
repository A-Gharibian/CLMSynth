"""Category 6: Coded diagnostics.

Check the expected outcomes of configurations generated and verified by
`CLM_catalog_gen.py` in `docs/troubleshooting_catalog/`. New catalog entries
are discovered automatically.

Coverage of the `[CLM-###]` registry spans the suite. This module covers
diagnostics without assertions elsewhere.

Diagnostic bands and exception handling:

  ValueError_1xx           run_pipeline re-raises: a coded config error is
                           equally wrong for every dataset, so it aborts the
                           run rather than being swallowed per dataset.
                           Asserted on the exception and its `.code`.
                           Exceptions to that are logged per dataset while the
                           batch continues: see MECHANISM_OVERRIDES below.
                           The codes in _single_run.PER_DATASET_CODES judge the
                           DATASET's K, cluster ids or features rather than
                           the config, so that dataset is skipped.
                           [CLM-120] (no target_metric level fits) is judged
                           against the dataset's cluster sizes, so another
                           dataset may fit the same config. It skips no
                           dataset: only that dataset's label is left out and
                           the dataset is still written, as under 15x.
  InfeasibleAllocation_15x per-dataset skip (another dataset's cluster sizes
                           may satisfy the same rules), logged with its code.
  Warnings_3xx             run succeeds, warning logged with its code.
  KeyError_2xx             run_pipeline re-raises, like 1xx. A missing required
                           key has no default, so no dataset can be labelled.
                           Coded KeyErrors, asserted on the code.

Warnings matter more than exceptions. An exception that stops
firing announces itself: the run crashes differently or produces nothing. A
warning that stops firing is silent, the run completes and writes a CSV that
looks correct while being not what was configured.
Those are the cases where a regression is invisible without this module.
"""

import contextvars
import json
import logging
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

import clmsynth
from clmsynth import _single_run, clm_errors, run_pipeline
from clmsynth._single_run import PER_DATASET_CODES
from clmsynth.byoc_source import fetch_byoc_data
from clmsynth.clm_errors import collect_codes
from clmsynth.clm_label_engine import generate_clm_labels

# How each catalog band surfaces its diagnostic.
RAISES, LOGGED = "raises", "logged"
BANDS = {
    "ValueError_1xx": RAISES,
    "InfeasibleAllocation_15x": LOGGED,
    "Warnings_3xx": LOGGED,
    "KeyError_2xx": RAISES,
}

MECHANISM_OVERRIDES = {**dict.fromkeys(PER_DATASET_CODES, LOGGED), 120: LOGGED, 153: RAISES}


def _catalog_dir() -> Path:
    """Locate docs/troubleshooting_catalog by walking up from this file.

    Resolved by walking up rather than by a relative path, so the module keeps
    working from any depth under the repository root and pytest can be invoked
    from anywhere.
    """
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "docs" / "troubleshooting_catalog"
        if candidate.is_dir():
            return candidate
    raise RuntimeError("docs/troubleshooting_catalog not found above " + __file__)


CATALOG = _catalog_dir()


@pytest.fixture(autouse=True)
def _no_plots(no_plots):
    """Never render a plot in this module.
    """


def _fixtures():
    for band in sorted(BANDS):
        band_dir = CATALOG / band
        if not band_dir.is_dir():
            continue
        for cfg in sorted(band_dir.glob("CLM-*.yaml")):
            code = int(cfg.stem.split("-")[1])
            yield pytest.param(cfg, MECHANISM_OVERRIDES.get(code, BANDS[band]), id=cfg.stem)


FIXTURES = list(_fixtures())


def test_catalog_is_present():
    """Guard the parametrization itself.
    If the catalog folder were renamed or emptied, every parametrized case
    would silently vanish and the suite would report all-green over nothing.
    """
    assert FIXTURES, "no catalog fixtures collected from " + str(CATALOG)
    bands = {cast(Path, p.values[0]).parent.name for p in FIXTURES}
    assert bands == set(BANDS), "a whole catalog band is missing: " + str(bands)
    assert any(p.id == "CLM-153" for p in FIXTURES), "missing over-budget recall case"


@pytest.mark.parametrize("config_path,mechanism", FIXTURES)
def test_catalog_diagnostic_fires(config_path, mechanism, tmp_path, caplog, yaml, monkeypatch):
    """Each catalog config must still produce the diagnostic it documents."""
    code = int(config_path.stem.split("-")[1])
    tag = f"[CLM-{code}]"

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    source = str(config["global_settings"]["data_source"]).lower()
    if code == 153:
        assert "target_metric" not in config["label_generation"]["clm_label"]

        def unexpected_fetch(*args, **kwargs):
            pytest.fail("the over-budget recall should be refused before fetching a dataset")

        monkeypatch.setattr(_single_run, "_fetch_from", unexpected_fetch)

    # Catalog paths are relative to the catalog root, which is what makes a
    # fixture reproducible by hand (`cd docs/troubleshooting_catalog && python -m
    # clmsynth ValueError_1xx/CLM-127.yaml`). pytest runs from wherever it
    # was invoked, so both ends are resolved here rather than depending on cwd:
    # output into tmp_path, input against the catalog's own _data/.
    if source == "byoc":
        suite = config.get("byoc_suite", {})
        input_dir = Path(suite.get("input_dir", ""))
        if not input_dir.is_absolute():
            input_dir = CATALOG / input_dir
        assert input_dir.is_dir(), (
            f"catalog byoc fixture points at a missing input folder: {input_dir}. "
            "CLM_catalog_gen.py generates it next to the configs; it must ship with them."
        )
        suite["input_dir"] = str(input_dir)

    config["global_settings"]["output_dir"] = str(tmp_path)
    csv_dir, png_dir, txt_dir = tmp_path / "csv", tmp_path / "png", tmp_path / "txt"
    for d in (csv_dir, png_dir, txt_dir):
        d.mkdir(parents=True, exist_ok=True)

    with caplog.at_level(logging.DEBUG, logger="clmsynth"):
        if mechanism == RAISES:
            with pytest.raises((ValueError, KeyError)) as excinfo:
                run_pipeline(source, config, csv_dir, png_dir, txt_dir)
            exc = excinfo.value
            assert str(exc).startswith(tag), f"expected {tag} prefix, got: {exc}"
            assert getattr(exc, "code", None) == code
            if code == 153:
                assert isinstance(exc, clm_errors.InfeasibleAllocationError)
            return

        run_pipeline(source, config, csv_dir, png_dir, txt_dir)

    # The record's own code: the tag can also appear inside another code's message.
    assert any(getattr(r, "clm_code", None) == code for r in caplog.records), (
        f"no record carries {tag}. Captured:\n{caplog.text}")


CLUSTERS = np.concatenate([np.full(400, 0), np.full(300, 1), np.full(200, 2), np.full(100, 3)])
COORDS = np.random.default_rng(0).normal(size=(1000, 2))
N = 1000


@pytest.mark.parametrize("cluster_column", [["cluster"], 123], ids=["list", "int"])
def test_byoc_cluster_column_wrong_type_is_rejected(cluster_column, tmp_path):
    """A non-str cluster_column must be rejected, never silently coerced."""
    pd.DataFrame({"f1": [1, 2, 3], "f2": [4, 5, 6], "cluster": [0, 0, 1]}).to_csv(
        tmp_path / "tc.csv", index=False
    )
    assert (
            fetch_byoc_data(dataset_name="tc", input_dir=str(tmp_path), cluster_column=cluster_column)
            is None
    )


def test_assignment_matrix_string_cluster_does_not_match_int_id():
    """clusters: ["1"] must not silently match int cluster 1, no type juggling.
    Cluster ids are integers, so it is a config error ([CLM-141]); it was the id
    not found in the dataset ([CLM-105])."""
    with pytest.raises(ValueError) as excinfo:
        generate_clm_labels(
            CLUSTERS,
            COORDS,
            {
                "num_classes": 2,
                "balance": "balanced",
                "matching_mode": "custom",
                "assignment_matrix": [{"label": 0, "clusters": ["1"], "recall_target": 0.5}],
                "split_rule": "equal",
                "spillover_rule": "proportional_to_marginal",
            },
            rng=1,
        )
    assert "[CLM-141]" in str(excinfo.value)


def test_competing_noise_float_cluster_is_rejected():
    """competing_noise.cluster as 1.5 is no int id, and must be caught as such:
    [CLM-141], a config error; it was the id not found in the dataset ([CLM-119])."""
    with pytest.raises(ValueError) as excinfo:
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
                "competing_noise": [{"cluster": 1.5, "label": 0, "share": 0.5}],
            },
            rng=1,
        )
    assert "[CLM-141]" in str(excinfo.value)


def test_cardinality_guard():
    """[CLM-126]/[CLM-127]: the 64 cap on num_classes and on the dataset's own K.
    A coarse backstop against runaway configs, not a statistical-significance
    boundary.

    Overlaps the catalog's byoc CLM-127 fixture, deliberately. That fixture was
    unrunnable from a source distribution until 0.6.5 shipped the `_data/` folder
    it reads, so this asserted the code directly instead. The catalog is
    self-contained now and `test_catalog_diagnostic_fires` covers it too; keeping
    both means the guard stays asserted without a byoc input file.

    A noninteger is refused under the same code: a quoted "4" or a float used
    to crash uncoded, and `yes`/`true` (bool is an int subclass) passed as 1.
    """
    for m in (0, 65, 20_000, "4", 4.0, True):
        with pytest.raises(ValueError) as excinfo:
            generate_clm_labels(
                CLUSTERS,
                COORDS,
                {
                    "num_classes": m,
                    "balance": "balanced",
                    "matching_mode": "random",
                },
                rng=1,
            )
        assert "[CLM-126]" in str(excinfo.value), f"num_classes={m!r}"

    # 64 is the inclusive boundary and must still be accepted.
    generate_clm_labels(
        CLUSTERS,
        COORDS,
        {
            "num_classes": 64,
            "balance": "balanced",
            "matching_mode": "random",
        },
        rng=1,
    )

    with pytest.raises(ValueError) as excinfo:
        generate_clm_labels(
            np.arange(100),
            np.zeros((100, 1)),
            {
                "num_classes": 2,
                "balance": "balanced",
                "matching_mode": "random",
            },
            rng=1,
        )
    assert "[CLM-127]" in str(excinfo.value)


def test_cluster_count_is_refused_before_any_per_cluster_work():
    """CWE-834: the cluster sizes were counted with one full scan per cluster before
    the [CLM-127] cap, O(N*K) on a file of many tiny clusters (300 000 distinct IDs
    took about a minute). One np.unique pass counts them, and the cap comes first.

    The sizes must be the ones the old scan gave, keyed and ordered by sorted ID:
    under `perfect`, label i takes the size of the i-th smallest cluster ID."""
    many = np.arange(300_000)
    with pytest.raises(ValueError) as excinfo:
        generate_clm_labels(many, None, {"num_classes": 2, "matching_mode": "random"}, rng=1)
    assert "[CLM-127]" in str(excinfo.value)

    ids = pd.Series([7] * 5 + [3] * 2 + [11] * 4 + [7], index=range(100, 112))
    labels = generate_clm_labels(ids, None, {"num_classes": 3, "matching_mode": "perfect"},
                                 rng=1)
    assert labels.index.equals(ids.index)
    assert np.bincount(labels.to_numpy(), minlength=3).tolist() == [2, 6, 4]


# The base payload the render-time cases below mutate.
#
# `test_smoke.py` carries a MINIMAL_PAYLOAD with the same contents: the gate must
# import nothing from another test module, and diagnostics needs a payload it is
# free to mutate per case.
MINIMAL_PAYLOAD = {
    "data_source": "fabricated_data",
    "batteries": ["fabricated"],
    "datasets": ["baseline_4class"],
    "source_seed": 42,
    "n_labels": 1,
    "source_labeling": "labels0",
    "label_seed": 42,
    "num_classes": 4,
    "proportions": [0.25, 0.25, 0.25, 0.25],
    "balance": "unbalanced",
    "skew_rule": "geometric",
    "matching_mode": "custom",
    "assignment_matrix": [{"clusters": [i], "label": i, "recall_target": 0.8} for i in range(4)],
    "split_rule": "proportional_to_size",
    "spillover_rule": "proportional_to_marginal",
    "centroid_enabled": True,
    "centroid_profile": "linear",
    "centroid_favors": "core",
}


@pytest.mark.parametrize(
    "overrides,expected",
    [
        ({"matching_mode": "random", "target_metric": {"type": "mcc", "value": 0.5}},
         "[CLM-114]"),
        ({"centroid_enabled": "false"}, "[CLM-141]"),
    ],
    ids=["random+target", "quoted-false"],
)
@pytest.mark.usefixtures("yaml")
def test_generate_config_writes_nothing_the_engine_refuses(overrides, expected, tmp_path):
    """The rendered clm_label block is checked with the engine's own checks before
    it is written, and a refusal is raised with the engine's code. Values are
    written as given, so a quoted "false" reaches the check as a string."""
    from clmsynth._config_gen.generate_config import generate_base_config

    out = tmp_path / "out.yaml"
    with pytest.raises(ValueError) as excinfo:
        generate_base_config({**MINIMAL_PAYLOAD, **overrides}, output_path=str(out))
    assert expected in str(excinfo.value)
    assert not out.exists()


@pytest.mark.usefixtures("yaml")
def test_generated_and_direct_diagnostics_match_for_falsy_and_malformed_values(tmp_path):
    """R05: direct calls and clmsynth-config emit identical diagnostics for rejected
    falsy/wrong-shape values, while documented empty and null controls succeed."""
    from types import MappingProxyType

    from clmsynth._config_gen.generate_config import (
        RefusedSettings,
        format_yaml_snippet,
        generate_base_config,
    )

    assert format_yaml_snippet({}) == "      {}"
    assert format_yaml_snippet(MappingProxyType({})) == "      {}"
    assert format_yaml_snippet([]) == "      []"
    assert format_yaml_snippet(()) == "      []"
    assert format_yaml_snippet(False) == "      false"
    assert format_yaml_snippet(0) == "      0"
    assert format_yaml_snippet("") == '      ""'

    clusters = np.repeat([0, 1, 2, 3], 25)
    coords = np.random.default_rng(0).normal(size=(100, 2))
    base_clm: dict[str, Any] = {
        "num_classes": 4,
        "matching_mode": "custom",
        "assignment_matrix": [{"clusters": [0], "label": 0, "recall_target": 0.8}],
    }
    falsy_list: tuple[Any, ...] = (False, 0, "", [])
    falsy_dict: tuple[Any, ...] = (False, 0, "", {})
    falsy_conc: tuple[Any, ...] = (0, False, "", {}, [])
    bad_tag_values: tuple[Any, ...] = (False, 0, {}, 5)
    base_payload: dict[str, Any] = {
        **MINIMAL_PAYLOAD,
        "balance": "balanced",
        "proportions": [],
        "centroid_enabled": False,
    }
    cases: list[tuple[dict[str, Any], int]] = [
        *[({"matching_mode": "random", "feature_dependence": v}, 141) for v in falsy_dict],
        *[({"target_metric": v}, 141) for v in falsy_list],
        *[({"matching_mode": "random", "target_metric": v}, 114) for v in falsy_list],
        *[({"competing_noise": v}, 141) for v in falsy_dict],
        *[({"feature_dependence": v}, 141) for v in falsy_dict],
        *[({"assignment_matrix": v}, 141) for v in falsy_dict],
        *[({"matching_mode": "single", "single_match": v}, 141) for v in falsy_list],
        *[({"balance": "unbalanced", "proportions": v}, 141) for v in falsy_dict],
        *[({"balance": "unbalanced", "skew_rule": "geometric", "skew_params": v}, 131)
          for v in falsy_list],
        *[({"spillover_rule": "concentrated", "concentrated_labels": v}, 128)
          for v in falsy_conc],
    ]
    out = tmp_path / "rejected.yaml"
    for overrides, code in cases:
        with pytest.raises(ValueError) as direct_exc:
            generate_clm_labels(clusters, coords, {**base_clm, **overrides}, rng=1)
        with pytest.raises(ValueError) as gen_exc:
            generate_base_config({**base_payload, **overrides}, output_path=str(out))
        assert not out.exists()
        assert getattr(direct_exc.value, "code", None) == code
        assert getattr(gen_exc.value, "code", None) == code
        assert str(gen_exc.value) == str(direct_exc.value)

    for bad_tags in bad_tag_values:
        with pytest.raises(RefusedSettings, match=r"byoc_suite\.tag_columns"):
            generate_base_config(
                {**base_payload, "data_source": "byoc", "batteries": ["local"],
                 "datasets": ["solo"], "tag_columns": bad_tags},
                output_path=str(out),
            )
        assert not out.exists()

    controls: list[dict[str, Any]] = [
        {"balance": "unbalanced", "proportions": [], "skew_rule": "geometric"},
        {"balance": "unbalanced", "proportions": None, "skew_rule": "geometric"},
        {"target_metric": {}},
        {"target_metric": None},
        {"target_metric": {"type": None, "value": None}},
        {"competing_noise": []},
        {"feature_dependence": []},
        {"assignment_matrix": ()},
        {"balance": "unbalanced", "skew_rule": "geometric", "skew_params": {}},
        {"spillover_rule": "concentrated", "concentrated_labels": None},
    ]
    for idx, ctrl in enumerate(controls):
        ctrl_out = tmp_path / f"ctrl_{idx}.yaml"
        generate_base_config({**base_payload, **ctrl}, output_path=str(ctrl_out))
        assert ctrl_out.is_file()


@pytest.mark.usefixtures("yaml")
def test_generate_config_warns_about_an_unknown_data_source(tmp_path, caplog):
    """data_source is not a clm_label key, so the engine never sees it; the run
    refuses an unknown one, and the renderer says so."""
    from clmsynth._config_gen.generate_config import generate_base_config

    with caplog.at_level(logging.WARNING):
        generate_base_config({**MINIMAL_PAYLOAD, "data_source": "bogus_source"},
                             output_path=str(tmp_path / "out.yaml"))

    assert "data_source" in caplog.text, f"no render-time warning. Captured:\n{caplog.text}"


@pytest.mark.parametrize(
    "overrides,drop",
    [
        ({"balance": "balanced"}, ()),
        ({"skew_rule": "bogus_rule"}, ("proportions",)),
    ],
    ids=["balanced+proportions", "unknown-skew"],
)
@pytest.mark.usefixtures("yaml")
def test_generate_config_ignores_sizing_keys_under_perfect(overrides, drop, tmp_path, caplog):
    """'perfect' neither reads nor validates balance, proportions or skew_rule, so
    clmsynth-config does not write them: a value the engine refuses under another
    mode passes, and the config does not warn [CLM-302]."""
    from clmsynth._config_gen.generate_config import generate_base_config

    payload = {k: v for k, v in MINIMAL_PAYLOAD.items() if k not in drop}
    payload.update(overrides, matching_mode="perfect")

    with caplog.at_level(logging.WARNING):
        generate_base_config(payload, output_path=str(tmp_path / "out.yaml"))

    assert not caplog.text.strip(), f"perfect payload produced warnings:\n{caplog.text}"


@pytest.mark.usefixtures("yaml")
def test_generate_config_stays_silent_on_a_valid_payload(tmp_path, caplog):
    """The warnings must be worth reading,
    Without this, every case above would still pass if the renderer warned
    unconditionally, and a config that warns on every run trains the user to
    ignore the output.
    """
    from clmsynth._config_gen.generate_config import generate_base_config

    with caplog.at_level(logging.WARNING):
        generate_base_config(dict(MINIMAL_PAYLOAD), output_path=str(tmp_path / "out.yaml"))

    assert not caplog.text.strip(), f"valid payload produced warnings:\n{caplog.text}"


def test_byoc_render_round_trips_a_windows_path(tmp_path, yaml):
    """Rendered byoc config parses back unchanged."""
    from clmsynth._config_gen.generate_config import generate_base_config

    payload = dict(MINIMAL_PAYLOAD)
    payload.update(
        {
            "data_source": "byoc",
            "batteries": ["clinical"],
            "datasets": ["cohort_a"],
            "input_dir": r"C:\data\in",
            "cluster_column": "cluster",
            "standardize": True,
        }
    )
    out = tmp_path / "byoc.yaml"
    generate_base_config(payload, output_path=str(out))

    suite = yaml.safe_load(out.read_text(encoding="utf-8"))["byoc_suite"]
    assert suite["input_dir"] == r"C:\data\in"
    assert suite["cluster_column"] == "cluster"
    assert suite["batteries"] == ["clinical"]
    assert suite["datasets"] == ["cohort_a"]


@pytest.mark.parametrize(
    "key,expected",
    [
        ("proportions", []),
        ("batteries", "all"),
        ("datasets", "all"),
    ],
    ids=["proportions", "batteries", "datasets"],
)
def test_valueless_payload_key_renders_its_default(key, expected, tmp_path, yaml):
    """Null key renders its documented default."""
    from clmsynth._config_gen.generate_config import generate_base_config

    payload = dict(MINIMAL_PAYLOAD)
    payload[key] = None
    out = tmp_path / "out.yaml"
    generate_base_config(payload, output_path=str(out))

    loaded = yaml.safe_load(out.read_text(encoding="utf-8"))
    got = (
        loaded["fabricated_data_suite"][key]
        if key != "proportions"
        else loaded["label_generation"]["clm_label"][key]
    )
    assert got == expected


@pytest.mark.parametrize(
    "overrides,read",
    [
        ({"target_metric": {"type": "mcc", "value": 0.5, "tolerance": 1e-05}},
         lambda clm: clm["target_metric"]["tolerance"]),
        ({"proportions": [0.99999, 1e-05, 0.0, 0.0]}, lambda clm: clm["proportions"][1]),
    ],
    ids=["a-scalar", "in-a-list"],
)
def test_a_small_float_is_rendered_as_a_number(overrides, read, tmp_path, yaml):
    """`str(1e-05)` has no dot, and PyYAML reads a float without one as text: the
    rendered tolerance or proportion would be refused as a string."""
    from clmsynth._config_gen.generate_config import generate_base_config

    out = tmp_path / "out.yaml"
    generate_base_config({**MINIMAL_PAYLOAD, **overrides}, output_path=str(out))

    clm = yaml.safe_load(out.read_text(encoding="utf-8"))["label_generation"]["clm_label"]
    assert read(clm) == 1e-05


_BYOC = {"data_source": "byoc", "batteries": ["local"], "datasets": ["data"]}


@pytest.mark.parametrize(
    "overrides,section,key,expected",
    [
        ({"source_labeling": 'a"b'}, "label_generation", "source_labeling", 'a"b'),
        ({**_BYOC, "datasets": ["\U0001f600"]}, "byoc_suite", "datasets", ["\U0001f600"]),
    ],
    ids=["a-quote", "text-past-the-bmp"],
)
@pytest.mark.parametrize("name", ["out.yaml", "out.json"])
def test_a_payload_value_is_written_as_it_is(overrides, section, key, expected, name, tmp_path,
                                             yaml):
    """A quote in source_labeling went between the template's quotes unescaped, and
    the rendering was not YAML. An emoji was written as two escapes, which YAML
    reads as two lone characters and JSON cannot write."""
    from clmsynth._config_gen.generate_config import generate_base_config

    out = tmp_path / name
    generate_base_config({**MINIMAL_PAYLOAD, **overrides}, output_path=str(out))
    text = out.read_text(encoding="utf-8")
    loaded = json.loads(text) if name.endswith(".json") else yaml.safe_load(text)
    assert loaded[section][key] == expected


@pytest.mark.usefixtures("yaml")
def test_generate_config_creates_the_folder_of_its_output(tmp_path):
    """As the wizard does: an output path in a folder that is not there exited 1."""
    from clmsynth._config_gen.generate_config import generate_base_config

    out = tmp_path / "new" / "folder" / "out.yaml"
    generate_base_config(dict(MINIMAL_PAYLOAD), output_path=str(out))
    assert out.is_file()


@pytest.mark.usefixtures("yaml")
@pytest.mark.parametrize("filename", ["config.json", "config.JSON."])
def test_generate_config_falls_back_to_the_suggested_num_classes(tmp_path, filename):
    """The value the wizard suggests, from questions.py; it wrote 4."""
    from clmsynth._config_gen.generate_config import generate_base_config

    out = tmp_path / filename
    generate_base_config({"matching_mode": "perfect"}, output_path=str(out))
    block = json.loads(out.read_text(encoding="utf-8"))["label_generation"]["clm_label"]
    assert block["num_classes"] == 3


@pytest.mark.parametrize("extra", [{"n_label": 5}, {"label_generation": {"n_labels": 5}}],
                         ids=["misspelt", "a-whole-config"])
def test_a_payload_key_nothing_reads_is_refused(extra, tmp_path, monkeypatch, caplog, yaml):
    """`clmsynth-config` exits 2 without writing when given an unread payload key."""
    import clmsynth._config_gen.generate_config as generate_config

    payload, out = tmp_path / "payload.yaml", tmp_path / "out.yaml"
    payload.write_text(yaml.safe_dump({**MINIMAL_PAYLOAD, **extra}), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["clmsynth-config", str(payload), str(out)])
    with caplog.at_level(logging.WARNING), pytest.raises(SystemExit) as excinfo:
        generate_config.main()
    assert excinfo.value.code == 2 and not out.exists()
    assert next(iter(extra)) in caplog.text


# ---------------------------------------------------------------------------
# A key missing inside a block is coded and names where it is missing.
# ---------------------------------------------------------------------------


def test_assignment_matrix_missing_key_is_coded():
    """[CLM-207] names the row the rule came from."""
    with pytest.raises(KeyError) as excinfo:
        generate_clm_labels(
            CLUSTERS,
            COORDS,
            {
                "num_classes": 2,
                "balance": "balanced",
                "matching_mode": "custom",
                "assignment_matrix": [{"label": 0}],
                "split_rule": "equal",
                "spillover_rule": "proportional_to_marginal",
            },
            rng=1,
        )
    assert "[CLM-207] assignment_matrix row 0" in str(excinfo.value)


# ---------------------------------------------------------------------------
# The codes of a call's warnings, from Python: clm_errors.collect_codes.
# ---------------------------------------------------------------------------

_TWO = np.repeat([0, 1], 100)
_TWO_COORDS = np.random.default_rng(0).normal(size=(200, 2))


def _two_labels(**extra):
    """label k on cluster k of _TWO at recall 0.8, balanced."""
    return {"num_classes": 2, "matching_mode": "custom", "balance": "balanced",
            "assignment_matrix": [{"clusters": [k], "label": k, "recall_target": 0.8}
                                  for k in range(2)], **extra}


_IGNORED_PROPORTIONS = _two_labels(proportions=[0.5, 0.5])  # [CLM-301]
_MOVED_COUNTS = _two_labels(spillover_rule="uniform")  # [CLM-304]
_MISSED_TARGET: dict[str, Any] = {"num_classes": 2, "matching_mode": "custom",
                                  "balance": "unbalanced",
                                  "proportions": [0.9, 0.1],
                                  "assignment_matrix": [{"clusters": [0], "label": 0},
                                                        {"clusters": [1], "label": 1}],
                                  "target_metric": {"type": "mcc", "value": 1.0}}  # [CLM-306]


def test_collect_codes_is_public_in_clm_errors_only():
    """`collect_codes` is exported in `clm_errors.__all__`, not in `clmsynth.__all__`."""
    assert "collect_codes" in clm_errors.__all__
    assert "collect_codes" not in clmsynth.__all__


@pytest.mark.parametrize(("cfg", "code"), [(_MISSED_TARGET, 306)])
def test_a_call_s_codes_are_collected(cfg, code):
    with collect_codes() as codes:
        generate_clm_labels(_TWO, _TWO_COORDS, cfg, rng=1)
    assert code in codes


def test_a_quiet_call_collects_nothing():
    with collect_codes() as codes:
        generate_clm_labels(_TWO, _TWO_COORDS, _two_labels(), rng=1)
    assert codes == []


def test_each_warning_is_one_entry_in_order():
    with collect_codes() as codes:
        generate_clm_labels(_TWO, _TWO_COORDS, _IGNORED_PROPORTIONS, rng=1)
        generate_clm_labels(_TWO, _TWO_COORDS, _MOVED_COUNTS, rng=1)
        generate_clm_labels(_TWO, _TWO_COORDS, _IGNORED_PROPORTIONS, rng=1)
    assert codes == [301, 304, 301]


def test_nothing_is_collected_after_the_block():
    with collect_codes() as codes:
        pass
    generate_clm_labels(_TWO, _TWO_COORDS, _IGNORED_PROPORTIONS, rng=1)
    assert codes == []


def test_the_block_leaves_the_loggers_as_it_found_them():
    """0.6.6's work not to reconfigure other people's logging."""
    named, root = logging.getLogger("clmsynth"), logging.getLogger()
    before = (list(named.handlers), named.level, named.propagate, list(root.handlers), root.level)
    with collect_codes():
        pass
    assert before == (list(named.handlers), named.level, named.propagate,
                      list(root.handlers), root.level)


def test_codes_are_collected_when_the_call_raises():
    """A missed strict target logs [CLM-306] before [CLM-154] refuses it."""
    strict = {**_MISSED_TARGET,
              "target_metric": {**_MISSED_TARGET["target_metric"], "strict": True}}
    with collect_codes() as codes, pytest.raises(ValueError):
        generate_clm_labels(_TWO, _TWO_COORDS, strict, rng=1)
    assert 306 in codes


def test_an_error_s_code_is_not_a_collected_warning():
    with collect_codes() as codes, pytest.raises(ValueError):
        generate_clm_labels(_TWO, _TWO_COORDS, {"num_classes": 2, "matching_mode": "nope"},
                            rng=1)
    assert codes == []


def test_blocks_nest():
    with collect_codes() as outer:
        generate_clm_labels(_TWO, _TWO_COORDS, _IGNORED_PROPORTIONS, rng=1)
        with collect_codes() as inner:
            generate_clm_labels(_TWO, _TWO_COORDS, _MOVED_COUNTS, rng=1)
    assert (outer, inner) == ([301, 304], [304])


def test_a_context_copied_in_the_block_stops_collecting_when_it_closes():
    """A thread that inherits the block's context (thread_inherit_context, the default
    on free-threaded builds) keeps that copy for every later task it runs."""
    with collect_codes() as codes:
        inherited = contextvars.copy_context()
        inherited.run(generate_clm_labels, _TWO, _TWO_COORDS, _IGNORED_PROPORTIONS, rng=1)
    inherited.run(generate_clm_labels, _TWO, _TWO_COORDS, _MOVED_COUNTS, rng=1)
    assert codes == [301]


def test_blocks_may_close_out_of_order():
    """Two generators, each holding a block open across its yields, run in turn."""
    seen: dict[str, list[int]] = {}

    def labels(name, cfgs):
        with collect_codes() as codes:
            seen[name] = codes
            for cfg in cfgs:
                yield generate_clm_labels(_TWO, _TWO_COORDS, cfg, rng=1)

    first = labels("first", [_IGNORED_PROPORTIONS])
    second = labels("second", [_MOVED_COUNTS, _MOVED_COUNTS])
    next(first)
    next(second)  # opens inside first: its call reaches both blocks
    next(first, None)  # first closes while second is open
    next(second)
    next(second, None)
    generate_clm_labels(_TWO, _TWO_COORDS, _IGNORED_PROPORTIONS, rng=1)
    assert (seen["first"], seen["second"]) == ([301, 304], [304, 304])


# ---------------------------------------------------------------------------
# Catalog generator guards (tools/CLM_catalog_gen.py)
# ---------------------------------------------------------------------------


@pytest.fixture
def catalog_tool(yaml):
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "tools" / "CLM_catalog_gen.py"
    if not path.is_file():
        pytest.skip("repository tools/ directory is absent")
    spec = importlib.util.spec_from_file_location("_repo_catalog_gen", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_catalog_generator_covers_every_registered_code_and_rejects_bad_flags(catalog_tool):
    """Every `[CLM-###]` code has one builder, and an unknown flag exits rather
    than being taken as an `OUT_DIR` path."""
    assert catalog_tool.duplicate_case_codes() == []
    assert catalog_tool.check_builder_coverage() == ([], [])
    with pytest.raises(SystemExit):
        catalog_tool._parse_args(["--threads"])


def test_catalog_generator_folder_guards_preserve_non_catalog_files(
        tmp_path, monkeypatch, catalog_tool):
    """`_check_out_dir` and `_checked_rmtree` refuse a file target, a populated
    non-catalog folder, or a path outside OUT/BUILD without deleting anything."""
    file_target = tmp_path / "file.txt"
    file_target.write_text("keep", encoding="utf-8")
    monkeypatch.setattr(catalog_tool, "OUT", file_target)
    with pytest.raises(SystemExit, match="not a directory"):
        catalog_tool._check_out_dir()
    assert file_target.read_text(encoding="utf-8") == "keep"

    foreign = tmp_path / "unrelated"
    foreign.mkdir()
    (foreign / "paper.tex").write_text("precious", encoding="utf-8")
    monkeypatch.setattr(catalog_tool, "OUT", foreign)
    with pytest.raises(SystemExit, match="holds no catalog"):
        catalog_tool._check_out_dir()
    assert (foreign / "paper.tex").read_text(encoding="utf-8") == "precious"

    monkeypatch.setattr(catalog_tool, "OUT", tmp_path / "catalog")
    monkeypatch.setattr(catalog_tool, "BUILD", tmp_path / ".catalog.new")
    with pytest.raises(SystemExit, match="outside"):
        catalog_tool._checked_rmtree(foreign)
    assert (foreign / "paper.tex").read_text(encoding="utf-8") == "precious"
