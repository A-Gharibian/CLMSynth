# SPDX-License-Identifier: MIT
# byoc_source.py
"""
Bring-Your-Own-Clusters (BYOC) data source.

Lets a user bring their own CSV, feature columns plus one cluster-id
column, into the pipeline.

Contract (mirrors the other fetchers, returns the standard frame or None):
    * the CSV path comes from the config (byoc_suite.datasets), never a prompt;
    * one cluster column, named by `cluster_column`; rejected otherwise;
    * every other column is a feature unless named in `tag_columns`, which are
      carried to the output CSV untouched and kept out of the geometry;
    * `standardize: true` min-max rescales the features to [0, 1] at import time
      (documented, opt-in); it is applied here, not in centroid detection.
"""

import csv
import logging
import re
from collections import Counter
from collections.abc import Iterable
from collections.abc import Set as AbstractSet
from itertools import chain
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd

from ._input_sources import COHORT_COLUMN, GROUND_TRUTH_PREFIX, TAG_PREFIX, Source
from ._utils.write_files import resolved_for_report
from .clm_errors import clm_error

__all__ = [
    "DEFAULT_INPUT_DIR",
    "MIN_CLUSTER_SIZE",
    "RESERVED_EXACT",
    "RESERVED_PATTERN",
    "RESERVED_PREFIXES",
    "TAG_PREFIX",
    "as_tag_columns",
    "fetch_byoc_data",
    "validate_import",
]

log: logging.Logger = logging.getLogger(__name__)

# A user column sharing one is silently
# consumed (Cohort_Class, GroundTruth_*) or produces a duplicate column in the
# output CSV (Cluster_n, Label_n).
RESERVED_EXACT: Final[AbstractSet[str]] = {COHORT_COLUMN}
# TAG_PREFIX is the transport prefix: tags travel to build_context under it and lose
# it again in the output CSV, the way GroundTruth_* becomes Cluster_n.
RESERVED_PREFIXES = (GROUND_TRUTH_PREFIX, TAG_PREFIX)
RESERVED_PATTERN = re.compile(r"^(Cluster|Label)_\d+$")

# A cluster of one or two points is not a cluster any algorithm meant to
# produce:
# it would quietly proceed on a partition the user did not intend.
MIN_CLUSTER_SIZE = 3

# Where the CSVs are read from when byoc_suite.input_dir is absent or empty.
DEFAULT_INPUT_DIR: Final = "INPUT"

def _csv_layout(path: Path) -> tuple[list[str], int]:
    """The original header and first data record's field count (0 if absent)."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        # Skip blank physical lines before the header starts. Once it starts,
        # csv.reader preserves quoted whitespace, multiline fields and duplicates.
        leading_blank_lines = 0
        for line in fh:
            if line.strip(" \t\r\n"):
                header = next(csv.reader(chain((line,), fh)))
                break
            leading_blank_lines += 1
        else:
            return [], 0
    # Start at the file boundary so pandas strips a BOM only there. Skip the
    # leading blank records and the whole header, including any quoted newlines.
    try:
        width = pd.read_csv(path, header=None, skiprows=leading_blank_lines + 1, nrows=1).shape[1]
    except pd.errors.EmptyDataError:
        width = 0
    return header, width


def _tags_as_written(path: Path, tags: list[str]) -> pd.DataFrame:
    """The declared tag columns as the text the file holds. Type inference would
    carry 007 as 7 and the text NA as a missing value."""
    return pd.read_csv(path, usecols=tags, dtype=str, keep_default_na=False)


def as_tag_columns(value: str | Iterable[object] | None) -> list[str]:
    """Declared tag columns as a list; one bare name is one column."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value]


def validate_import(df: pd.DataFrame, header: list[str], cluster_column: str,
                    tag_columns: list[str] | None = None) -> list[str]:
    """Every reason this frame is not a usable BYOC import, or an empty list.
    """
    problems = []

    if df.empty or not len(df.columns):
        problems.append(
            f"the file has no data rows ({len(df)} row(s), {len(df.columns)} column(s)); "
            "a header alone is not a clustering")
        return problems                       # nothing below can say anything useful

    duplicates = sorted(h for h, n in Counter(header).items() if n > 1)
    if duplicates:
        problems.append(
            f"duplicate column name(s) {duplicates}: pandas renames the second to "
            "'name.1', so the column you meant is ambiguous. Give each column a "
            "distinct name")

    unnamed = [i + 1 for i, h in enumerate(header) if not str(h).strip()]
    if unnamed:
        problems.append(
            f"header cell(s) {unnamed} have no name: pandas calls such a column "
            "'Unnamed: 0', and it would run as a feature. A table saved with its row "
            "index starts with one. Name the column, remove it, or save without the index")

    # The cluster column's own name is free: it never reaches the output.
    reserved = sorted(c for c in df.columns if c != cluster_column
                      and (c in RESERVED_EXACT or str(c).startswith(RESERVED_PREFIXES)
                           or RESERVED_PATTERN.match(str(c))))
    if reserved:
        problems.append(
            f"column name(s) {reserved} are reserved by the pipeline: 'Cohort_Class' "
            "and 'GroundTruth_*' are consumed as ground truth, 'TagColumn_*' carries "
            "declared tags, and 'Cluster_n'/'Label_n' are written into the output. "
            "Rename them")

    if cluster_column not in df.columns:
        problems.append(f"the cluster column '{cluster_column}' is not among the columns "
                        f"{list(df.columns)}")
    else:
        clusters = df[cluster_column]
        unusable = clusters.isna() | clusters.isin([np.inf, -np.inf])
        if unusable.any():
            # The coded checks here: a missing or non-integer cluster id is the
            # condition [CLM-133] names for every entry point, so it reads the same as
            # the engine's refusal of the same ids through the Python API.
            problems.append(str(clm_error(
                133, problem=f"{int(unusable.sum())} of the {len(clusters)} values in "
                             f"the cluster column '{cluster_column}' are missing (blank "
                             "cells) or infinite; they would never be labelled")))
        else:
            # read_csv gives a column one type, so either every id is an integer or none.
            if not pd.api.types.is_integer_dtype(clusters):
                first = clusters.iloc[0]
                first = first.item() if isinstance(first, np.generic) else first
                problems.append(str(clm_error(
                    133, problem=f"the values in the cluster column '{cluster_column}' "
                                 f"are not integers, such as {first!r}")))
            sizes = clusters.value_counts()
            if len(sizes) < 2:
                problems.append(
                    f"the cluster column '{cluster_column}' holds {len(sizes)} distinct "
                    "value(s): a single partition has no structure to match a label against")
            undersized = sizes[sizes < MIN_CLUSTER_SIZE]
            if len(undersized):
                shown = ", ".join(f"{k!r}={v}" for k, v in list(undersized.items())[:5])
                problems.append(
                    f"{len(undersized)} cluster(s) hold fewer than {MIN_CLUSTER_SIZE} "
                    f"points ({shown}). Clusters that small are strays rather than "
                    "clusters; merge or drop them before importing")

        tags = as_tag_columns(tag_columns)
        absent = [t for t in tags if t not in df.columns]
        if absent:
            problems.append(
                f"byoc_suite.tag_columns names column(s) {absent} that are not in "
                "the file. A tag that is not there is a typo rather than an empty "
                "passenger, so it is refused the way a missing cluster_column is")
        if cluster_column in tags:
            problems.append(
                f"byoc_suite.tag_columns names the cluster column '{cluster_column}'. "
                "A column is either the partition being matched against or a "
                "passenger carried beside it, and it cannot be both")

        carried = [t for t in dict.fromkeys(tags) if t in df.columns]
        features = df.drop(columns=[cluster_column, *carried])
        non_numeric = [c for c in features.columns
                       if not pd.api.types.is_numeric_dtype(features[c])]
        if non_numeric:
            problems.append(
                f"non-numeric feature column(s) {non_numeric}: every column other than "
                f"'{cluster_column}' is a feature unless byoc_suite.tag_columns names "
                "it, and features define the geometry the clustering was computed in, "
                "so they must be numeric. List them under tag_columns to carry them "
                "through untouched instead")
        else:
            for what, hit in (("missing", features.isna()),
                              ("infinite", features.isin([np.inf, -np.inf]))):
                bad = [c for c in features.columns if hit[c].any()]
                if bad:
                    problems.append(
                        f"{what} value(s) in feature column(s) {bad}: the clustering cannot "
                        "have been computed from them, and centroid distances would come "
                        "out NaN")

    return problems


def _overflowed(scaled: pd.DataFrame, span: pd.Series) -> bool:
    """Whether min-max scaling overflowed: a column whose range does not fit its type
    gives a span that is not positive or finite, or a value outside 0..1."""
    spans = span.to_numpy(dtype=float)
    values = scaled.to_numpy(dtype=float)
    return bool((spans <= 0).any() or not np.isfinite(spans).all()
                or not np.isfinite(values).all() or (values < 0).any() or (values > 1).any())


def _scaled_by_halves(features: pd.DataFrame) -> pd.DataFrame:
    """Min-max scaling of columns whose range does not fit their type: taken as
    floats and halved first, so that no difference overflows."""
    halves = features.astype(np.float64) / 2
    lo = halves.min()
    span = (halves.max() - lo).replace(0, 1.0)
    return (halves - lo) / span


def fetch_byoc_data(
        dataset_group: str = "local",
        dataset_name: str | None = None,
        seed: int = 42,
        cluster_column: str | None = None,
        standardize: bool = False,
        input_dir: str | None = None,
        tag_columns: str | Iterable[object] | None = None,
        **kwargs: Any,
) -> pd.DataFrame | None:
    """Loads a user CSV as a dataset: numeric feature columns plus exactly
    one cluster-id column (`cluster_column`), optionally min-max standardized.
    Columns named in `tag_columns` ride along untouched, out of the geometry.
    Returns the standard fetcher frame, or None on any rejected input; a
    `standardize` or `tag_columns` of the wrong type is [CLM-141], as no file
    can be read under it."""
    # A quoted "false" is truthy, and would rescale.
    if not isinstance(standardize, (bool, np.bool_)):
        raise clm_error(141, key="byoc_suite.standardize", expected="true or false",
                        value=standardize)
    if tag_columns is not None and not isinstance(tag_columns, (str, Iterable)):
        raise clm_error(141, key="byoc_suite.tag_columns",
                        expected="a column name or a list of column names", value=tag_columns)
    # The stem 0, for 0.csv, is a dataset.
    if dataset_name is None or str(dataset_name) == "":
        log.error("byoc: no CSV given, list your file stem(s) under byoc_suite.datasets.")
        return None
    name = str(dataset_name)
    path = Path(input_dir or DEFAULT_INPUT_DIR) / f"{name}.csv"
    if not path.is_file():
        log.error(f"byoc: CSV not found: '{path}'. List file stems (without .csv) in "
                  "byoc_suite.datasets and the folder in byoc_suite.input_dir.")
        return None
    if name != dataset_name:
        # Not text: YAML reads an unquoted 007 as the number 7, and yes as true.
        log.warning(f"byoc: the dataset name {dataset_name!r} is not text, so '{path.name}' "
                    "is read. Quote the name in byoc_suite.datasets if the file's stem is "
                    "written differently, such as \"007\".")

    # --- exactly one cluster column, named explicitly ---
    if not cluster_column or not isinstance(cluster_column, str):
        log.error("byoc: 'cluster_column' must name exactly one cluster-id column "
                  "(a single string) in byoc_suite.")
        return None

    try:
        header, first_width = _csv_layout(path)
    except (OSError, csv.Error, ValueError) as e:
        log.error(f"byoc: failed to read the header or first data row of '{path}': {e}")
        return None
    if first_width > len(header):
        log.error(f"byoc: the first data row of '{path.name}' has more fields than its header "
                  f"({first_width} versus {len(header)}). This would shift values into the "
                  "wrong columns. Remove the extra fields or name them in the header.")
        return None
    try:
        df = pd.read_csv(path)
    except Exception as e:
        log.error(f"byoc: failed to read '{path}': {e}")
        return None

    if cluster_column not in df.columns:
        log.error(f"byoc: cluster_column '{cluster_column}' not found in '{path.name}'. "
                  f"Columns present: {list(df.columns)}.")
        return None

    # Every requirement is checked in one pass, so a file with several problems
    # reports all of them rather than one per attempt.
    tags = as_tag_columns(tag_columns)
    problems = validate_import(df, header, cluster_column, tags)
    if problems:
        log.error(f"byoc: '{path.name}' is not a usable import, {len(problems)} problem(s):")
        for problem in problems:
            coded = re.match(r"\[CLM-(\d+)\]", problem)
            log.error(f"  - {problem}", extra={"clm_code": int(coded[1])} if coded else None)
        return None

    # --- features = every OTHER column not declared a tag (names kept) ---
    # validate_import already refused any non-numeric one, so there is no second,
    # disagreeing policy here: what it accepted is what becomes geometry.
    numeric = [c for c in df.columns if c != cluster_column and c not in tags]
    if not numeric:
        log.error(f"byoc: no feature columns found in '{path.name}' besides the "
                  "cluster column and the declared tag column(s).")
        return None

    features = df[numeric].copy()
    # bool passes is_numeric_dtype but is not np.number; make it geometry.
    boolean = [c for c in features.columns if features[c].dtype == bool]
    if boolean:
        features = features.astype(dict.fromkeys(boolean, np.int8))

    # --- optional min-max standardization to [0, 1], applied at import ---
    if standardize:
        lo = features.min()
        span = (features.max() - lo).replace(0, 1.0)   # guard constant columns
        scaled = (features - lo) / span
        features = _scaled_by_halves(features) if _overflowed(scaled, span) else scaled
        log.info(f"byoc: standardized {len(numeric)} feature(s) to [0, 1].")

    out = features
    if tags:
        written = _tags_as_written(path, list(dict.fromkeys(tags)))
        for tag in written.columns:
            out[f"{TAG_PREFIX}{tag}"] = written[tag].to_numpy()
    # One cluster labeling -> GroundTruth_labels0 (surfaces as Cluster_0 downstream).
    out[f"{GROUND_TRUTH_PREFIX}labels0"] = df[cluster_column].to_numpy()
    out[COHORT_COLUMN] = df[cluster_column].to_numpy()

    also = f", {len(set(tags))} tag column(s) {sorted(set(tags))}" if tags else ""
    log.info(f"byoc: loaded '{path.name}': {len(out)} rows, {len(numeric)} feature(s), "
             f"1 cluster labeling from column '{cluster_column}' "
             f"({df[cluster_column].nunique()} clusters){also}.")
    return out


def _describe(input_dir: str | None = None, **kwargs: Any) -> str:
    return f"BYOC input directory: '{resolved_for_report(input_dir or DEFAULT_INPUT_DIR)}'."


def _has_dataset(battery: str, dataset: str, input_dir: str | None = None,
                 **kwargs: Any) -> bool:
    return (Path(input_dir or DEFAULT_INPUT_DIR) / f"{dataset}.csv").is_file()


def _cluster_ids(battery: str, dataset: str, input_dir: str | None = None,
                 cluster_column: str | None = None, **kwargs: Any) -> list[int] | None:
    """
    Returns the cluster ids, or None if the file cannot be read, the first data
    record is wider than the header, or the ids are not integers ([CLM-133]).
    """
    if not isinstance(cluster_column, str):
        return None                  # fetch_byoc_data rejects a bad cluster_column itself
    path = Path(input_dir or DEFAULT_INPUT_DIR) / f"{dataset}.csv"
    try:
        header, first_width = _csv_layout(path)
        if first_width > len(header):
            return None
        column = pd.read_csv(path, usecols=[cluster_column])[cluster_column]
    except Exception:
        return None
    if not pd.api.types.is_integer_dtype(column):
        return None
    return sorted(column.unique().tolist())


SOURCE: Final[Source] = Source(
    key="byoc",
    display="BYOC",
    blurb="your OWN CSV file (features + one cluster-id column)",
    metadata={
        "local": {
            "description": "Bring-your-own-clusters: your CSV with feature columns and exactly "
                            "one cluster-id column (named by byoc_suite.cluster_column).",
            "examples": "the CSV path(s) listed in byoc_suite.datasets"
        },
    },
    # byoc datasets are user CSV paths, unknown ahead of time: one 'local' battery
    # with a dynamic (empty) list, get_datasets_for_battery trusts the config.
    datasets={"local": []},
    heavy=frozenset(),
    seeded=False,
    suite_keys={"input_dir": "path", "cluster_column": "text", "tag_columns": "names",
                "standardize": "flag"},
    fetch=lambda battery, dataset, seed, **kw: fetch_byoc_data(
        dataset_group=battery, dataset_name=dataset, seed=seed, **kw),
    describe=_describe,
    cluster_ids=_cluster_ids,
    has_dataset=_has_dataset,
)
