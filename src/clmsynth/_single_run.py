# SPDX-License-Identifier: MIT
# _single_run.py
"""One config, one run folder.

Reads a config file, fetches each requested dataset from the configured source,
generates the CLM labels, and writes one timestamped run folder with the CSV,
plots (with matplotlib installed), and a metrics summary per dataset, and in
info/ the config as the run read it (resolved_config.py) and the run's log.

Returns or raises and never exits: `__main__.py` owns the process. Its counterpart
for several configs is `_extras/batch_run.py`, which starts the clmsynth command
once per config.
"""

import contextlib
import difflib
import json
import logging
import os
import re
from collections.abc import Callable, Mapping
from pathlib import Path, PureWindowsPath
from typing import Any, Final

import numpy as np
import pandas as pd

from . import __version__
from ._input_sources import FEATURE_RECORD, SUITE_SEED_MIN, Source, dataset_cache
from ._run_folders import build_run_dir, discard_failed_run, make_subfolders
from ._utils.cli_logging import LOG_FORMAT, SingleLineFilter, run_line
from ._utils.compat import (
    import_failure,
    import_optional_dependency,
    is_installed,
    not_installed_message,
)
from ._utils.config_files import ConfigFileError, is_json, load_config
from ._utils.signals import Terminated, sigterm_raises
from ._utils.write_files import (
    file_in_the_way,
    resolved_for_report,
    write_all_then_replace,
    write_text_atomic,
)
from .clm_errors import InfeasibleAllocationError, MissingConfigKey
from .clm_label_engine import pair_reachable_range
from .config_tree import SETTINGS, Kind, default
from .config_validation import _check_config_keys, _is_int, validate_matching_ids
from .dataset_sources import (
    SOURCES,
    _fetch_from,
    get_datasets_for_battery,
    is_heavy,
    print_battery_info,
    resolve_selection,
)
from .labeling import DatasetContext, LabelGenerator, build_context
from .resolved_config import plain, resolve_config

__all__ = ["load_config", "run_pipeline", "run_single"]

log: logging.Logger = logging.getLogger(__name__)

# Sources whose data depend on the suite seed. clustbench downloads fixed data
# and byoc reads a file, so the seed reaches neither.
SEEDED_SOURCES = tuple(key for key, source in SOURCES.items() if source.seeded)

# The <source>_suite keys run_pipeline takes for every source, and those each
# fetcher reads. A key outside them is refused: byoc and fabricated_data would
# run a misspelt key on the default it meant to change, and clustbench would
# fail every dataset on it. mdcgen is not listed: its other keys go on to
# mdcgenpy.
SUITE_KEYS = ("batteries", "datasets", "seed")
FETCHER_SUITE_KEYS: Final[Mapping[str, tuple[str, ...]]] = {
    key: tuple(source.suite_keys) for key, source in SOURCES.items()
    if source.suite_keys is not None}

# What each kind of setting accepts, as the command checks it after loading.
_KINDS: Final[Mapping[Kind, tuple[str, Callable[[Any], bool]]]] = {
    "text": ("text", lambda v: isinstance(v, str)),
    "path": ("a folder path", lambda v: isinstance(v, (str, os.PathLike))),
    "flag": ("true or false", lambda v: isinstance(v, (bool, np.bool_))),
    "whole": ("a whole number", _is_int),
    "count": ("a whole number of 1 or more", lambda v: _is_int(v) and v >= 1),
    "names": ("a column name or a list of column names",
              lambda v: isinstance(v, str) or (isinstance(v, (list, tuple))
                                               and all(isinstance(x, str) for x in v))),
}

# Codes judged against one dataset's K, ids or features: that dataset is
# skipped and the run goes on.
PER_DATASET_CODES = (102, 105, 119, 125, 127, 133)

# Display names for the run folder, plot titles and summaries, capitalized apart
# from the data_source keys.
SOURCE_DISPLAY: Final[Mapping[str, str]] = {
    key: source.display for key, source in SOURCES.items()}


def _summary_txt(friendly: str, context: DatasetContext, generator: LabelGenerator,
                 gt_col: str | None, label_results: list[dict[str, Any]],
                 seed_lines: list[str], pair_lines: list[str] | None = None,
                 feature_lines: list[str] | None = None) -> str:
    """The text of the one txt per dataset: the configuration used, the seeds that reproduce it
    (a drawn seed is otherwise only in the log), which features carry cluster
    structure where the source records it, the reachable pair MCC under
    scope 'pair', the MCC/ARI shown on the plots, and per label what each
    assignment_matrix row and competing_noise entry placed and what target_metric
    reached."""
    gt_disp = gt_col if gt_col else "(none)"
    clm_config = generator.clm_config
    out = [
        f"Source : {friendly} ({context.source})",
        f"Dataset: {context.battery}/{context.dataset}",
        f"Rows   : {context.n_rows}",
        # The first columns of the CSV; the tags follow them without a mark.
        f"Features: {len(context.features.columns)}",
        f"Ground-truth labeling: {generator.source_labeling}  ->  {gt_disp}",
        "",
        "===== Seeds =====",
        *seed_lines,
        "",
        "===== CLM label configuration =====",
        # The standard library, so the summary reads the same whatever is installed.
        json.dumps(plain(clm_config), indent=2, ensure_ascii=False, default=str)
        if clm_config else "(legacy noise mode, no clm_label config)",
        "",
    ]
    if feature_lines:
        out += ["===== Features =====", *feature_lines, ""]
    if pair_lines:
        out += [*pair_lines, ""]
    out.append("===== Results (identical to each plot's subtitle) =====")
    if len(label_results) < generator.n_labels:
        out.append(f"{len(label_results)} of {generator.n_labels} labels written: the next "
                   "one was refused, see the run's log.")
    if not label_results:
        out.append("(no generated labels)")
    for i, r in enumerate(label_results):
        if r["mcc"] is not None:
            out.append(f"{r['name']}:  MCC = {r['mcc']:.3f}   ARI = {r['ari']:.3f}   (vs {gt_disp})")
        else:
            out.append(f"{r['name']}:  (no ground-truth labeling to compare against)")
        out.append(f"    seed = {generator.seed_for(i)}")
        out.append(f"    label counts = {r['counts']}")
        report = r.get("report") or {}
        out += [f"    {line}" for line in _placed_lines(report)]
        if "type" in report:
            out += [f"    {line}" for line in _target_lines(report)]
    return "\n".join(out) + "\n"


def _is_plain_name(name) -> bool:
    """Return whether `name` can be used as a single path component.

    Battery and dataset names are used to READ (byoc resolves
    `input_dir/<dataset>.csv`) and to WRITE (`csv/<source>-<battery>-<dataset>.csv`),
    so a separator or a `..` in one reaches outside the folders the configuration
    declared. The registry sources filter their names against a known list and are
    safe by construction.
    """
    text = str(name)
    if not text or text in (".", ".."):
        return False
    # A separator or a drive letter is what every absolute or traversing form has
    # in common, on both POSIX and Windows.
    return not ("/" in text or "\\" in text or ":" in text)


def _drop_path_shaped_names(jobs: list[tuple[Any, Any]]) -> list[tuple[Any, Any]]:
    """Filter out jobs whose battery or dataset name is not a plain name."""
    kept = []
    for battery, dataset in jobs:
        offenders = [repr(n) for n in (battery, dataset) if not _is_plain_name(n)]
        if offenders:
            log.error(
                f"Skipping {battery}/{dataset}: {', '.join(offenders)} is not a plain "
                "name. Battery and dataset names are used to build file paths, so a "
                "name containing '/', '\\', ':' or '..' would read or write outside "
                "the configured input and output folders. Give the file stem only, "
                "without any directory part."
            )
            continue
        kept.append((battery, dataset))
    return kept


def _configured_cluster_ids(clm_config: dict[str, Any]) -> list[Any]:
    """Cluster ids the configuration itself names."""
    mode = clm_config.get("matching_mode")
    # A block of the wrong shape names no ids here; the engine refuses it ([CLM-141]).
    if mode == "single":
        sm = clm_config.get("single_match") or {}
        return [sm["cluster"]] if isinstance(sm, Mapping) and "cluster" in sm else []
    if mode == "custom":
        # A clusters value that is not a list is left to [CLM-141] in _check_pair.
        matrix = clm_config.get("assignment_matrix")
        return [k for row in (matrix if isinstance(matrix, (list, tuple)) else [])
                if isinstance(row, Mapping) and isinstance(row.get("clusters"), (list, tuple))
                for k in row["clusters"]]
    return []


def _precheck_matching_ids(source: Source, jobs: list[tuple[str, str]],
                           fetch_kwargs: dict[str, Any],
                           clm_config: dict[str, Any] | None) -> None:
    """Check all selected datasets before writing output when the source exposes cluster IDs."""
    # Without cluster_ids, [CLM-105] is judged per dataset as it is labelled.
    peek = source.cluster_ids
    if peek is None:
        return
    # A clm_label that is not a mapping is left to the engine ([CLM-141]).
    if not clm_config or not isinstance(clm_config, Mapping):
        return

    # [CLM-104] bounds labels by num_classes: dataset-independent, so it is
    # checked before anything that depends on a dataset.
    try:
        validate_matching_ids(clm_config, _configured_cluster_ids(clm_config))
    except (ValueError, TypeError) as e:
        # An uncoded one is reported by run_single, with its type.
        if getattr(e, "code", None) is not None:
            log.critical(f"Configuration error, aborting run: {e}", extra=_coded(e))
        raise

    failures = []
    for battery, dataset in jobs:
        ids = peek(battery, dataset, **fetch_kwargs)
        if ids is None:
            continue
        try:
            validate_matching_ids(clm_config, ids)
        except ValueError as e:
            failures.append((f"{battery}/{dataset}", e))

    if not failures:
        return
    for tag, error in failures:
        log.critical(f"{tag}: {error}", extra=_coded(error))
    log.critical(
        f"{len(failures)} of {len(jobs)} {source.display} dataset(s) do not contain the cluster "
        "ids this configuration matches on. Aborting before any output is written; "
        "every offending dataset is listed above."
    )
    raise failures[0][1]


def _not_a_mapping(key: str, section: object, example: str) -> str | None:
    """The message for a config section that is not a mapping, or None. A section
    written with no value is absent; false, 0, "" and [] are not mappings."""
    if section is None or isinstance(section, Mapping):
        return None
    return f"'{key}' must be a mapping of settings such as '{example}', got {section!r}."


_RESOLVED_HEADER = (
    "# The configuration this run read, written by clmsynth {version}: every key with\n"
    "# its value or its default, seeds as numbers, and the datasets that ran. Keys the\n"
    "# run never read, or read and ignored, are left out. Running this file repeats the run.\n"
)


def _write_resolved_config(path: Path, resolved: Mapping[str, Any]) -> None:
    """Written in the format of `path`, as load_config reads it. Best-effort, like
    the plots: the CSVs are the deliverable, so a record that cannot be written is
    reported and the run goes on."""
    try:
        data = plain(resolved)
        if is_json(path):
            text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
        else:
            yaml = import_optional_dependency("yaml", "Writing it")
            text = _RESOLVED_HEADER.format(version=__version__) + yaml.safe_dump(
                data, sort_keys=False, default_flow_style=False, allow_unicode=True)
        write_text_atomic(path, text)
    except Exception as e:
        # A full disk, PyYAML missing, or a value no writer represents, which a
        # dict run can pass.
        log.error(f"Could not write the resolved config '{path}': {e}")
        return
    log.info(f"Saved resolved config: {path}")


def _file_key(job: tuple[Any, Any]) -> tuple[str, str]:
    """The files a job reads and writes go by its names as text, and on Windows in
    any case, as a batch compares configs."""
    return os.path.normcase(str(job[0])), os.path.normcase(str(job[1]))


def _one_job_per_file(jobs: list[tuple[Any, Any]]) -> list[tuple[Any, Any]]:
    """Jobs spelled differently that name one file, such as byoc's 1 and "1": the
    first runs, once."""
    kept: dict[tuple[str, str], tuple[Any, Any]] = {}
    for job in jobs:
        first = kept.setdefault(_file_key(job), job)
        if first is not job:
            log.warning(f"{job[0]}/{job[1]!r} names the same file as "
                        f"{first[0]}/{first[1]!r}; it runs once.")
    return list(kept.values())


def _resolve_jobs(source: str, batteries: list[str], datasets_cfg,
                  fetch_kwargs: dict[str, Any]) -> list[tuple[Any, Any]]:
    """(battery, dataset) pairs to run."""
    if any(is_heavy(source, b) for b in batteries):
        log.warning(f"Selection includes a heavy '{source}' battery: expect long fetch/generation times.")

    named = _drop_path_shaped_names(
        [(b, d) for b in batteries for d in get_datasets_for_battery(source, b, datasets_cfg)])
    # As a batch does with a config named twice.
    jobs = list(dict.fromkeys(named))
    for battery, dataset in jobs:
        if named.count((battery, dataset)) > 1:
            log.warning(f"'{battery}/{dataset}' is named more than once; it runs once.")
    if len({_file_key(job) for job in jobs}) < len(jobs):
        jobs = _one_job_per_file(jobs)
    log.info(f"Resolved {len(jobs)} dataset(s) across {len(batteries)} batter(y/ies) from source '{source}'.")
    if fetch_kwargs:
        log.info(f"Extra fetch kwargs forwarded to '{source}': {fetch_kwargs}")

    describe = SOURCES[source].describe
    if describe is not None:
        log.info(describe(**fetch_kwargs))
    return jobs


def _precheck_clm_config(generator: LabelGenerator) -> None:
    """The labelling's checks on clm_label that need no dataset, run before any
    dataset is fetched. A refusal stops the run as it would at the first dataset;
    its warnings come with each label. An uncoded error is left to the per-dataset
    handling, which reports it."""
    try:
        generator.check()
    except Exception as e:
        if getattr(e, "code", None) is None:
            return
        log.critical(f"Configuration error, aborting run: {e}", extra=_coded(e))
        raise


def _label_dataset(context: DatasetContext, generator: LabelGenerator) -> None:
    """Labels stop at the first that fails for this dataset; the ones before it
    stay attached."""
    error: Exception
    try:
        generator.apply(context)
        return
    except MissingConfigKey:
        raise
    except (KeyError, InfeasibleAllocationError) as e:
        error = e
    except ValueError as e:
        # [CLM-120] is judged against THIS dataset's cluster sizes: the same
        # config can fit the next dataset, so it skips the label, not the run.
        if getattr(e, "code", None) != 120:
            raise
        error = e
    # Each label has its own seed, so a later one can fail where the first fitted.
    written = len(context.generated_labels)
    after = f" after {written} of {generator.n_labels} labels" if written else ""
    log.error(f"Skipping label generation for {context.battery}/{context.dataset}{after}: "
              f"{error}", extra=_coded(error))


def _placed_lines(report: Mapping[str, Any]) -> list[str]:
    """What each assignment_matrix row and competing_noise entry placed, for the
    summary txt, beside the points it asks for. Under target_metric scope 'global'
    the rows ask at the solved level, alpha."""
    lines = []
    if report.get("assignment_matrix"):
        lines.append("assignment_matrix placed:")
        for i, row in enumerate(report["assignment_matrix"]):
            level = (f"alpha {report['alpha']:.4f}" if "alpha" in report
                     else f"recall_target {row['recall_target']}")
            lines.append(f"  row {i}: clusters {row['clusters']} -> label {row['label']}, "
                         f"{level}: {row['placed']} points (asks {round(row['asks'], 2)})")
    if report.get("competing_noise"):
        lines.append("competing_noise placed:")
        for i, entry in enumerate(report["competing_noise"]):
            lines.append(f"  entry {i}: cluster {entry['cluster']} -> label {entry['label']}, "
                         f"share {entry['share']}: {entry['placed']} points "
                         f"(asks {round(entry['asks'], 2)})")
    return lines


def _target_lines(report: Mapping[str, Any]) -> list[str]:
    """What a label's target_metric run reported, for the summary txt: the
    request, the delivered value, and under scope 'global' the highest value the
    search found and the size ceiling of the label counts."""
    kind = report["type"]
    lines = [(f"target_metric = {kind} {report['requested']} requested, "
              f"{report['achieved']:.4f} achieved (scope {report['scope']})")]
    if report["scope"] != "global":
        return lines
    lines.append(f"highest found = {report['highest']:.4f} (alpha {report['highest_alpha']:.4f})")
    ceiling = report["ceiling"]
    if ceiling is None:
        lines.append("size ceiling  = none: the label counts can move (spillover_rule "
                     "'uniform'/'concentrated')")
    elif kind == "mcc":
        lines.append(f"size ceiling  = {ceiling:.4f} (no labeling with these label counts "
                     "scores higher)")
    else:
        lines.append(f"size bound    = {ceiling:.4f} (no labeling with these label counts "
                     "scores higher; not always reached)")
    return lines


def _pair_range_lines(clm_config, final_df: pd.DataFrame, gt_col: str | None) -> list[str]:
    """The reachable pair MCC under target_metric scope 'pair', for the summary
    txt, under its own heading.

    It depends only on N and the size of the single_match cluster, so it is
    reported whether or not the label was generated or met its target.
    The plot box leaves it out.
    """
    if not isinstance(clm_config, Mapping) or gt_col is None:
        return []
    tm, sm = clm_config.get("target_metric"), clm_config.get("single_match")
    if (clm_config.get("matching_mode") != "single" or not isinstance(tm, Mapping)
            or tm.get("scope", "global") != "pair" or tm.get("type") != "mcc"
            or not isinstance(sm, Mapping) or "cluster" not in sm
            or isinstance(sm["cluster"], bool)):
        return []
    try:
        n_k = int((final_df[gt_col] == sm["cluster"]).sum())
    except (TypeError, ValueError):  # an id of the wrong shape, refused as [CLM-141]
        return []
    if n_k < 1:
        return []
    phi_min, phi_max = pair_reachable_range(len(final_df), n_k)
    line = (f"cluster {sm['cluster']}, label {sm.get('label')}: "
            f"[{phi_min:.4f}, {phi_max:.4f}]   (N = {len(final_df)}, cluster size = {n_k})")
    return ["===== Reachable pair MCC (target_metric scope: pair) =====", line]


def _written_this_run(csv_path: Path, written: Mapping[Path, str]) -> str | None:
    """The dataset this run wrote `csv_path` for, or None. Compared as files, not
    names: on a case-insensitive disk two names spelled differently open one file."""
    for path, job in written.items():
        with contextlib.suppress(OSError):
            if os.path.samefile(csv_path, path):
                return job
    return None


def _write_dataset(context: DatasetContext, generator: LabelGenerator,
                   csv_dir: Path, png_dir: Path, txt_dir: Path,
                   render_plots: bool, seed_lines: list[str],
                   feature_lines: list[str] | None = None, *,
                   written: dict[Path, str]) -> bool:
    """CSV, summary and plots for one dataset; `written` maps the CSVs this run
    wrote to their datasets. False, with the reason logged, when its CSV is one of
    them."""
    source, battery, dataset = context.source, context.battery, context.dataset
    stem = f"{source}-{battery}-{dataset}"
    csv_path = csv_dir / f"{stem}.csv"
    txt_path = txt_dir / f"{stem}.txt"
    # Never so in a fresh run folder.
    if csv_path.exists():
        earlier = _written_this_run(csv_path, written)
        if earlier is not None:
            log.error(f"Skipping {battery}/{dataset}: its CSV '{csv_path}' is the file this "
                      f"run already wrote for {earlier}; writing it would replace that "
                      "dataset's CSV and summary.")
            return False

    final_df = context.to_dataframe()
    friendly = SOURCE_DISPLAY.get(source, source)
    plot_title = f"{friendly}: {battery}/{dataset}"
    gt_col = context.gt_column(generator.source_labeling)
    label_results = context.scores(generator.source_labeling)
    summary = _summary_txt(friendly, context, generator, gt_col, label_results, seed_lines,
                           pair_lines=_pair_range_lines(generator.clm_config, final_df, gt_col),
                           feature_lines=feature_lines)

    csv_dir.mkdir(parents=True, exist_ok=True)
    txt_dir.mkdir(parents=True, exist_ok=True)
    # Both or neither: a dataset whose summary fails counts as skipped, and an earlier
    # CSV and summary under these names stay as they were.
    write_all_then_replace([(csv_path, lambda tmp: final_df.to_csv(tmp, index=False)),
                            (txt_path, summary)])
    written[csv_path] = f"{battery}/{dataset}"
    log.info(f"Saved: {csv_path}")
    log.info(f"Saved summary: {txt_path}")

    if render_plots:
        # Deferred so --no-viz never imports matplotlib.
        from ._extras.visualization import render_dataset_plots

        render_dataset_plots(final_df, list(context.features.columns), png_dir, stem,
                             gt_col, generator.source_labeling, plot_title, label_results,
                             generator.clm_config)
    return True


def _aborts_run(e: ValueError, battery: str, dataset: str) -> bool:
    """Log the error; True for configuration-wide errors."""
    code = getattr(e, "code", None)
    if code in PER_DATASET_CODES:
        log.error(f"Skipping {battery}/{dataset}: {e}", extra=_coded(e))
        return False
    if code is not None and not isinstance(e, InfeasibleAllocationError):
        log.critical(f"Configuration error, aborting run: {e}", extra=_coded(e))
        return True
    log.error(f"Skipping {battery}/{dataset}: unexpected {type(e).__name__}: {e}")
    return False


def _resolve_seed(block: Mapping[str, Any], name: str) -> tuple[int, str]:
    """The seed to use and how it was decided, for the summary txt. 42 when the
    key is absent. A valueless key asks for a random seed: one integer is drawn
    and logged, so the run can be reproduced. (Passing None on would also be
    random, but nothing could reproduce it.)"""
    if "seed" not in block:
        return 42, "default; the key is absent"
    seed = block["seed"]
    if seed is None:
        seed = int(np.random.default_rng().integers(2 ** 31))
        log.warning(f"'{name}' has no value: using the randomly drawn seed {seed}. "
                    f"Set '{name}: {seed}' to reproduce this run.")
        return seed, "drawn at random; the key has no value"
    return seed, "set in the config"


def _check_keys(config: Mapping[str, Any], source: str) -> None:
    """[CLM-141] for a key the run does not read outside clm_label; `<source>_suite`'s
    are checked when the source lists them, and by the source's own check when it
    declares one."""
    takes = (frozenset((*SUITE_KEYS, *FETCHER_SUITE_KEYS[source]))
             if source in FETCHER_SUITE_KEYS else None)
    _check_config_keys(config, f"{source}_suite", takes)
    declared = SOURCES.get(source)
    suite = config.get(f"{source}_suite")
    if declared is not None and declared.suite_check is not None and isinstance(suite, Mapping):
        declared.suite_check(suite)


def _coded(e: BaseException) -> dict[str, int] | None:
    """The `extra` that carries a coded exception's code onto its log record."""
    code = getattr(e, "code", None)
    return None if code is None else {"clm_code": code}


def _wrong_type(where: str, value: Any, kind: Kind, lo: float | None = None,
                hi: float | None = None) -> str | None:
    """Why a setting's value is not of its kind or is out of its bounds, or None. An
    empty value passes: what it means is decided where it is read."""
    if value is None:
        return None
    description, accepts = _KINDS[kind]
    if accepts(value) and (lo is None or value >= lo) and (hi is None or value <= hi):
        return None
    bounds = (f" from {lo}" if lo is not None else "") + (f" up to {hi}" if hi is not None else "")
    return f"'{where}' must be {description}{bounds}, got {value!r}."


def _config_type_problems(config: Mapping[str, Any], source: str) -> list[str]:
    """The settings of the wrong kind or out of bounds: global_settings,
    label_generation and the source's suite keys. The clm_label block is the engine's
    to check, with its codes; a section that is not a mapping is refused first, by
    `_config_problems`."""
    found = []
    for section in ("global_settings", "label_generation"):
        block = config.get(section) or {}
        if isinstance(block, Mapping):
            found += [_wrong_type(path, block.get(path.partition(".")[2]), s.kind, s.lo, s.hi)
                      for path, s in SETTINGS.items()
                      if s.kind is not None and path.startswith(f"{section}.")]
    declared = SOURCES.get(source)
    suite = config.get(f"{source}_suite") or {}
    if declared is not None and isinstance(suite, Mapping):
        if declared.seeded:
            found.append(_wrong_type(f"{source}_suite.seed", suite.get("seed"), "whole",
                                     lo=SUITE_SEED_MIN))
        found += [_wrong_type(f"{source}_suite.{key}", suite.get(key), kind)
                  for key, kind in (declared.suite_keys or {}).items()]
    return [problem for problem in found if problem is not None]


def _config_problems(config: Mapping[str, Any], source: str) -> list[str]:
    """What a run refuses in a config before it reads a dataset, checked once by
    each entry point: the command before it makes a run folder, `run_pipeline`
    before `_run_datasets`. A section the run reads that is not a mapping, then a
    key it does not read ([CLM-141], raised), then a setting of the wrong kind or out
    of its bounds. An unused suite of any shape still runs."""
    shapes = [problem for key, example in (("global_settings", "data_source: byoc"),
                                           (f"{source}_suite", "batteries: all"),
                                           ("label_generation", "n_labels: 1"))
              if (problem := _not_a_mapping(key, config.get(key), example))]
    if shapes:
        return shapes
    _check_keys(config, source)
    return _config_type_problems(config, source)


def _announce_source(source: str) -> bool:
    """Logs the source's batteries; False, with an error, for a source that is not
    registered."""
    if source not in SOURCES:
        log.error(f"Unknown data_source '{source}'. Valid options: {list(SOURCES)}")
        return False
    print_battery_info(source)
    return True


# WSL serves its distributions' folders under these roots; they are not shares.
_WSL_ROOTS: Final = ("\\\\wsl$\\", "\\\\wsl.localhost\\")


def _names_a_share(value: str | os.PathLike[str]) -> bool:
    """Whether a Windows path opens a network share. Parsed only, never opened."""
    text = os.fspath(value).strip()
    drive = PureWindowsPath(text).drive
    if drive.endswith(":"):  # C:, \\?\C: and \\.\C: are local
        return False
    if drive:
        return not drive.lower().startswith(_WSL_ROOTS)
    # Windows hands a \??\ path to the system unchanged, so \??\UNC\ reaches a share;
    # Python reads it as a folder on the current drive.
    return text.replace("/", "\\").startswith("\\??\\")


def _network_path_problems(config: Mapping[str, Any], source: str) -> list[str]:
    """On Windows, the path settings that name a network share. Opening one signs
    Windows in to its host as the user, so the command refuses them before it opens
    anything."""
    if os.name != "nt":
        return []
    global_settings = config.get("global_settings")
    if not isinstance(global_settings, Mapping):
        global_settings = {}  # absent, or refused as not a mapping
    paths = [(path, global_settings.get(path.partition(".")[2]))
             for path, s in SETTINGS.items()
             if s.kind == "path" and path.startswith("global_settings.")]
    declared = SOURCES.get(source)
    suite = config.get(f"{source}_suite") or {}
    if declared is not None and isinstance(suite, Mapping):
        paths += [(f"{source}_suite.{key}", suite.get(key))
                  for key, kind in (declared.suite_keys or {}).items() if kind == "path"]
    return [f"'{where}' names a network share ('{value}'): opening it signs Windows in to "
            "that host as you. Run with --allow-network-paths if you trust it, or map the "
            "share to a drive letter and use that."
            for where, value in paths
            if isinstance(value, (str, os.PathLike)) and _names_a_share(value)]


def _with_closest(names: list[Any], known: list[Any]) -> str:
    """The names, quoted, each with the closest known one as a suggestion."""
    shown = []
    for name in names:
        close = difflib.get_close_matches(str(name), [str(k) for k in known], n=1)
        shown.append(f"'{name}'" + (f" (did you mean '{close[0]}'?)" if close else ""))
    return ", ".join(shown)


def _selection_problem(source: str, suite: Mapping[str, Any]) -> str | None:
    """Why `batteries` and `datasets` do not select datasets the source has, or None.
    Each is "all" or a list of names. Nothing chosen, a name the source lacks, a
    path-shaped name and a file the source does not find each refuse the run before
    its first dataset."""
    for key in ("batteries", "datasets"):
        value = suite.get(key)
        where = f"'{source}_suite.{key}'"
        if value is None or (isinstance(value, (str, list, tuple)) and not value):
            return f"{where} not set in config. Specify 'all' or an explicit list."
        if isinstance(value, str):
            if value != "all":
                # It would be iterated letter by letter.
                return f"{where} is the string {value!r}. Specify 'all' or a list, e.g. [{value}]."
        elif not isinstance(value, (list, tuple)):
            return f"{where} is {value!r}. Specify 'all' or a list of names."

    declared = SOURCES[source]
    batteries_cfg, datasets_cfg = suite["batteries"], suite["datasets"]
    has = list(declared.datasets)
    unknown = [] if batteries_cfg == "all" else [b for b in batteries_cfg if b not in has]
    if unknown:
        return (f"'{source}_suite.batteries' names {_with_closest(unknown, has)}, which "
                f"'{source}' does not have. It has: {', '.join(has)}.")
    batteries = has if batteries_cfg == "all" else list(batteries_cfg)
    where = f"'{source}_suite.datasets'"
    if declared.has_dataset is None:
        if datasets_cfg == "all":
            return None
        listed = [name for battery in batteries for name in declared.datasets[battery]]
        unknown = [d for d in datasets_cfg if d not in listed]
        if unknown:
            return (f"{where} names {_with_closest(unknown, listed)}, which the selected "
                    f"batter(y/ies) of '{source}' do not have.")
        return None

    # The source reads what the config names: it lists nothing ahead of time.
    if datasets_cfg == "all":
        return (f"{where} is 'all', but '{source}' has no list of its own. Name the file "
                "stems to read.")
    nested = [repr(d) for d in datasets_cfg if isinstance(d, (list, tuple, set, Mapping))]
    if nested:
        return (f"{where} holds {', '.join(nested)} where a name is expected. Give each "
                "file stem as one entry of the list.")
    shaped = [repr(d) for d in datasets_cfg if not _is_plain_name(d)]
    if shaped:
        return (f"{where} names {', '.join(shaped)}, not a plain name. A name is used to "
                "build file paths, so one containing '/', '\\', ':' or '..' would read or "
                "write outside the configured input and output folders. Give the file stem "
                "only, without any directory part.")
    kwargs = {k: v for k, v in suite.items() if k not in SUITE_KEYS}
    missing = [d for d in dict.fromkeys(datasets_cfg)
               if not any(declared.has_dataset(battery, d, **kwargs) for battery in batteries)]
    if missing:
        looked = f" {declared.describe(**kwargs)}" if declared.describe is not None else ""
        return (f"{where} names {', '.join(repr(d) for d in missing)}, which '{source}' does "
                f"not find.{looked}")
    return None


def run_pipeline(source: str, config: Mapping[str, Mapping[str, Any]], csv_dir: Path,
                 png_dir: Path, txt_dir: Path, render_plots: bool = True,
                 config_out: Path | None = None,
                 report: dict[str, int] | None = None, cache: bool = False) -> int:
    """Runs every configured dataset through fetch, label generation, and
    output writing. Returns the number of datasets processed without error.
    With `render_plots`, the plots are drawn when matplotlib is installed and
    skipped with one log line when it is not.
    With `config_out`, the config as the run read it is written there once the
    datasets and seeds are resolved, before the first dataset runs.
    With `report`, a run that reaches its datasets fills it with how many were
    `resolved`, written with all labels (`full`) or not all (`short`), and
    skipped by a per-dataset `[CLM-###]` code (`refused`); it stays empty when
    the config is refused first.
    A setting of the wrong kind or out of its bounds, in `global_settings` too, is
    logged and the run returns 0 before a seed is resolved or a dataset fetched.
    With `cache`, a clustbench or mdcgen dataset is read from the dataset cache
    when it is there and kept in it when fetched, as `dataset_sources.fetch` does; a
    cache folder the run cannot write is only read, and one it cannot make or read
    turns the cache off with one warning."""
    if not _announce_source(source):
        return 0
    try:
        problems = _config_problems(config, source)
    except ValueError as e:
        log.critical(f"Configuration error, aborting run: {e}", extra=_coded(e))
        raise
    for problem in problems:
        log.error(problem)
    if problems:
        return 0
    return _run_datasets(source, config, csv_dir, png_dir, txt_dir, render_plots,
                         config_out, report, cache)


def _run_datasets(source: str, config: Mapping[str, Mapping[str, Any]], csv_dir: Path,
                  png_dir: Path, txt_dir: Path, render_plots: bool,
                  config_out: Path | None, report: dict[str, int] | None,
                  cache: bool) -> int:
    """`run_pipeline` after its checks, for a registered source and a config
    `_config_problems` passed; it checks neither again. Private: its two callers
    check first, `run_pipeline` and the command's `run_single`."""
    # Read, never popped: the caller may reuse this config. Typed as a Mapping,
    # so a .pop() or assignment here is a mypy error.
    source_config = config.get(f"{source}_suite") or {}
    label_cfg = config.get("label_generation") or {}

    problem = _selection_problem(source, source_config)
    if problem:
        log.error(problem)
        return 0
    batteries_cfg, datasets_cfg = source_config["batteries"], source_config["datasets"]
    batteries = resolve_selection(source, batteries_cfg)
    seed_lines = []  # recorded in every dataset's summary txt
    if source in SEEDED_SOURCES:
        fetch_seed, fetch_how = _resolve_seed(source_config, f"{source}_suite.seed")
        seed_lines.append(f"{source}_suite.seed = {fetch_seed} ({fetch_how})")
    else:
        fetch_seed = 42  # passed to the fetcher, never read: nothing to draw or report

    # Every other key is forwarded straight to the fetcher as extra kwargs
    # (e.g. mdcgen's `compactness_factor`/`outliers`, fabricated_data's `n_samples`,
    # clustbench's `base_url`).
    fetch_kwargs = {k: v for k, v in source_config.items() if k not in SUITE_KEYS}

    label_seed, label_how = _resolve_seed(label_cfg, "label_generation.seed")
    generator = LabelGenerator.from_block(label_cfg, label_seed)

    seed_lines.append(
        f"label_generation.seed = {label_seed} ({label_how}); label i uses seed + i")

    jobs = _resolve_jobs(source, batteries, datasets_cfg, fetch_kwargs)
    if config_out is not None:
        _write_resolved_config(config_out, resolve_config(
            config, source, batteries, datasets_cfg, jobs,
            fetch_seed if source in SEEDED_SOURCES else None, fetch_kwargs, label_seed))
    # After the config is written, so a failed run kept with --keep-failed has it.
    # With no label to generate, clm_label is not read.
    if not (_is_int(generator.n_labels) and generator.n_labels <= 0):
        _precheck_clm_config(generator)
        _precheck_matching_ids(SOURCES[source], jobs, fetch_kwargs, generator.clm_config)
    if render_plots and not is_installed("matplotlib"):
        log.info(f"No plots: {not_installed_message('matplotlib', 'drawing them')}.")
        render_plots = False
    elif render_plots and (failure := import_failure("matplotlib.pyplot")) is not None:
        log.error(f"No plots: matplotlib is installed but cannot be imported "
                  f"({type(failure).__name__}: {failure}).")
        render_plots = False
    if cache:
        cache = dataset_cache.ready(SOURCES[source])

    n_full = 0
    n_short = 0
    n_refused = 0
    written: dict[Path, str] = {}

    for i, (battery, dataset) in enumerate(jobs, 1):
        # Every line until the next header is this dataset's: the engine's do not
        # name it.
        log.info(f"Dataset {i} of {len(jobs)}: {battery}/{dataset}")
        try:
            df = _fetch_from(SOURCES[source], battery, dataset, fetch_seed, fetch_kwargs, cache)
            if df is None:
                continue

            context = build_context(source, battery, dataset, df)

            # A dataset short of its labels is still written and processed.
            if generator.n_labels > 0:
                _label_dataset(context, generator)

            if not _write_dataset(context, generator, csv_dir, png_dir, txt_dir, render_plots,
                                  seed_lines, feature_lines=df.attrs.get(FEATURE_RECORD),
                                  written=written):
                continue
            if len(context.generated_labels) < generator.n_labels:
                n_short += 1
            else:
                n_full += 1
        except MissingConfigKey as e:
            # A required key with no default: no dataset can be labelled.
            log.critical(f"Configuration error, aborting run: {e}", extra=_coded(e))
            raise
        except ValueError as e:
            if _aborts_run(e, battery, dataset):
                raise
            if getattr(e, "code", None) in PER_DATASET_CODES:
                n_refused += 1
        except Exception as e:
            log.error(f"Skipping {battery}/{dataset}: unexpected {type(e).__name__}: {e}")

    # Path-shaped names never became jobs; they were reported at resolution.
    n_ok = n_full + n_short
    n_skipped = len(jobs) - n_ok
    if n_short or n_skipped:
        log.warning(f"Of the {len(jobs)} resolved dataset(s): {n_full} written with all "
                    f"labels, {n_short} written with not all labels, {n_skipped} skipped "
                    "(see the errors above).")
    if report is not None:
        report.update(resolved=len(jobs), full=n_full, short=n_short, refused=n_refused)
    return n_ok


def _exit_status(outcome: Mapping[str, int]) -> int:
    """0 when every dataset was written with all its labels, 3 when only some
    were; 2 when the config fits none (refused before its datasets, or each one
    refused by a code), 1 when nothing was written for another reason."""
    if not outcome.get("resolved"):
        return 2
    if outcome["full"] + outcome["short"] == 0:
        return 2 if outcome["refused"] == outcome["resolved"] else 1
    return 0 if outcome["full"] == outcome["resolved"] else 3


def run_single(config_path: str, render_plots: bool = True, keep_failed: bool = False,
               cache: bool = False, allow_network_paths: bool = False) -> int:
    """One config as one run folder. Returns the run's exit status: `_exit_status`,
    130 on Ctrl-C and 143 on SIGTERM. A run that wrote nothing leaves no folder,
    unless `keep_failed`. `cache` is `run_pipeline`'s. On Windows, a path setting
    that names a network share exits 2 before anything is opened, unless
    `allow_network_paths`."""
    log.info("Starting CLMSynth run.")

    try:
        config = load_config(config_path)
    except ConfigFileError as e:
        log.critical(str(e))
        return 2
    except OSError as e:
        # A file that exists and cannot be read, such as one without read access.
        log.critical(f"Cannot read the configuration file '{config_path}': {e.strerror or e}.")
        return 2
    except ImportError as e:
        log.critical(str(e))
        return 1
    global_settings = config.get("global_settings")
    if not isinstance(global_settings, Mapping):
        global_settings = {}  # absent, or refused below as not a mapping
    # An empty setting is absent.
    raw_source = global_settings.get("data_source")
    data_source = str(default("global_settings.data_source") if raw_source is None
                      else raw_source).lower()
    # Status 2 before anything is created, unless --keep-failed can write the raw config.
    early_error: ValueError | None = None
    problems: list[str] = []
    try:
        problems = _config_problems(config, data_source)
    except ValueError as e:
        early_error = e
    net_problems = [] if allow_network_paths else _network_path_problems(config, data_source)
    if early_error is None:
        problems += net_problems

    raw_output_dir = global_settings.get("output_dir")
    if raw_output_dir is None or raw_output_dir == "":
        raw_output_dir = default("global_settings.output_dir")
    can_keep = isinstance(raw_output_dir, (str, os.PathLike)) and not net_problems
    if (early_error is not None or problems) and not (keep_failed and can_keep):
        if early_error is not None:
            log.critical(f"Configuration file '{config_path}': {early_error}",
                         extra=_coded(early_error))
        for problem in problems:
            log.critical(f"Configuration file '{config_path}': {problem}")
        return 2
    if not isinstance(raw_output_dir, (str, os.PathLike)):
        log.critical(f"Configuration file '{config_path}': global_settings.output_dir must be "
                     f"a string, got {type(raw_output_dir).__name__}")
        return 2
    base_dir = Path(raw_output_dir)
    # Reporting where `output_dir` is (a configuration is a shareable artifact, see
    # SECURITY.md) rather than restricting.
    log.info(f"Output directory: '{resolved_for_report(base_dir)}'.")
    # An unknown source is refused once the run has its folder and log, and its name
    # may hold what a folder name cannot.
    shown = SOURCE_DISPLAY.get(data_source) or re.sub(r"[^\w.-]", "_", data_source)
    try:
        run_dir = build_run_dir(base_dir, shown)
    except (OSError, ValueError) as e:
        # No `[CLM-###]` code: where a run writes is a property of the file
        # layout, not of the labeling. Status 1, as for any folder that cannot be written.
        # ValueError is a path the system cannot take at all, such as a null character.
        blocker = None if isinstance(e, ValueError) else file_in_the_way(base_dir)
        if blocker is None:
            log.critical(f"Cannot create the output folder '{resolved_for_report(base_dir)}': {e}")
        else:
            log.critical(
                f"Cannot create the output folder '{resolved_for_report(base_dir)}': "
                f"'{resolved_for_report(blocker)}' is a file, not a folder. Rename or move "
                "that file, or set global_settings.output_dir to another folder."
            )
        return 1
    try:
        csv_dir, png_dir, info_dir = make_subfolders(run_dir)
        # The run's log and config sit in info/, named after the run folder.
        log_file = logging.FileHandler(info_dir / f"{run_dir.name}.log", encoding="utf-8")
    except OSError as e:
        log.critical(f"Cannot set up run folder '{resolved_for_report(run_dir)}': {e}")
        discard_failed_run(run_dir, keep_failed)
        return 1
    log_file.setFormatter(logging.Formatter(LOG_FORMAT))
    log_file.addFilter(SingleLineFilter())

    # Not a copy of the file: the config as the run read it, written by
    # _run_datasets in the format of the file it was given, which is the user's
    # to keep and share.
    config_file = info_dir / f"{run_dir.name}{'.json' if is_json(config_path) else '.yaml'}"

    exit_code = 0
    outcome: dict[str, int] = {}
    with sigterm_raises():
        try:
            # Added inside the try whose finally removes it.
            logging.getLogger().addHandler(log_file)
            # Ties the folder, named by time and source only, to the config that made it.
            log.info(run_line(run_dir.name, resolved_for_report(config_path)))
            # In the run's log only: the seeds reproduce on a numpy that draws the same
            # stream, and the console's lines do not change with the numpy installed.
            log_file.handle(log.makeRecord(log.name, logging.INFO, __file__, 0,
                                           f"numpy {np.__version__}", (), None))
            if not render_plots:
                log.info("Plot rendering is off: png/ stays empty and matplotlib is "
                         "never imported.")
            if early_error is not None or problems:
                _write_resolved_config(config_file, config)
                if early_error is not None:
                    log.critical(f"Configuration file '{config_path}': {early_error}",
                                 extra=_coded(early_error))
                for problem in problems:
                    log.critical(f"Configuration file '{config_path}': {problem}")
                exit_code = 2
            else:
                # Checked above, before the folder: not again.
                n_ok = (_run_datasets(data_source, config, csv_dir, png_dir, info_dir,
                                      render_plots, config_file, outcome, cache)
                        if _announce_source(data_source) else 0)
                exit_code = _exit_status(outcome)
                if keep_failed and exit_code not in (0, 3) and not config_file.exists():
                    _write_resolved_config(config_file, config)
                if n_ok == 0:
                    log.error("No datasets were successfully processed.")
                else:
                    log.info(f"Pipeline ready. {n_ok} dataset(s) processed. "
                             f"Output folder: '{run_dir}'.")
        except (ValueError, TypeError, MissingConfigKey) as e:
            # A coded [CLM-1xx] or [CLM-2xx] configuration error was logged at
            # CRITICAL where _run_datasets re-raised it. An uncoded one is a malformed
            # config value that reached an operator, and is reported here.
            if getattr(e, "code", None) is None:
                log.critical(f"Configuration error, aborting run: {type(e).__name__}: {e}")
            exit_code = 2
        except KeyboardInterrupt:
            log.warning("Interrupted; stopping.")
            exit_code = 130
        except Terminated:
            log.warning("Terminated; stopping.")
            exit_code = 143
        except Exception:
            # Reported with its traceback; the run still ends as any failed run does.
            log.critical("Unexpected error, aborting run.", exc_info=True)
            exit_code = 1
        finally:
            # Closed before the folder can be removed: Windows keeps an open file.
            logging.getLogger().removeHandler(log_file)
            log_file.close()

    if exit_code not in (0, 3):
        discard_failed_run(run_dir, keep_failed)
    return exit_code
