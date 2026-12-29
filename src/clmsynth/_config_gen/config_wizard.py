# SPDX-License-Identifier: MIT
# _config_gen/config_wizard.py
"""
Configuration Generator (CLI wizard).
    clmsynth-wizard      (or python -m clmsynth._config_gen.config_wizard)

Run as a module, not as a file.
"""

import argparse
import json
import math
import subprocess
import sys
from collections.abc import Mapping
from fractions import Fraction
from pathlib import Path
from typing import Any, Final

from .._utils.compat import import_optional_dependency, is_installed
from .._utils.write_files import resolved_for_report as _resolved_or_raw
from .._utils.write_files import write_text_atomic
from ..byoc_source import DEFAULT_INPUT_DIR
from ..config_tree import _max_dirichlet_alpha, applies
from ..dataset_sources import SOURCE_DATASETS, SOURCE_METADATA, SOURCES, is_heavy
from .questions import SCHEMA

# Windows' MAX_PATH.
_MAX_PATH = 260


def _save_config(config: dict[str, Any], out: str) -> str:
    """Write the config, creating its folder: JSON for a .json path, else YAML."""
    if out.lower().endswith(".json"):
        text = json.dumps(config, indent=2, ensure_ascii=False) + "\n"
    else:
        import yaml
        text = yaml.dump(config, sort_keys=False, default_flow_style=False)
    try:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        write_text_atomic(out, text)
    except (OSError, ValueError) as exc:
        print(f"\n  Could not save to '{out}': {exc}")
        print("  Your answers follow, so nothing is lost:\n")
        print(text)
        raise SystemExit(1) from None
    return out


_SUFFIXES: Final[Mapping[str, tuple[str, ...]]] = {"yaml": (".yaml", ".yml"), "json": (".json",)}


def _config_path(out: str, fmt: str) -> str:
    """`out` with the suffix of `fmt`. A config suffix of the other format is
    replaced, never kept beside it, so the file is never cfg.json.yaml."""
    suffix = Path(out).suffix.lower()
    if suffix in _SUFFIXES[fmt]:
        return out
    if suffix in _SUFFIXES["yaml"] + _SUFFIXES["json"]:
        out = out[:-len(suffix)]
    return f"{out}.{fmt}"


# --------------------------------------------------------------------------- #
# Input helpers: each explains, shows a [default], and re-asks on bad input.
# --------------------------------------------------------------------------- #

def _explain(text):
    if text:
        print("\n" + text)


def _read(prompt, default) -> str:
    suffix = f" [{default}]" if default not in (None, "") else ""
    raw = input(f"  {prompt}{suffix}: ").strip()
    if raw:
        return raw
    return "" if default is None else str(default)


def ask_str(prompt, default=None, explain=None) -> str:
    """Asks for a non-empty string."""
    _explain(explain)
    while True:
        v = _read(prompt, default)
        if v:
            return v
        print("    (a value is required)")


def ask_int(prompt, default=None, minv=None, maxv=None, explain=None) -> int:
    """Asks for a whole number, optionally bounded by `minv` and/or `maxv`."""
    _explain(explain)
    while True:
        v = _read(prompt, default)
        try:
            i = int(v)
        except ValueError:
            print("    (enter a whole number)")
            continue
        if minv is not None and i < minv:
            print(f"    (must be at least {minv})")
            continue
        if maxv is not None and i > maxv:
            print(f"    (must be at most {maxv})")
            continue
        return i


def ask_float(prompt, default=None, lo=None, hi=None, explain=None, lo_strict=False) -> float:
    """Asks for a number with optional bounds. `lo_strict` makes the lower bound
    exclusive, as required for Dirichlet `alpha` to avoid division by zero."""
    _explain(explain)
    while True:
        v = _read(prompt, default)
        try:
            f = float(v)
        except ValueError:
            print("    (enter a number)")
            continue
        # float() accepts 'nan' and 'inf', and NaN fails no bound check.
        if not math.isfinite(f):
            print("    (enter a finite number)")
            continue
        below = lo is not None and (f <= lo if lo_strict else f < lo)
        if below or (hi is not None and f > hi):
            print(f"    (must be {_bound_text(lo, hi, lo_strict)})")
            continue
        return f


def _bound_text(lo, hi, lo_strict=False) -> str:
    """Format the supplied bounds."""
    over = "greater than" if lo_strict else "at least"
    if lo is not None and hi is not None:
        return f"between {lo} and {hi}" if not lo_strict else f"{over} {lo} and at most {hi}"
    if lo is not None:
        return f"{over} {lo}"
    return f"at most {hi}"


def ask_bool(prompt, default=True, explain=None) -> bool:
    """Asks a yes/no question."""
    _explain(explain)
    while True:
        v = _read(prompt + " (yes/no)", "yes" if default else "no").lower()
        if v in ("y", "yes"):
            return True
        if v in ("n", "no"):
            return False
        print("    (answer yes or no)")


def ask_choice(prompt, choices: tuple[str, ...], default=None, explain=None) -> str:
    """Asks to pick one of `choices`, by number or by name."""
    _explain(explain)
    for i, c in enumerate(choices, 1):
        print(f"    {i}) {c}")
    while True:
        v = _read(prompt, default)
        if v in choices:
            return v
        # isdecimal, not isdigit, which is true for a superscript 2 that int() refuses.
        if v.isdecimal() and 1 <= int(v) <= len(choices):
            return choices[int(v) - 1]
        print(f"    (choose 1-{len(choices)} or type the name)")


def _parse_ids(raw: str) -> list[int] | None:
    """Comma-separated cluster ids, which are integers; None if one is not."""
    try:
        return [int(tok) for tok in raw.split(",") if tok.strip()]
    except ValueError:
        return None


def ask_cluster_ids(prompt, explain=None) -> list[int]:
    """Asks for one or more cluster ids, re-asking on empty input.
    """
    _explain(explain)
    while True:
        ids = _parse_ids(input(f"  {prompt}: "))
        if ids:
            return ids
        print("    (cluster ids are integers, such as 0, 1, 2)" if ids is None
              else "    (at least one cluster id is required)")


def ask_cluster_id(prompt, explain=None):
    """Asks for exactly ONE cluster id, re-asking when several are given."""
    while True:
        ids = ask_cluster_ids(prompt, explain)
        if len(ids) == 1:
            return ids[0]
        print("    (one cluster id is asked here)")
        explain = None


def ask_ints(prompt, explain=None, minv=None, maxv=None, allow_empty=False) -> list[int]:
    """Asks for a comma-separated list of whole numbers (e.g. label ids)."""
    _explain(explain)
    while True:
        raw = input(f"  {prompt} (comma-separated): ").strip()
        if allow_empty and not raw:
            return []
        try:
            vals = [int(x) for x in raw.split(",") if x.strip()]
        except ValueError:
            print("    (enter whole numbers separated by commas)")
            continue
        if not vals:
            print("    (at least one value is required)")
            continue
        if any((minv is not None and v < minv) or (maxv is not None and v > maxv)
               for v in vals):
            print(f"    (each value must be {_bound_text(minv, maxv)})")
            continue
        return vals


def ask_floats(prompt, explain=None) -> list[float]:
    """Asks for a comma-separated list of numbers."""
    _explain(explain)
    while True:
        raw = input(f"  {prompt} (comma-separated): ").strip()
        try:
            vals = [float(x) for x in raw.split(",") if x.strip()]
        except ValueError:
            print("    (enter numbers separated by commas)")
            continue
        if not all(math.isfinite(x) for x in vals):
            print("    (enter finite numbers)")
            continue
        if vals:
            return vals
        print("    (at least one value is required)")


def ask_strs(prompt, explain=None) -> list[str]:
    """Comma-separated list of names."""
    _explain(explain)
    while True:
        raw = input(f"  {prompt} (comma-separated): ")
        vals = [s.strip() for s in raw.split(",") if s.strip()]
        if vals:
            return vals
        print("    (at least one name is required)")


def ask_selection(prompt, options, default=None, explain=None):
    """Picks by number, name, or 'all'."""
    _explain(explain)
    while True:
        raw = _read(prompt, default)
        if raw == "all":
            return "all"
        picked, unknown = [], []
        for tok in raw.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if tok.isdecimal() and 1 <= int(tok) <= len(options):
                picked.append(options[int(tok) - 1])
            elif tok in options:
                picked.append(tok)
            else:
                unknown.append(tok)
        if unknown:
            print(f"    (not in this group: {', '.join(unknown)})")
            continue
        if picked:
            return picked
        print(f"    (choose 1-{len(options)}, name(s), or 'all')")


def ask_from(key, **override):
    """Drives the schema question named `key` through the matching prompt helper.
    Prompt, explain text, default, bounds and choices come from `questions.SCHEMA`.
    """
    q = SCHEMA[key]
    prompt = override.get("prompt", q.prompt)
    default = override.get("default", q.default)
    explain = override.get("explain", q.explain)
    if q.kind == "str":
        return ask_str(prompt, default, explain=explain)
    if q.kind == "int":
        return ask_int(prompt, default, minv=override.get("minv", q.lo),
                       maxv=override.get("maxv", q.hi), explain=explain)
    if q.kind == "float":
        return ask_float(prompt, default, lo=override.get("lo", q.lo),
                         hi=override.get("hi", q.hi), explain=explain, lo_strict=q.lo_strict)
    if q.kind == "bool":
        return ask_bool(prompt, default, explain=explain)
    if q.kind == "choice":
        assert q.choices is not None  # every "choice" question in questions.SCHEMA lists them
        return ask_choice(prompt, q.choices, default, explain=explain)
    if q.kind == "int_list":
        return ask_ints(prompt, explain=explain, minv=override.get("minv", q.lo),
                        maxv=override.get("maxv", q.hi), allow_empty=override.get("allow_empty", False))
    if q.kind == "float_list":
        return ask_floats(prompt, explain=explain)
    if q.kind == "str_list":
        return ask_strs(prompt, explain=explain)
    if q.kind == "selection":
        return ask_selection(prompt, override["options"], default, explain=explain)
    if q.kind == "id":
        return ask_cluster_id(prompt, explain=explain)
    if q.kind == "ids":
        return ask_cluster_ids(prompt, explain=explain)
    raise ValueError(f"unknown question kind {q.kind!r} for {key!r}")  # pragma: no cover


def _worst_case_path_len(gs, source, suite) -> int:
    """Length of the longest file a run of this config could write:

        <output_dir>/YYYYMMDD_HHMMSS_<Source>/png/<source>-<battery>-<dataset>-Cluster_0.png

    Plot names are the longest and so cross Windows' MAX_PATH. The source key
    stands in for its display name, which is never longer."""
    base = len(str(Path(gs["output_dir"]).resolve()))
    run_stem = f"YYYYMMDD_HHMMSS_{source}"
    batteries = suite.get("batteries")
    if batteries == "all" or batteries is None:
        batteries = list(SOURCE_DATASETS.get(source, {}).keys())
    datasets = suite.get("datasets")
    if datasets == "all":
        names = [d for b in batteries for d in SOURCE_DATASETS.get(source, {}).get(b, [])]
    elif isinstance(datasets, list):
        names = datasets
    else:
        names = []
    longest_ds = max((str(n) for n in names), key=len, default="dataset")
    longest_bat = max((str(b) for b in batteries), key=len, default="battery")
    leaf = f"png/{source}-{longest_bat}-{longest_ds}-Cluster_0.png"
    return base + 1 + len(run_stem) + 1 + len(leaf)


def _warn_if_paths_may_be_too_long(gs, source, suite) -> None:
    """Warns, before anything is written, if the deepest output path could pass
    Windows' MAX_PATH. A warning, not a refusal: the path is legitimate on other
    platforms, and on Windows with long-path support enabled."""
    try:
        total = _worst_case_path_len(gs, source, suite)
    except Exception:  # best-effort guidance, never blocks the wizard
        return
    if total > _MAX_PATH:
        print(f"\n  Note: the longest file this run could write is about {total} characters,\n"
              f"  past Windows' {_MAX_PATH}-character path limit. Plots (.png) have the longest\n"
              "  names and would fail first, while CSV and TXT still succeed. Shorten\n"
              "  'output_dir' or move it nearer the drive root to stay under the limit.")


def section(title) -> None:
    """Prints a banner separating the wizard's numbered sections."""
    print("\n" + "=" * 62 + f"\n{title}\n" + "=" * 62)


def _peek_cluster_count(suite):
    """Best-effort: read the first CSV and count clusters, to guide the user
    (e.g. so 'perfect' mode gets the right number of labels). Silent on failure."""
    try:
        import pandas as pd
        name = (suite.get("datasets") or [None])[0]
        idir = suite.get("input_dir")
        path = Path(idir or DEFAULT_INPUT_DIR) / f"{name}.csv"
        col = suite.get("cluster_column")
        return int(pd.read_csv(path, usecols=[col])[col].nunique())
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# 1. Data source
# --------------------------------------------------------------------------- #

def build_source():
    """Wizard section 1: choose the data source and its suite settings."""
    section("1. Data source, where the clusters come from")
    source = ask_from("global_settings.data_source")
    gs = {"data_source": source, "output_dir": ask_from("global_settings.output_dir")}
    suite = _byoc_suite() if source == "byoc" else _registry_suite(source)
    _warn_if_paths_may_be_too_long(gs, source, suite)
    known_k = _peek_cluster_count(suite) if source == "byoc" else None
    return source, gs, suite, known_k


def _byoc_suite():
    """The byoc suite. A stem with a folder part and a tag that is the cluster
    column are asked again: every run refuses them. No seed: byoc reads a file."""
    input_dir = ask_from("byoc_suite.input_dir")
    while True:
        datasets = ask_from("byoc_suite.datasets")
        shaped = [d for d in datasets
                  if "/" in d or "\\" in d or ":" in d or d in (".", "..")]
        if not shaped:
            break
        print(f"    ({', '.join(shaped)}: give the file stem only, without a folder)")
    cluster_column = ask_from("byoc_suite.cluster_column")
    tags = []
    if ask_from("byoc_suite.tag_columns._enabled"):
        while True:
            tags = ask_from("byoc_suite.tag_columns")
            if cluster_column not in tags:
                break
            print(f"    ('{cluster_column}' is the cluster column, and cannot be carried "
                  "as a tag too)")
    standardize = ask_from("byoc_suite.standardize")
    suite = {"batteries": ["local"], "input_dir": input_dir, "datasets": datasets,
             "cluster_column": cluster_column, "standardize": standardize}
    if tags:
        suite["tag_columns"] = tags
    return suite


def _registry_suite(source):
    needs = SOURCES[source].needs
    if needs:
        print(f"\n  ({source} needs the '{needs}' package installed; see the README.)")
    batteries = list(SOURCE_DATASETS.get(source, {}).keys())
    print(f"\nAvailable '{source}' groups:")
    for i, b in enumerate(batteries, 1):
        desc = SOURCE_METADATA.get(source, {}).get(b, {}).get("description", "")
        heavy = "  [HEAVY: slow/large]" if is_heavy(source, b) else ""
        print(f"    {i}) {b}{heavy}")
        if desc:
            print(f"         {desc}")

    def seed() -> dict[str, int]:
        # Asked only of a source whose data depend on it.
        return {"seed": ask_from("registry_suite.seed")} if SOURCES[source].seeded else {}

    while True:
        raw = _read("Pick a group by number/name, or 'all'", "1")
        if raw == "all":
            return {"batteries": "all", "datasets": "all", **seed()}
        if raw in batteries:
            battery = raw
            break
        if raw.isdecimal() and 1 <= int(raw) <= len(batteries):
            battery = batteries[int(raw) - 1]
            break
        print(f"    (choose 1-{len(batteries)}, a name, or 'all')")

    ds = SOURCE_DATASETS[source][battery]
    print(f"\nDatasets in '{battery}' ({len(ds)} total):")
    for i, d in enumerate(ds[:40], 1):
        print(f"    {i}) {d}")
    if len(ds) > 40:
        print(f"    ... and {len(ds) - 40} more")
    datasets = ask_from("registry_suite.datasets", options=ds)
    return {"batteries": [battery], "datasets": datasets, **seed()}


# --------------------------------------------------------------------------- #
# 2. Label generation
# --------------------------------------------------------------------------- #

def build_label_generation(source) -> dict[str, Any]:
    """Wizard section 2: label count, source labeling, and seed."""
    section("2. Labels, how many and against which clusters")
    n_labels = ask_from("label_generation.n_labels")
    if source == "byoc":
        # byoc always stores your single cluster column internally as 'labels0',
        # so there is nothing to pick here, asking again only invites the
        # mistake of re-typing the CSV column name.
        source_labeling = "labels0"
        print("\n  (Your cluster column is the ground truth; nothing more to choose here.)")
    else:
        source_labeling = ask_from("label_generation.source_labeling")
    seed = ask_from("label_generation.seed")
    return {"n_labels": n_labels, "source_labeling": source_labeling, "seed": seed}


# --------------------------------------------------------------------------- #
# 3. Cluster-label matching (clm_label)
# --------------------------------------------------------------------------- #

def _final_check(clm: dict[str, Any]) -> None:
    tm = clm.get("target_metric") or {}
    lstar = (clm.get("single_match") or {}).get("label")
    try:
        if (clm.get("matching_mode") == "single"
                and tm.get("type") == "mcc"
                and tm.get("scope") == "pair"
                and float(tm.get("value", 0)) == 1.0
                and clm.get("spillover_rule", "proportional_to_marginal") == "proportional_to_marginal"
                and not any(e.get("label") == lstar
                            for e in (clm.get("competing_noise") or []))):
            print("NFL-169")
    except (TypeError, ValueError):
        return


def build_clm(known_k=None) -> dict[str, Any]:
    """Wizard section 3: the clm_label block (mode, balance, rules, extras)."""
    section("3. Cluster-label matching, the core settings")
    if known_k:
        print(f"\n  (Your data has {known_k} clusters.)")
    M = ask_from("clm_label.num_classes")
    mode = ask_from("clm_label.matching_mode")
    clm: dict[str, Any] = {"num_classes": M, "matching_mode": mode}

    if mode == "perfect":
        cap = SCHEMA["clm_label.num_classes"].hi
        if known_k and cap is not None and known_k > cap:
            print(f"\n  Note: your data has {known_k} clusters, past the "
                  f"{int(cap)}-label cap, so perfect mode cannot match it.\n"
                  f"   Leaving M = {M}.")
        elif known_k and M != known_k:
            print(f"\n  Note: perfect mode needs M = your cluster count ({known_k}); setting M = {known_k}.")
            clm["num_classes"] = known_k
        else:
            print("\n  (perfect copies the clusters exactly; label sizes come from the clusters,\n"
                  "   so balance/proportions do not apply. It errors if M != the cluster count.)")
    else:
        _add_balance(clm, clm["num_classes"])

    use_target = False
    if mode in ("single", "custom"):
        use_target = ask_from("clm_label.target_metric._enabled")
        if use_target:
            ttype = ask_from("clm_label.target_metric.type")
            tm = {"type": ttype, "value": ask_from("clm_label.target_metric.value")}
            # For an MCC target in 'single' mode you can score just your one chosen
            # cluster-label pair (exact and instant) or the whole labeling (the usual
            # multiclass score, found by search).
            if ttype == "mcc" and mode == "single":
                tm["scope"] = ask_from("clm_label.target_metric.scope")
            # Asked for BOTH scopes: tolerance is the band the delivered labeling
            # is checked against afterward, not only the global solver's
            # convergence test, so the pair scope reads it too.
            tm["tolerance"] = ask_from("clm_label.target_metric.tolerance")
            clm["target_metric"] = tm

    if mode == "single":
        clm["single_match"] = {
            "cluster": ask_from("clm_label.single_match.cluster"),
            # Cap at M-1 here; the engine's [CLM-104] aborts the whole run.
            "label": ask_from("clm_label.single_match.label", maxv=M - 1),
        }
    elif mode == "custom":
        clm["assignment_matrix"] = _build_rules(omit_recall=use_target, M=M)
        # split_rule only bites when a rule spans more than one cluster, which
        # 'single' never does, so it stays a custom-only question.
        clm["split_rule"] = ask_from("clm_label.split_rule")

    # Spillover applies to BOTH single and custom: either way the rules leave
    # unclaimed points behind.
    if mode in ("single", "custom"):
        if (clm.get("target_metric") or {}).get("scope") == "pair":
            # scope: pair sizes the target label to sit entirely inside its cluster;
            # only proportional_to_marginal keeps its leftover pool empty. uniform or
            # concentrated could place the label outside the cluster and break the
            # closed form ([CLM-130]), so it is pinned rather than offered.
            clm["spillover_rule"] = "proportional_to_marginal"
            print("\n  (Spillover fixed to 'proportional_to_marginal': a pair-MCC target keeps\n"
                  "   the target label entirely inside its cluster.)")
        else:
            clm["spillover_rule"] = ask_from("clm_label.spillover_rule")
            rule = clm["spillover_rule"]
            if rule != "proportional_to_marginal" and clm.get("proportions"):
                print(f"\n  Note: with '{rule}' your proportions are not met exactly;\n"
                      "   only 'proportional_to_marginal' keeps the label sizes you gave.")
            if clm["spillover_rule"] == "concentrated":
                labels = ask_from("clm_label.concentrated_labels", maxv=M - 1, allow_empty=True)
                if labels:
                    clm["concentrated_labels"] = labels

    if mode in ("single", "custom") and ask_from("clm_label.competing_noise._enabled"):
        entries: list[dict[str, Any]] = []
        used: dict[int, Fraction] = {}
        while True:
            print(f"\n  Competing-noise entry {len(entries) + 1}:")
            cluster, label = _ask_noise_pair(clm, entries, M)
            total = used.get(cluster, Fraction(0))
            remaining = 1 - total
            limit = float(remaining)
            # The engine sums the decimal spellings. Rounding the remaining
            # fraction to float can produce a decimal just above the exact limit.
            if Fraction(str(limit)) > remaining:
                limit = math.nextafter(limit, 0.0)
            share = ask_from("clm_label.competing_noise.share", hi=limit, default=limit)
            used[cluster] = total + Fraction(str(share))
            entries.append({
                "cluster": cluster,
                "label": label,
                "share": share,
                "favors": ask_from("clm_label.competing_noise.favors"),
            })
            if not ask_from("clm_label.competing_noise._add_another"):
                break
        clm["competing_noise"] = entries

    if mode != "random" and ask_from("clm_label.centroid_dependence._enabled"):
        prof = ask_from("clm_label.centroid_dependence.profile")
        cd = {"enabled": True, "profile": prof,
              "favors": ask_from("clm_label.centroid_dependence.favors")}
        if prof == "exponential":
            cd["steepness"] = ask_from("clm_label.centroid_dependence.steepness")
        clm["centroid_dependence"] = cd
    elif applies("clm_label.centroid_dependence.profile", clm):
        print("\n  Your competing-noise entries at the core or boundary are placed by "
              "distance\n  to the cluster center, with this profile:")
        prof = ask_from("clm_label.centroid_dependence.profile")
        cd = {"enabled": False, "profile": prof}
        if prof == "exponential":
            cd["steepness"] = ask_from("clm_label.centroid_dependence.steepness")
        clm["centroid_dependence"] = cd

    # Not beside center/edge placement: every run would refuse the two ([CLM-141]).
    if (mode in ("single", "custom")
            and not (clm.get("centroid_dependence") or {}).get("enabled")
            and ask_from("clm_label.feature_dependence._enabled")):
        clm["feature_dependence"] = _build_follows(M)

    _final_check(clm)
    return clm


def _add_balance(clm, M):
    balance = ask_from("clm_label.balance")
    clm["balance"] = balance
    if balance != "unbalanced":
        return
    if ask_from("clm_label._explicit_proportions"):
        while True:
            props = ask_from("clm_label.proportions", prompt=f"Fraction for each of the {M} labels")
            if len(props) == M and min(props) >= 0 and abs(sum(props) - 1.0) < 1e-6:
                clm["proportions"] = props
                return
            print(f"    (need exactly {M} non-negative numbers that add up to 1.0)")
    clm["skew_rule"] = ask_from("clm_label.skew_rule")
    # The skew_params questions whose visible_when says the run reads them, in the
    # catalog's order; dominant_index is capped by the label count.
    limits = {"clm_label.skew_params.dominant_index": {"maxv": M - 1},
              "clm_label.skew_params.alpha": {"hi": _max_dirichlet_alpha(M)}}
    clm["skew_params"] = {key.rpartition(".")[2]: ask_from(key, **limits.get(key, {}))
                          for key, question in SCHEMA.items()
                          if key.startswith("clm_label.skew_params.")
                          and question.visible_when(clm)}


def _build_rules(omit_recall, M):
    """The assignment_matrix rows, re-asked where every run would refuse them: a
    cluster named twice for one label ([CLM-142]), and one label's recall targets
    adding up past 1.0 ([CLM-153])."""
    print("\n  Custom rules: each rule sends a share of ONE label into chosen cluster(s).")
    n = ask_from("clm_label.assignment_matrix._count")
    rules = []
    named: dict[tuple[Any, Any], int] = {}  # (label, cluster) -> the rule naming it
    used: dict[int, Fraction] = {}  # label -> its recall targets so far
    for i in range(n):
        print(f"\n  Rule {i + 1}:")
        label = ask_from("clm_label.assignment_matrix.label", maxv=M - 1)
        while True:
            clusters = ask_from("clm_label.assignment_matrix.clusters")
            problem = _named_twice(label, clusters, named)
            if problem is None:
                break
            print(f"    ({problem})")
        named.update({(label, k): i for k in clusters})
        rule: dict[str, Any] = {"label": label, "clusters": clusters}
        if not omit_recall:
            # As written, as the run adds them: in floats 1.0 - 0.8 is
            # 0.19999999999999996, which would refuse 0.2.
            left = float(1 - used.get(label, Fraction(0)))
            if left < 1.0:
                print(f"    (the earlier rules leave label {label} a recall of {left:g})")
            default = SCHEMA["clm_label.assignment_matrix.recall_target"].default
            rule["recall_target"] = ask_from("clm_label.assignment_matrix.recall_target",
                                             hi=left, default=min(default, left))
            used[label] = used.get(label, Fraction(0)) + Fraction(str(rule["recall_target"]))
        rules.append(rule)
    return rules


def _named_twice(label, clusters: list[int], named: dict[tuple[Any, Any], int]) -> str | None:
    """Why every run would refuse these clusters for `label` ([CLM-142]), or None."""
    seen = set()
    for k in clusters:
        if k in seen:
            return f"cluster {k} is listed twice; list each cluster once"
        seen.add(k)
        if (label, k) in named:
            return f"rule {named[(label, k)] + 1} already sends label {label} to cluster {k}"
    return None


def _build_follows(M: int) -> list[dict[str, Any]]:
    """The feature_dependence entries. A label is re-asked while an earlier entry
    has it, which every run would refuse ([CLM-141]); with one entry per label, the
    loop ends at M entries."""
    entries: list[dict[str, Any]] = []
    while True:
        print(f"\n  Feature entry {len(entries) + 1}:")
        while True:
            label = ask_from("clm_label.feature_dependence.label", maxv=M - 1)
            taken = [j for j, e in enumerate(entries) if e["label"] == label]
            if not taken:
                break
            print(f"    (entry {taken[0] + 1} already has label {label}, and a label follows "
                  "one feature; choose another label)")
        entry: dict[str, Any] = {
            "label": label,
            "feature": ask_from("clm_label.feature_dependence.feature"),
            "favors": ask_from("clm_label.feature_dependence.favors"),
        }
        if entry["favors"] == "value":
            entry["value"] = ask_from("clm_label.feature_dependence.value")
        entry["profile"] = ask_from("clm_label.feature_dependence.profile")
        entries.append(entry)
        if len(entries) == M or not ask_from("clm_label.feature_dependence._add_another"):
            return entries


def _ask_noise_pair(clm: dict[str, Any], entries: list[dict[str, Any]],
                    M: int) -> tuple[Any, int]:
    """The cluster and label of a competing_noise entry, re-asked while every run
    would refuse them: [CLM-130], [CLM-144] and [CLM-142] follow from the config
    alone."""
    sm = clm.get("single_match")
    if sm:
        targets = {(sm["label"], sm["cluster"]): "single_match"}
    else:
        targets = {(rule["label"], k): f"rule {i + 1}"
                   for i, rule in enumerate(clm.get("assignment_matrix") or [])
                   for k in rule["clusters"]}
    pair = sm if sm and (clm.get("target_metric") or {}).get("scope") == "pair" else None
    while True:
        cluster = ask_from("clm_label.competing_noise.cluster")
        label = ask_from("clm_label.competing_noise.label", maxv=M - 1)
        placed = [j for j, e in enumerate(entries)
                  if (e["label"], e["cluster"]) == (label, cluster)]
        if pair and label == pair["label"]:
            problem = (f"scope 'pair' keeps label {label} inside cluster {pair['cluster']}, "
                       "so it cannot be competing noise")
        elif (label, cluster) in targets:
            problem = (f"{targets[(label, cluster)]} already makes label {label} a target "
                       f"of cluster {cluster}")
        elif placed:
            problem = f"entry {placed[0] + 1} already places label {label} in cluster {cluster}"
        else:
            return cluster, label
        print(f"    ({problem}; choose another cluster or label)")


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def _run() -> None:
    """Runs the wizard: all sections, save the config, optionally run it."""
    print("=" * 62)
    print("  CLMSynth, User-Friendly Configuration Generator")
    print("=" * 62)
    print("\n  What this does: your data already has CLUSTERS. This tool adds a SECOND")
    print("  label on top and lets you dial how strongly it agrees with those clusters,")
    print("  from an exact copy (score MCC = 1.0) down to no relationship (MCC ~ 0).")
    print("  You choose how many labels, how big each is, and where they sit.")
    print("\n  Press Enter to accept the [default] shown in brackets.")

    source, gs, suite, known_k = build_source()
    lg = build_label_generation(source)
    lg["clm_label"] = build_clm(known_k)
    config = {"global_settings": gs, f"{source}_suite": suite, "label_generation": lg}

    section("4. Save & run")
    fmt = ask_from("output.format")
    # The suffix also keeps the file distinct from any output folder.
    out = _config_path(ask_from("output.path", default=f"test_data_config.{fmt}"), fmt)
    if _resolved_or_raw(out) == _resolved_or_raw(gs["output_dir"]):
        # last-ditch guard against a folder/file name clash
        out = str(Path(out).with_name("config_" + Path(out).name))
    _save_config(config, out)
    print(f"\n  Wrote '{out}'.")
    # "--": a config name starting with "-" would be read as an option.
    command = f"clmsynth -- {out}" if out.startswith("-") else f"clmsynth {out}"
    print(f"  Run it any time with:  {command}")
    if ask_from("run.now"):
        flags = [] if not is_installed("matplotlib") or ask_from("run.plots") else ["--no-viz"]
        # check=False, deliberately: the pipeline reports its own failures with a
        # coded message, and a CalledProcessError traceback on top of that would
        # bury it. -P: a clmsynth.py or clmsynth/ in the working folder is not
        # imported in place of the installed package.
        result = subprocess.run([sys.executable, "-P", "-m", "clmsynth", *flags, "--", out],
                                check=False)
        if result.returncode != 0:
            print(f"\n  The run exited with code {result.returncode}; see the messages above. "
                  f"Your configuration is saved, so you can edit '{out}' and retry with:"
                  f"\n      {command}")


def main() -> None:
    """Entry point; Ctrl-C cancels cleanly."""
    # The wizard takes no arguments: --help prints the usage, anything else is a usage error.
    argparse.ArgumentParser(
        prog="clmsynth-wizard",
        description="Ask for a configuration step by step, save it, and offer to run it. "
                    "Takes no arguments.").parse_args(sys.argv[1:])
    # Before the first question, not after the last one.
    try:
        import_optional_dependency("yaml", "clmsynth-wizard")
    except ImportError as e:
        print(f"\n  {e}.")
        raise SystemExit(1) from None
    try:
        _run()
    except KeyboardInterrupt:
        print("\nCancelled.")
        raise SystemExit(130) from None
    except EOFError:
        print("\nCancelled.")
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
