# SPDX-License-Identifier: MIT
# resolved_config.py
"""The configuration a run used, as the run read it.

`resolve_config` rebuilds the config a run was given into the one it acted on.
Only well-formed blocks are resolved. A missing required key stays missing and a
malformed value stays as written.
"""

import os
from collections.abc import Mapping
from typing import Any, Final

import numpy as np

from .config_tree import applies, choices, default, drop_empty
from .config_validation import _is_int

__all__ = [
    "BALANCE",
    "CENTROID",
    "DATA_SOURCE",
    "NOISE_ENTRY",
    "N_LABELS",
    "OUTPUT_DIR",
    "RESOLVED_CONFIG_NAME",
    "SKEW_PARAMS",
    "SOURCE_LABELING",
    "SPILLOVER_RULE",
    "SPLIT_RULE",
    "TARGET_METRIC",
    "plain",
    "resolve_config",
]

RESOLVED_CONFIG_NAME = "resolved_config.yaml"

# The run's defaults, from config_tree.
DATA_SOURCE: Final[str] = default("global_settings.data_source")
OUTPUT_DIR: Final[str] = default("global_settings.output_dir")
N_LABELS: Final[int] = default("label_generation.n_labels")
SOURCE_LABELING: Final[str] = default("label_generation.source_labeling")

BALANCE: Final[str] = default("clm_label.balance")
SPLIT_RULE: Final[str] = default("clm_label.split_rule")
SPILLOVER_RULE: Final[str] = default("clm_label.spillover_rule")
# Which parameters each skew_rule reads.
SKEW_PARAMS: Final[Mapping[str, Mapping[str, Any]]] = {
    rule: {key: default(f"clm_label.skew_params.{key}") for key in keys}
    for rule, keys in (("geometric", ("ratio",)),
                       ("dominant_minority", ("dominant_index", "dominant_share")),
                       ("dirichlet", ("alpha",)))
}
CENTROID: Final[Mapping[str, Any]] = {
    key: default(f"clm_label.centroid_dependence.{key}")
    for key in ("enabled", "profile", "favors", "steepness")}
NOISE_ENTRY: Final[Mapping[str, Any]] = {
    key: default(f"clm_label.competing_noise.{key}") for key in ("share", "favors")}
TARGET_METRIC: Final[Mapping[str, Any]] = {
    key: default(f"clm_label.target_metric.{key}") for key in ("scope", "tolerance", "max_iter")}
_FOLLOW_ENTRY: Final[Mapping[str, Any]] = {
    key: default(f"clm_label.feature_dependence.{key}") for key in ("favors", "profile")}

_MATCHING_MODES = choices("clm_label.matching_mode")
_BALANCE_VALUES = choices("clm_label.balance")
_SCOPES = choices("clm_label.target_metric.scope")


def resolve_config(config: Mapping[str, Any], source: str, batteries: list[str],
                   datasets_cfg: Any, jobs: list[tuple[str, str]], fetch_seed: int | None,
                   fetch_kwargs: Mapping[str, Any], label_seed: int) -> dict[str, Any]:
    if _holds_array(config):
        config = _arrays_as_lists(config)
    global_settings = config.get("global_settings") or {}
    output_dir = (global_settings.get("output_dir")
                  if isinstance(global_settings, Mapping) else None)
    # Empty text is absent here too, as the run reads it.
    if output_dir is None or output_dir == "":
        output_dir = OUTPUT_DIR
    ran = list(dict.fromkeys(dataset for _, dataset in jobs))
    suite: dict[str, Any] = {"batteries": list(batteries), "datasets": ran or datasets_cfg}
    if fetch_seed is not None:
        suite["seed"] = fetch_seed
    # Forwarded to the fetcher as written; the fetchers' own defaults are not restated.
    suite.update(fetch_kwargs)

    return {
        "global_settings": {"data_source": source, "output_dir": output_dir},
        f"{source}_suite": suite,
        "label_generation": _resolve_label_generation(config.get("label_generation") or {},
                                                      label_seed),
    }


def _resolve_label_generation(label_cfg: Mapping[str, Any], label_seed: int) -> dict[str, Any]:
    n_labels = _or_default(label_cfg.get("n_labels"), N_LABELS)
    out: dict[str, Any] = {
        "n_labels": n_labels,
        "source_labeling": _or_default(label_cfg.get("source_labeling"), SOURCE_LABELING),
        "seed": label_seed,
    }
    # `noise` is accepted and never read. clm_label is read only to generate a
    # label; an n_labels of the wrong type keeps it, for the run to refuse.
    generates = not (_is_int(n_labels) and n_labels <= 0)
    if generates and "clm_label" in label_cfg:
        from .clm_errors import MissingConfigKey
        from .clm_label_engine import _check_config

        clm = label_cfg["clm_label"]
        try:
            _check_config(clm, warn=False)
        except (ValueError, MissingConfigKey) as e:
            out["clm_label"] = (
                plain(clm) if getattr(e, "code", None) is not None else _resolve_clm(clm)
            )
        else:
            out["clm_label"] = _resolve_clm(clm)
    return out


def _resolve_clm(clm: Any) -> Any:
    """The clm_label block as generate_clm_labels reads it for its matching_mode."""
    clm = drop_empty(clm)
    if not isinstance(clm, Mapping) or clm.get("matching_mode") not in _MATCHING_MODES:
        return clm          # refused as it stands: [CLM-141], [CLM-202] or [CLM-101]
    mode = clm["matching_mode"]
    out = _present(clm, "num_classes")
    if mode != "perfect":   # 'perfect' sizes labels from the clusters ([CLM-302])
        out.update(_resolve_counts(clm))
    out["matching_mode"] = mode

    if mode == "random":
        # Only the refusals read past the counts: a competing_noise or target_metric
        # is refused ([CLM-115], [CLM-114]). centroid_dependence is not read ([CLM-311]).
        for key in ("competing_noise", "target_metric"):
            if clm.get(key):
                out[key] = clm[key]
        return out

    if mode == "single":
        sm = clm.get("single_match")
        if isinstance(sm, Mapping):
            out["single_match"] = _present(sm, "cluster", "label")
        elif sm is not None:
            out["single_match"] = sm
    tm = clm.get("target_metric")
    if mode == "custom":
        out.update(_resolve_matrix(clm, bool(tm)))
        out["split_rule"] = clm.get("split_rule", SPLIT_RULE)

    spill = clm.get("spillover_rule")
    if spill is None:       # absent or empty: the default runs
        spill = SPILLOVER_RULE
    out["spillover_rule"] = spill
    # Absent, it is the largest label of each dataset: decided per dataset, not here.
    if spill == "concentrated" and clm.get("concentrated_labels") is not None:
        out["concentrated_labels"] = clm["concentrated_labels"]

    noise = clm.get("competing_noise")
    noise_entries = _mappings(noise) if noise else []
    if noise:
        out["competing_noise"] = (
            [{**_present(e, "cluster", "label"),
              "share": _as_written(e.get("share", NOISE_ENTRY["share"])),
              "favors": e.get("favors", NOISE_ENTRY["favors"])} for e in noise_entries]
            if noise_entries is not None else noise)
    if tm:
        out["target_metric"] = _resolve_target(tm) if mode != "perfect" else tm
    out["centroid_dependence"] = _resolve_centroid(
        clm.get("centroid_dependence"), applies("clm_label.centroid_dependence.profile", clm))
    follows = clm.get("feature_dependence")
    if follows:
        entries = _mappings(follows)
        out["feature_dependence"] = (
            [_resolve_follow(e) for e in entries] if entries is not None else follows)
    return out


def _resolve_counts(clm: Mapping[str, Any]) -> dict[str, Any]:
    """balance, then proportions or skew_rule, whichever resolve_label_counts reads."""
    balance = clm.get("balance", BALANCE)
    if balance not in _BALANCE_VALUES:
        return _present(clm, "proportions", "balance", "skew_rule", "skew_params")  # [CLM-132]
    if balance == "balanced":
        return {"balance": balance}                          # proportions ignored: [CLM-301]
    if clm.get("proportions"):
        return {"proportions": _as_written(clm["proportions"]), "balance": balance}
    out: dict[str, Any] = {"balance": balance}
    params = clm.get("skew_params")
    params_ok = params is None or isinstance(params, dict)
    if "skew_rule" not in clm:
        # [CLM-203], unless skew_params is not a mapping: [CLM-131] is checked first.
        if not params_ok:
            out["skew_params"] = params
        return out
    rule = clm["skew_rule"]
    out["skew_rule"] = rule
    if params_ok and isinstance(rule, str) and rule in SKEW_PARAMS:
        given = params or {}
        out["skew_params"] = {
            k: _as_written(given[k]) if k in _READ_AS_WRITTEN and k in given else given.get(k, v)
            for k, v in SKEW_PARAMS[rule].items()}
    elif "skew_params" in clm:
        out["skew_params"] = params                          # [CLM-131] or [CLM-107]
    return out


def _resolve_matrix(clm: Mapping[str, Any], solved: bool) -> dict[str, Any]:
    """assignment_matrix rows; recall_target is solved for under target_metric ([CLM-303])."""
    if "assignment_matrix" not in clm or clm["assignment_matrix"] is None:
        return {}                                            # [CLM-206]
    rows = _mappings(clm["assignment_matrix"])
    if rows is None:
        return {"assignment_matrix": clm["assignment_matrix"]}
    keys = ("clusters", "label") if solved else ("clusters", "label", "recall_target")
    return {"assignment_matrix": [{k: _as_written(v) if k == "recall_target" else v
                                   for k, v in _present(row, *keys).items()}
                                  for row in rows]}


def _resolve_target(tm: Any) -> Any:
    """target_metric; max_iter and probe_seed are read by the global search only."""
    if not isinstance(tm, Mapping):
        return tm
    scope = tm.get("scope", TARGET_METRIC["scope"])
    if scope not in _SCOPES:
        return tm                                            # [CLM-122]
    out = _present(tm, "type", "value")
    out["scope"] = scope
    strict = isinstance(tm.get("strict"), (bool, np.bool_)) and bool(tm["strict"])
    out["tolerance"] = tm.get("tolerance", 0.0 if strict else TARGET_METRIC["tolerance"])
    out.update(_present(tm, "strict"))
    if scope == "global":
        out["max_iter"] = tm.get("max_iter", TARGET_METRIC["max_iter"])
        # Absent or empty, each label's search runs on that label's own seed: not
        # one number.
        if tm.get("probe_seed") is not None:
            out["probe_seed"] = tm["probe_seed"]
    return out


def _resolve_centroid(cd: Any, profile_read: bool) -> Any:
    """centroid_dependence: favors when enabled, the profile when anything is
    placed by distance, steepness for the exponential profile only."""
    if cd and not isinstance(cd, Mapping):
        return cd                                            # [CLM-141]
    cd = cd or {}
    enabled = cd.get("enabled", CENTROID["enabled"])
    out: dict[str, Any] = {"enabled": enabled}
    if enabled:
        out["favors"] = cd.get("favors", CENTROID["favors"])
    if profile_read:
        out["profile"] = cd.get("profile", CENTROID["profile"])
        if out["profile"] == "exponential":
            out["steepness"] = cd.get("steepness", CENTROID["steepness"])
    return out


def _resolve_follow(entry: Mapping[str, Any]) -> dict[str, Any]:
    """A feature_dependence entry: value under favors 'value' only, where it is read."""
    favors = entry.get("favors", _FOLLOW_ENTRY["favors"])
    out = {**_present(entry, "label", "feature"), "favors": favors}
    if favors == "value":
        out.update(_present(entry, "value"))
    out["profile"] = entry.get("profile", _FOLLOW_ENTRY["profile"])
    return out


def _holds_array(value: Any) -> bool:
    """Whether a numpy array is anywhere in `value`, which only a Python caller can
    pass: asked whether it is one of a setting's choices, an array of several values
    has no single answer."""
    if isinstance(value, np.ndarray):
        return True
    if isinstance(value, Mapping):
        return any(_holds_array(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_holds_array(v) for v in value)
    return False


def _arrays_as_lists(value: Any) -> Any:
    """`value` with each numpy array a list, as the record writes it. The engine
    still gets the arrays, and refuses each where it reads it."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return {k: _arrays_as_lists(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_arrays_as_lists(v) for v in value]
    return value


# The skew_params the engine counts from as written, as it does proportions,
# recall_target and a competing_noise share.
_READ_AS_WRITTEN: Final = frozenset({"ratio", "dominant_share"})


def _as_written(value: Any) -> Any:
    """A setting the engine counts from as written: a numpy float becomes the float
    of its shortest decimal, 0.7 for np.float32(0.7) where `plain` would give
    0.699999988, so the record replays the counts. A list item by item."""
    if isinstance(value, np.floating):
        return float(str(value))
    if isinstance(value, (list, tuple)):
        return [_as_written(v) for v in value]
    return value


def _or_default(value: Any, fallback: Any) -> Any:
    """An empty setting is absent: it takes its default."""
    return fallback if value is None else value


def _present(block: Mapping[str, Any], *keys: str) -> dict[str, Any]:
    """The given keys that `block` has, in that order."""
    return {k: block[k] for k in keys if k in block}


def _mappings(value: Any) -> list[Mapping[str, Any]] | None:
    """A list block's entries when it is a list of mappings, else None."""
    if isinstance(value, (list, tuple)) and all(isinstance(e, Mapping) for e in value):
        return list(value)
    return None


def plain(value: Any) -> Any:
    """`value` with numpy scalars and arrays, tuples, mappings and paths turned into
    the Python types a YAML or JSON writer accepts. A dict run may pass any of them."""
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, Mapping):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value
