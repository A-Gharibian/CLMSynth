# SPDX-License-Identifier: MIT
# _config_gen/generate_config.py
"""Renders config_template.YAML_TEMPLATE into a runnable pipeline config.
The input is a flat "upstream payload" mapping (see docs/examples/hepta_payload.yaml).
"""

import argparse
import difflib
import json
import logging
import os
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .._utils.cli_logging import configure_cli_logging
from .._utils.compat import import_optional_dependency
from .._utils.config_files import UnusableDocument, is_json, parse_yaml
from .._utils.write_files import write_text_atomic
from ..clm_errors import MissingConfigKey
from ..config_tree import default as setting_default
from ..config_validation import _given
from ..dataset_sources import SOURCES
from ..resolved_config import plain
from .config_template import PERFECT_SIZING, SIZING_TEMPLATE, YAML_TEMPLATE
from .questions import SCHEMA

__all__ = [
    "VALID_SOURCES",
    "format_list_or_all",
    "format_yaml_snippet",
    "generate_base_config",
    "main",
]

log: logging.Logger = logging.getLogger(__name__)

# A tuple, not a set: `in` must not hash a payload value, which may be a list.
VALID_SOURCES = tuple(SOURCES)

# Every payload key the renderer reads; any other is refused.
PAYLOAD_KEYS = (
    "data_source", "output_dir", "batteries", "datasets", "source_seed",
    "input_dir", "cluster_column", "tag_columns", "standardize",
    "n_labels", "source_labeling", "label_seed",
    "num_classes", "matching_mode", "balance", "proportions", "skew_rule", "skew_params",
    "single_match", "assignment_matrix", "split_rule", "spillover_rule",
    "concentrated_labels", "competing_noise", "target_metric",
    "centroid_enabled", "centroid_profile", "centroid_favors", "centroid_steepness",
    "feature_dependence",
)


class UnknownPayloadKeys(ValueError):
    """A payload names a key the renderer does not read."""


class UnrenderablePayload(ValueError):
    """A payload value the template cannot hold: the rendered config is not valid YAML."""


class RefusedSettings(ValueError):
    """A rendered config the run would refuse before its first dataset: a setting
    outside clm_label of the wrong kind or out of its bounds."""


def format_yaml_snippet(data: Any, indent_level: int = 6) -> str:
    """Converts a mapping/sequence into a formatted YAML string for injection.
    indent_level=6 matches single_match/assignment_matrix sitting two
    levels deep (label_generation -> clm_label -> field)."""
    import yaml

    pad = " " * indent_level
    if isinstance(data, Mapping):
        if not data:
            return pad + "{}"
        snippet = yaml.safe_dump(plain(data), default_flow_style=False, sort_keys=False).strip()
        return "\n".join(pad + line for line in snippet.split("\n"))
    if isinstance(data, Sequence) and not isinstance(data, (str, bytes, bytearray)):
        if not data:
            return pad + "[]"
        snippet = yaml.safe_dump(plain(data), default_flow_style=False, sort_keys=False).strip()
        return "\n".join(pad + line for line in snippet.split("\n"))
    return pad + _yaml_scalar(data)


def format_list_or_all(value: str | Iterable[object]) -> str:
    """Renders a batteries/datasets value: the literal "all" or a YAML list."""
    if value == "all":
        return '"all"'
    if isinstance(value, str):
        value = [value]
    return f"[{', '.join(_yaml_scalar(v) for v in value)}]"


def _yaml_scalar(value) -> str:
    """Renders one payload value as YAML that reads back as the same value: bools
    lowercased, strings quoted, None as null, numbers as-is, lists and mappings as
    flow collections. Booleans are checked first, since bool is a subclass of int
    and would otherwise render as True/False rather than true/false."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, str):
        # JSON strings are valid YAML double-quoted scalars. Not as ASCII: JSON writes
        # a character past U+FFFF as two escapes, which YAML reads as two characters.
        quoted = json.dumps(value, ensure_ascii=False)
        # YAML takes these as line breaks inside quotes too: U+0085 reads back as a space.
        for line_break in ("\x85", chr(0x2028), chr(0x2029)):
            quoted = quoted.replace(line_break, f"\\u{ord(line_break):04x}")
        return quoted
    if isinstance(value, (list, tuple)):
        return f"[{', '.join(_yaml_scalar(v) for v in value)}]"
    if isinstance(value, Mapping):
        return f"{{{', '.join(f'{_yaml_key(k)}: {_yaml_scalar(v)}' for k, v in value.items())}}}"
    text = str(value)
    if isinstance(value, float) and "e" in text and "." not in text:
        return _dotted_exponent(text)
    return text


_PLAIN_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _yaml_key(key) -> str:
    """Renders one payload key: plain when YAML reads it back as the same text
    (not `yes` or `null`), quoted as a scalar otherwise."""
    import yaml

    if isinstance(key, str) and _PLAIN_KEY.fullmatch(key) and yaml.safe_load(key) == key:
        return key
    return _yaml_scalar(key)


def _dotted_exponent(text: str) -> str:
    """`1e-05` as `1.0e-05`: PyYAML reads a float without a dot as text."""
    mantissa, exponent = text.split("e")
    return f"{mantissa}.0e{exponent}"


def _yaml_list(value) -> str:
    """A list as a YAML flow sequence, and anything else as given."""
    if isinstance(value, (list, tuple)):
        return f"[{', '.join(_yaml_scalar(v) for v in value)}]"
    return _yaml_scalar(value)


def _optional_block(lines: list[str]) -> str:
    """Join an optional `clm_label` block with a leading newline.
    Return an empty string for an omitted block to avoid a blank line in the YAML."""
    return ("\n" + "\n".join(lines)) if lines else ""


def generate_base_config(upstream_data: dict[str, Any],
                         output_path: str = "test_data_config.yaml") -> None:
    """Generates the configuration using upstream dynamic data: JSON for a .json
    output path, YAML otherwise. The clm_label block is written as given and
    checked as generate_clm_labels checks it, without a dataset; a refusal is
    raised with its [CLM-###] code (ValueError or MissingConfigKey) and nothing
    is written. The settings outside clm_label are checked first, as the run checks
    them before its first dataset (kinds and bounds); a refusal raises
    RefusedSettings. A payload key outside PAYLOAD_KEYS raises UnknownPayloadKeys, a
    value the template cannot hold UnrenderablePayload, an output_dir or
    source_labeling that is not text TypeError, and a file that cannot be
    written OSError, the path left unchanged."""
    import yaml

    from .._single_run import _config_type_problems
    from ..clm_label_engine import _check_config

    unknown = [key for key in upstream_data if key not in PAYLOAD_KEYS]
    if unknown:
        shown = []
        for key in unknown:
            close = difflib.get_close_matches(str(key), PAYLOAD_KEYS, n=1)
            shown.append(f"'{key}'" + (f" (did you mean '{close[0]}'?)" if close else ""))
        raise UnknownPayloadKeys(f"clmsynth-config does not read {', '.join(shown)}. "
                                 f"It reads: {', '.join(PAYLOAD_KEYS)}.")

    def pick(key, default):
        """Payload value, or the default when absent or null."""
        value = upstream_data.get(key)
        return default if value is None else value

    data_source = pick("data_source", setting_default("global_settings.data_source"))
    if data_source not in VALID_SOURCES:
        log.warning(f"data_source '{data_source}' is not one of {VALID_SOURCES}; "
                    "the run will reject this.")

    mode = pick("matching_mode", SCHEMA["clm_label.matching_mode"].default)
    if mode == "perfect":
        sizing = PERFECT_SIZING
    else:
        skew_params = upstream_data.get("skew_params")
        if isinstance(skew_params, Mapping):
            skew_lines = (
                ["    skew_params:"]
                + [f"      {_yaml_key(k)}: {_yaml_scalar(v)}" for k, v in skew_params.items()]
                if skew_params else []
            )
        elif skew_params is not None:
            skew_lines = [f"    skew_params: {_yaml_scalar(skew_params)}"]
        else:
            skew_lines = []
        sizing = SIZING_TEMPLATE.format(
            proportions=_yaml_list(pick("proportions", [])),
            balance=_yaml_scalar(pick("balance", setting_default("clm_label.balance"))),
            skew_rule=_yaml_scalar(pick("skew_rule", SCHEMA["clm_label.skew_rule"].default)),
            skew_params=_optional_block(skew_lines),
        )

    # --- optional clm_label blocks ------------------------------------------

    target_metric = upstream_data.get("target_metric")
    competing_noise = upstream_data.get("competing_noise")

    concentrated = upstream_data.get("concentrated_labels")
    concentrated_block = _optional_block(
        [(f"    concentrated_labels: {_yaml_list(concentrated)}"
          "  # spillover_rule 'concentrated' only")] if concentrated is not None else []
    )

    competing_lines: list[str] = []
    if isinstance(competing_noise, (list, tuple)) and competing_noise:
        competing_lines = [
            "",
            "    # STRUCTURED COMPETING NOISE (single/custom only). Converts a share of ONE",
            "    # cluster's UNCLAIMED points to one competing label, at most what that",
            "    # label has left under spillover_rule 'proportional_to_marginal'.",
            "    competing_noise:",
        ]
        for entry in competing_noise:
            competing_lines.append(f"      - {_yaml_scalar(entry)}")
    elif _given(competing_noise):
        competing_lines = [f"    competing_noise: {_yaml_scalar(competing_noise)}"]
    competing_block = _optional_block(competing_lines)

    target_lines: list[str] = []
    if isinstance(target_metric, Mapping) and any(v is not None for v in target_metric.values()):
        target_lines = [
            "",
            "    # TARGET METRIC (single/custom only): solves the recall level.",
            "    # scope 'global' (default) searches numerically; 'pair' is exact but needs",
            "    # type 'mcc' AND matching_mode 'single'. tolerance applies to both scopes;",
            "    # max_iter is global-only (the pair scope never iterates).",
            "    target_metric:",
        ]
        # Rendered generically: an unrecognised key stays visible.
        for key, value in target_metric.items():
            if value is not None:
                target_lines.append(f"      {_yaml_key(key)}: {_yaml_scalar(value)}")
    elif target_metric is not None and not isinstance(target_metric, Mapping):
        target_lines = [f"    target_metric: {_yaml_scalar(target_metric)}"]
    target_block = _optional_block(target_lines)

    steepness = pick("centroid_steepness", None)
    steepness_block = _optional_block(
        [f"      steepness: {_yaml_scalar(steepness)}  # exponential profile only"]
        if steepness is not None and pick(
            "centroid_profile", setting_default("clm_label.centroid_dependence.profile"))
        == "exponential" else []
    )

    follow_lines: list[str] = []
    feature_dependence = upstream_data.get("feature_dependence")
    if isinstance(feature_dependence, (list, tuple)) and feature_dependence:
        follow_lines = [
            "",
            "    # 6. LABELS THAT FOLLOW A FEATURE (single/custom only). Each entry places the",
            "    # points the matching gives one label by one feature column: favors 'high',",
            "    # 'low', or 'value' with a value; profile 'linear' or 'step'. Not together",
            "    # with centroid_dependence enabled.",
            "    feature_dependence:",
        ]
        for entry in feature_dependence:
            follow_lines.append(f"      - {_yaml_scalar(entry)}")
    elif _given(feature_dependence):
        follow_lines = [f"    feature_dependence: {_yaml_scalar(feature_dependence)}"]
    follow_block = _optional_block(follow_lines)

    single_match_yaml = format_yaml_snippet(pick("single_match", {}))
    assignment_matrix_yaml = format_yaml_snippet(pick("assignment_matrix", []))

    if data_source == "byoc":
        tags = upstream_data.get("tag_columns")
        tag_line = (
            f"\n  tag_columns: {_yaml_list([tags] if isinstance(tags, str) else tags)}"
            if _given(tags) else ""
        )
        byoc_extra = (
            f"\n  input_dir: {_yaml_scalar(pick('input_dir', 'INPUT'))}"
            f"\n  cluster_column: {_yaml_scalar(pick('cluster_column', 'cluster'))}"
            + tag_line +
            # As written: a quoted "false" is refused by the run, not read as true here.
            f"\n  standardize: {_yaml_scalar(pick('standardize', False))}"
        )
    else:
        byoc_extra = ""

    output_dir = pick("output_dir", setting_default("global_settings.output_dir"))
    source_labeling = pick("source_labeling", setting_default("label_generation.source_labeling"))
    for key, value in (("output_dir", output_dir), ("source_labeling", source_labeling)):
        if not isinstance(value, str):
            raise TypeError(f"'{key}' must be text, got {value!r}")

    # Every payload value and key is rendered by _yaml_scalar or _yaml_key, so none can
    # add a line or turn text into a number.
    rendered_yaml = YAML_TEMPLATE.format(
        data_source=_yaml_scalar(data_source),
        output_dir=_yaml_scalar(output_dir),
        byoc_extra=byoc_extra,
        data_source_suite_key=_yaml_key(f"{data_source}_suite"),
        batteries=format_list_or_all(pick("batteries", "all")),
        datasets=format_list_or_all(pick("datasets", "all")),
        source_seed=_yaml_scalar(pick("source_seed", 42)),

        n_labels=_yaml_scalar(pick("n_labels", setting_default("label_generation.n_labels"))),
        source_labeling=_yaml_scalar(source_labeling),
        label_seed=_yaml_scalar(pick("label_seed", setting_default("label_generation.seed"))),

        num_classes=_yaml_scalar(pick("num_classes", SCHEMA["clm_label.num_classes"].default)),
        sizing=sizing,
        matching_mode=_yaml_scalar(mode),
        single_match=single_match_yaml,
        assignment_matrix=assignment_matrix_yaml,
        split_rule=_yaml_scalar(pick("split_rule", setting_default("clm_label.split_rule"))),
        spillover_rule=_yaml_scalar(pick("spillover_rule",
                                         setting_default("clm_label.spillover_rule"))),
        centroid_enabled=_yaml_scalar(pick(
            "centroid_enabled", setting_default("clm_label.centroid_dependence.enabled"))),
        centroid_profile=_yaml_scalar(pick(
            "centroid_profile", setting_default("clm_label.centroid_dependence.profile"))),
        centroid_favors=_yaml_scalar(pick(
            "centroid_favors", setting_default("clm_label.centroid_dependence.favors"))),

        # Optional blocks: '' unless the payload asked for them.
        concentrated_labels=concentrated_block,
        competing_noise=competing_block,
        target_metric=target_block,
        steepness=steepness_block,
        feature_dependence=follow_block,
    )

    try:
        config = yaml.safe_load(rendered_yaml)
    except yaml.YAMLError as e:
        raise UnrenderablePayload(f"Rendered configuration is not valid YAML: {e}") from None
    problems = _config_type_problems(config, data_source)
    if problems:
        raise RefusedSettings(" ".join(problems))
    _check_config(config["label_generation"]["clm_label"])

    # The suffix picks the format, as clmsynth reads it. JSON has no comments, so
    # the template's stay behind.
    text = (json.dumps(config, indent=2, ensure_ascii=False) + "\n"
            if is_json(output_path) else rendered_yaml)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(output_path, text)
    log.info(f"Test data configuration successfully written to '{output_path}'")


def _parse_args(argv: list[str]) -> argparse.Namespace:
    """The payload path and the optional output path."""
    parser = argparse.ArgumentParser(
        prog="clmsynth-config",
        usage="%(prog)s [-h] payload [output]",
        description="Render a pipeline configuration from a payload file.")
    # Optional here: a missing payload is reported by main(), after the PyYAML check.
    parser.add_argument("payload", nargs="?",
                        help="Payload file, a YAML mapping. The repository has an example, "
                             "docs/examples/hepta_payload.yaml.")
    parser.add_argument("output", nargs="?", default="test_data_config.yaml",
                        help="Where the configuration is written; JSON when the path ends "
                             "in .json (default: test_data_config.yaml).")
    return parser.parse_args(argv)


def main() -> None:
    """CLI entry point: ``clmsynth-config <payload.yaml> [output.yaml]``.

    Loads the upstream payload from the given YAML file and renders the pipeline
    config (default ``test_data_config.yaml``; JSON when the output path ends in
    ``.json``).
    """
    # Parsed first: --help and a mistyped option print before any log line.
    args = _parse_args(sys.argv[1:])
    configure_cli_logging()
    try:
        yaml = import_optional_dependency("yaml", "clmsynth-config")
    except ImportError as e:
        log.critical(f"{e}.")
        sys.exit(1)
    if args.payload is None:
        log.critical("Usage: clmsynth-config <payload.yaml> [output]. The repository has an "
                     "example payload, docs/examples/hepta_payload.yaml; clmsynth-wizard "
                     "needs no payload.")
        sys.exit(2)
    payload_path = args.payload
    output_path = args.output

    try:
        with open(payload_path, encoding="utf-8") as file:
            payload = parse_yaml(file.read(), yaml)
    except UnusableDocument as e:
        log.critical(f"Payload file '{payload_path}': {e}. Nothing was written.")
        sys.exit(2)
    except FileNotFoundError:
        log.critical(f"Payload file '{payload_path}' not found. Pass a payload path, "
                     f"or run clmsynth-wizard instead.")
        sys.exit(2)
    except yaml.YAMLError as e:
        log.critical(f"Payload file '{payload_path}' is not valid YAML: {e}")
        sys.exit(2)
    except (OSError, UnicodeDecodeError) as e:
        # A folder, a file that cannot be opened, or text that is not UTF-8.
        log.critical(f"Payload file '{payload_path}' cannot be read as UTF-8 text: {e}")
        sys.exit(2)
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError) as e:
        # A value PyYAML cannot build, such as the date 2026-13-45, or nesting deeper
        # than it follows.
        log.critical(f"Payload file '{payload_path}' holds a value that cannot be read as "
                     f"YAML ({type(e).__name__}: {e}).")
        sys.exit(2)

    if not isinstance(payload, dict):
        log.critical(f"Payload file '{payload_path}' must contain a YAML mapping.")
        sys.exit(2)

    if os.path.exists(output_path) and os.path.samefile(payload_path, output_path):
        log.critical(f"Output path '{output_path}' is the payload file; writing the config "
                     "there would replace the payload. Pass a different output path.")
        sys.exit(2)

    try:
        generate_base_config(upstream_data=payload, output_path=output_path)
    except KeyboardInterrupt:
        log.warning("Interrupted; nothing written.")
        sys.exit(130)
    except UnknownPayloadKeys as e:
        log.critical(f"Payload file '{payload_path}': {e} Nothing was written.")
        sys.exit(2)
    except UnrenderablePayload as e:
        log.critical(str(e))
        sys.exit(2)
    except RefusedSettings as e:
        log.critical(f"Payload file '{payload_path}': {e} The run would refuse it. "
                     "Nothing was written.")
        sys.exit(2)
    except OSError as e:
        log.critical(f"Failed to write configuration file: {e}. "
                     f"'{output_path}' was left unchanged.")
        sys.exit(1)
    except (AttributeError, TypeError) as e:
        # Raised while rendering, before anything is written.
        log.critical(f"Payload file '{payload_path}': a value has the wrong shape "
                     f"({type(e).__name__}: {e}). target_metric and skew_params take a "
                     "mapping, competing_noise and feature_dependence a list of mappings. "
                     "Nothing was written.")
        sys.exit(2)
    except (ValueError, MissingConfigKey) as e:
        if getattr(e, "code", None) is None:
            raise
        log.critical(f"Payload file '{payload_path}': {e} Nothing was written.")
        sys.exit(2)


if __name__ == "__main__":
    main()
