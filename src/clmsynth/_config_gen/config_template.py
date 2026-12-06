# SPDX-License-Identifier: MIT
# _config_gen/config_template.py
"""The commented YAML template that generate_config.py renders into a
runnable pipeline config. Placeholders are filled via str.format, so the
braces here are template slots, not f-string expressions. The {sizing} slot
takes SIZING_TEMPLATE, or PERFECT_SIZING under matching_mode 'perfect', which
reads none of its keys."""

from ..dataset_sources import SOURCES

__all__ = ["PERFECT_SIZING", "SIZING_TEMPLATE", "YAML_TEMPLATE"]

YAML_TEMPLATE = """\
global_settings:
  data_source: {data_source}  # """ + " | ".join(SOURCES) + """
  output_dir: {output_dir}    # base folder; created on the run, one timestamped subfolder per run

# --- {data_source_suite_key} CONFIGURATION ---
{data_source_suite_key}:
  batteries: {batteries}   # "all" or a list, e.g. ["wut"]
  datasets: {datasets}     # "all" or a list, e.g. ["smile"]
  seed: {source_seed}{byoc_extra}

# --- LABEL GENERATION ---
label_generation:
  n_labels: {n_labels}          # produces Label_0, Label_1, ...
  source_labeling: {source_labeling}
  seed: {label_seed}

  # --- CLUSTER-LABEL MATCHING (CLM) CONFIGURATION ---
  clm_label:
    # 1. CARDINALITY & PROPORTIONS
    num_classes: {num_classes}  # Number of classes in each generated label column{sizing}

    # 3. MATCHING MODE
    # Options: 'perfect', 'single', 'random', 'custom'
    matching_mode: {matching_mode}

    # Used ONLY if matching_mode is 'single'
    single_match:
{single_match}

    # Used ONLY if matching_mode is 'custom'
    assignment_matrix:
{assignment_matrix}

    # 4. SPLIT ACROSS CLUSTERS AND SPILLOVER OF LEFTOVER (NOISE) POINTS
    # Options: 'proportional_to_size' or 'equal'
    split_rule: {split_rule}
    # Options: 'proportional_to_marginal', 'uniform', 'concentrated'
    # Only 'proportional_to_marginal' keeps the label sizes above exact.
    spillover_rule: {spillover_rule}{concentrated_labels}{competing_noise}{target_metric}

    # 5. SPATIAL ASSIGNMENT (CENTROID PROXIMITY)
    centroid_dependence:
      enabled: {centroid_enabled}  # If false, which points of a cluster get each label is random
      profile: {centroid_profile}  # Options: 'linear', 'exponential', 'step'
      favors: {centroid_favors}    # Options: 'core', 'boundary'{steepness}{feature_dependence}
"""

SIZING_TEMPLATE = """
    proportions: {proportions}  # Must sum to 1.0.

    # 2. BALANCE
    # 'balanced': uniform 1/M split, proportions ignored.
    # 'unbalanced': 'proportions' above used directly if set;
    #   otherwise falls through to skew_rule below.
    balance: {balance}
    # Used when balance is 'unbalanced' and proportions is empty or unset.
    # Options: 'geometric', 'dominant_minority', 'dirichlet'
    skew_rule: {skew_rule}{skew_params}"""

PERFECT_SIZING = """

    # 2. BALANCE: not used by 'perfect', where label i has the size of cluster i."""
