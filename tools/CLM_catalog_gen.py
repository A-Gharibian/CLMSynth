"""Regenerate the troubleshooting catalog.

For each diagnostic in the troubleshooting reference, write a config, run the
pipeline, and verify the expected code in the captured log. Output is grouped
by diagnostic band:

    troubleshooting_catalog/
        ValueError_1xx/            101..144   refused config (exit 2), except
                                              the codes in EXPECTED_EXIT_BY_CODE
        InfeasibleAllocation_15x/  150..154   label left out, run incomplete (exit 3),
                                              except the codes in EXPECTED_EXIT_BY_CODE
        KeyError_2xx/              201..209   required key missing, run stops (exit 2)
        Warnings_3xx/              301..312   non-fatal, run succeeds (exit 0)
        _data/                     byoc input CSVs for 127 and 133, kept so they rerun

A shipped item is a reproducible case of the troubleshooting manual. The cases
are YAML, so running one, or this script, needs the yaml extra
(pip install "clmsynth[yaml]"):

    cd docs/troubleshooting_catalog
    python -m clmsynth InfeasibleAllocation_15x/CLM-150.yaml --no-viz

Cases run with `--no-viz` because diagnostics do not depend on plots. Omitting
timestamps keeps captured logs identical when behavior is unchanged.

Usage (project interpreter, any working directory):

    python tools/CLM_catalog_gen.py [OUT_DIR] [--threaded]
"""

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from clmsynth._utils.compat import import_optional_dependency
from clmsynth.clm_errors import CODES

# The catalog is YAML, and stays YAML.
try:
    yaml = import_optional_dependency("yaml", "CLM_catalog_gen.py")
except ImportError as e:
    sys.exit(f"{e}.")

REPO = Path(__file__).resolve().parents[1]

def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    # A misspelled flag is refused, not taken for an OUT_DIR to write into.
    parser = argparse.ArgumentParser(description="Regenerate the troubleshooting catalog.")
    parser.add_argument("out_dir", nargs="?", type=Path,
                        default=REPO / "docs" / "troubleshooting_catalog",
                        help="default: docs/troubleshooting_catalog")
    parser.add_argument("--threaded", action="store_true",
                        help="run the cases in a thread pool, one worker per CPU")
    return parser.parse_args(argv)


ARGS = (
    _parse_args()
    if __name__ == "__main__" or (sys.argv and Path(sys.argv[0]).stem == Path(__file__).stem)
    else argparse.Namespace(out_dir=REPO / "docs" / "troubleshooting_catalog", threaded=False)
)
OUT = ARGS.out_dir.resolve()
BUILD = OUT.with_name(f".{OUT.name}.new")   # built here, then swapped into OUT
DATA_REL = "_data"            # byoc inputs, relative to the catalog root
SCRATCH_REL = "_scratch"      # per-case run output, folder deleted at the end
DATA = BUILD / DATA_REL
SCRATCH = BUILD / SCRATCH_REL

TABLES = {
    "1xx": "ValueError_1xx",
    "15x": "InfeasibleAllocation_15x",
    "2xx": "KeyError_2xx",
    "3xx": "Warnings_3xx",
}

def _check_out_dir() -> None:
    """Refuse an OUT_DIR that is a file, or a folder holding no catalog."""
    if not OUT.exists():
        return
    if not OUT.is_dir():
        raise SystemExit(f"refusing to delete '{OUT}': it is not a directory")
    if any(OUT.iterdir()) and not any((OUT / name).is_dir() for name in TABLES.values()):
        raise SystemExit(
            f"refusing to delete '{OUT}': it holds no catalog. Expected one of "
            f"{', '.join(sorted(TABLES.values()))} inside it. "
            "Pass an empty or non-existent OUT_DIR to build a new catalog.")


def _checked_rmtree(target: Path) -> None:
    """Empty a catalog folder, keeping the folder itself. Refuse a non-catalog target."""
    if not target.exists():
        return
    if not any(target == root or root in target.parents for root in (OUT, BUILD)):
        raise SystemExit(f"refusing to delete '{target}': it is outside '{OUT}' and '{BUILD}'")
    if not target.is_dir():
        raise SystemExit(f"refusing to delete '{target}': it is not a directory")
    _check_out_dir()
    for child in target.iterdir():
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()


def _clear_build() -> None:
    """Remove a build folder an earlier run left; refuse one holding anything else."""
    if not BUILD.exists():
        return
    ours = {*TABLES.values(), DATA_REL, SCRATCH_REL}
    if not BUILD.is_dir() or any(child.name not in ours for child in BUILD.iterdir()):
        raise SystemExit(f"refusing to delete '{BUILD}': it is not a catalog build folder")
    _checked_rmtree(BUILD)
    BUILD.rmdir()


def _swap_in() -> None:
    """Replace OUT's generated folders with the build's; anything else in OUT stays."""
    OUT.mkdir(parents=True, exist_ok=True)
    for name in (*TABLES.values(), DATA_REL):
        built, shipped = BUILD / name, OUT / name
        if shipped.exists():
            _checked_rmtree(shipped)
            shipped.rmdir()
        if built.exists():
            built.rename(shipped)
    BUILD.rmdir()


# --------------------------------------------------------------------------
# Base configuration: offline fabricated_data, N=800, K=4 (ids 0..3, 200 each)
# --------------------------------------------------------------------------

def base():
    return {
        "global_settings": {"data_source": "fabricated_data", "output_dir": "OUTPUT"},
        "fabricated_data_suite": {
            "batteries": ["fabricated"],
            "datasets": ["baseline_4class"],
            "seed": 42,
        },
        "label_generation": {
            "n_labels": 1,
            "source_labeling": "labels0",
            "seed": 42,
            "clm_label": {
                "num_classes": 4,
                "proportions": [0.25, 0.25, 0.25, 0.25],
                "balance": "unbalanced",
                "skew_rule": "geometric",
                "matching_mode": "custom",
                "assignment_matrix": [
                    {"clusters": [i], "label": i, "recall_target": 0.8} for i in range(4)
                ],
                "split_rule": "proportional_to_size",
                "spillover_rule": "proportional_to_marginal",
                "centroid_dependence": {"enabled": True, "profile": "linear", "favors": "core"},
            },
        },
    }


def byoc(code, name, n_clusters=65, n_per=3, blank_ids=0):
    """Write a byoc CSV and return a config pointing at it. `blank_ids` empties the
    cluster cell of that many rows, one per cluster from the first.

    The file is named `<code>_<name>.csv`, so every input in _data/ names the
    diagnostic that reads it."""
    stem = f"{code}_{name}"
    DATA.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    rows = []
    for k in range(n_clusters):
        for i in range(n_per):
            cid: int | str = k
            if i == 0 and k < blank_ids:
                cid = ""
            rows.append([float(rng.normal(k, 0.3)), float(rng.normal(k, 0.3)), cid])
    with open(DATA / f"{stem}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["Feature_1", "Feature_2", "cluster"])
        w.writerows(rows)

    cfg = base()
    cfg["global_settings"]["data_source"] = "byoc"
    del cfg["fabricated_data_suite"]
    cfg["byoc_suite"] = {
        "batteries": ["local"],
        "input_dir": DATA_REL,
        "datasets": [stem],
        "cluster_column": "cluster",
        "standardize": False,
        "seed": 42,
    }
    return cfg


def clm(cfg):
    return cfg["label_generation"]["clm_label"]


# --------------------------------------------------------------------------
# One builder per diagnostic.  Each returns a config dict.
# --------------------------------------------------------------------------

def c(**patch):
    """Base config with clm_label keys patched/removed (None removes)."""
    cfg = base()
    for k, v in patch.items():
        if v is None:
            clm(cfg).pop(k, None)
        else:
            clm(cfg)[k] = v
    return cfg


def single(**patch):
    patch.setdefault("single_match", {"cluster": 0, "label": 0})
    return c(matching_mode="single", assignment_matrix=None, **patch)


def labels_only(**patch):
    """Base config over the zero-feature preset: cluster ids, no geometry.

    A dataset with no feature columns, so the
    config can reach the [CLM-125] placement guard.
    """
    cfg = c(**patch)
    cfg["fabricated_data_suite"]["datasets"] = ["labels_only_4class"]
    return cfg


CASES = [
    # ---- 1xx : ValueError, refused config, exit 2 (except EXPECTED_EXIT_BY_CODE)
    ("1xx", 101, "matching_mode is not one of the four modes",
     lambda: c(matching_mode="bogus_mode")),
    # base()'s four-entry proportions stay in: 'perfect' does not read them, and
    # [CLM-102] is checked before any label sizing (it used to lose to [CLM-121]).
    ("1xx", 102, "perfect with M != K",
     lambda: c(matching_mode="perfect", num_classes=3, assignment_matrix=None)),
    ("1xx", 103, "single with M < 2",
     lambda: c(matching_mode="single", num_classes=1, proportions=[1.0],
               single_match={"cluster": 0, "label": 0}, assignment_matrix=None)),
    ("1xx", 104, "single_match.label out of range 0..M-1",
     lambda: single(single_match={"cluster": 0, "label": 9})),
    ("1xx", 105, "assignment_matrix cluster id not in the data",
     lambda: c(assignment_matrix=[{"clusters": [99], "label": 0, "recall_target": 0.8}])),
    ("1xx", 106, "explicit proportions do not sum to 1",
     lambda: c(proportions=[0.5, 0.5, 0.5, 0.5])),
    ("1xx", 107, "unknown skew_rule (unbalanced, no proportions)",
     lambda: c(proportions=None, skew_rule="bogus_rule")),
    ("1xx", 108, "unknown split_rule",
     lambda: c(split_rule="bogus_split",
               assignment_matrix=[{"clusters": [0, 1], "label": 0, "recall_target": 0.5}])),
    ("1xx", 109, "unknown spillover_rule",
     lambda: c(spillover_rule="bogus_spill")),
    ("1xx", 110, "unknown centroid_dependence.profile",
     lambda: c(centroid_dependence={"enabled": True, "profile": "bogus", "favors": "core"})),
    ("1xx", 111, "target_metric under perfect",
     lambda: c(matching_mode="perfect", assignment_matrix=None,
               target_metric={"type": "mcc", "value": 0.5})),
    ("1xx", 112, "target_metric.type not mcc/ari",
     lambda: c(target_metric={"type": "bogus", "value": 0.5})),
    ("1xx", 113, "target_metric.value outside [-1, 1]",
     lambda: c(target_metric={"type": "mcc", "value": 5.0})),
    ("1xx", 114, "target_metric under random",
     lambda: c(matching_mode="random", assignment_matrix=None,
               target_metric={"type": "mcc", "value": 0.5})),
    ("1xx", 115, "competing_noise under random",
     lambda: c(matching_mode="random", assignment_matrix=None,
               competing_noise=[{"cluster": 0, "label": 1, "share": 0.5, "favors": "boundary"}])),
    ("1xx", 116, "competing_noise.favors not core/boundary/random",
     lambda: c(competing_noise=[{"cluster": 0, "label": 1, "share": 0.5, "favors": "bogus"}])),
    ("1xx", 117, "competing_noise.share outside [0, 1]",
     lambda: c(competing_noise=[{"cluster": 0, "label": 1, "share": 5.0, "favors": "boundary"}])),
    ("1xx", 118, "competing_noise.label out of range",
     lambda: c(competing_noise=[{"cluster": 0, "label": 9, "share": 0.5, "favors": "boundary"}])),
    ("1xx", 119, "competing_noise.cluster not in the data",
     lambda: c(competing_noise=[{"cluster": 99, "label": 1, "share": 0.5, "favors": "boundary"}])),
    # No rule touches cluster 0, so its free capacity is 200 at EVERY alpha; two
    # competing_noise entries then over-claim it regardless of the recall level,
    # which is what makes every probed alpha infeasible. (Putting the noise on a
    # rule-claimed cluster does not work: at alpha=1 the rule fills it, leaving
    # nothing to claim, so the entries have no effect, the [CLM-305] case, and that
    # alpha stays feasible.) The log names the [CLM-152] that blocked the levels
    # before the [CLM-120]. The verdict holds for this dataset's cluster sizes
    # only, so the label is left out and the dataset is still written: exit 3,
    # see EXPECTED_EXIT_BY_CODE.
    ("1xx", 120, "target_metric: no feasible alpha at any recall level",
     lambda: c(target_metric={"type": "mcc", "value": 0.5},
               assignment_matrix=[{"clusters": [i], "label": i, "recall_target": 0.8}
                                  for i in (1, 2, 3)],
               competing_noise=[
                   {"cluster": 0, "label": 1, "share": 0.7, "favors": "random"},
                   {"cluster": 0, "label": 2, "share": 0.7, "favors": "random"},
               ])),
    ("1xx", 121, "proportions length != num_classes",
     lambda: c(proportions=[0.4, 0.3, 0.3],
               assignment_matrix=[{"clusters": [i], "label": i, "recall_target": 0.4}
                                  for i in range(3)])),
    ("1xx", 122, "target_metric.scope not pair/global",
     lambda: c(target_metric={"type": "mcc", "value": 0.5, "scope": "bogus"})),
    ("1xx", 123, "scope pair with type ari",
     lambda: single(target_metric={"type": "ari", "value": 0.5, "scope": "pair"})),
    ("1xx", 124, "scope pair outside single mode",
     lambda: c(target_metric={"type": "mcc", "value": 0.5, "scope": "pair"})),
    # The only config that can reach this guard. Every other dataset in every
    # source carries at least one feature column, so coords are never empty;
    # labels_only_4class carries cluster ids and nothing else, which is a valid
    # run in itself until spatial placement is asked for on top of it.
    ("1xx", 125, "spatial placement requested over a dataset with no features",
     lambda: labels_only(centroid_dependence={"enabled": True, "profile": "linear",
                                               "favors": "core"})),
    ("1xx", 126, "num_classes outside [1, 64]",
     lambda: c(num_classes=100, proportions=None, balance="balanced")),
    ("1xx", 127, "dataset cluster count K > 64 (byoc, 65 clusters)",
     lambda: byoc(127, "65_clusters", n_clusters=65)),
    ("1xx", 128, "concentrated_labels holds an id outside 0..M-1",
     lambda: c(spillover_rule="concentrated", concentrated_labels=[99])),
    ("1xx", 129, ("centroid_dependence.favors not core/boundary "
                  "(any other value previously meant boundary, silently)"),
     lambda: c(centroid_dependence={"enabled": True, "profile": "linear", "favors": "CORE"})),
    ("1xx", 130, "scope 'pair' with a spillover rule that can emit the target label",
     lambda: single(spillover_rule="uniform",
                    target_metric={"type": "mcc", "value": 0.6, "scope": "pair"})),
    # alpha exactly 0 is the break point: every dirichlet draw is 0 and the
    # engine's own normalization divides by their sum.
    ("1xx", 131, "skew_params out of range for the chosen skew_rule",
     lambda: c(proportions=None, skew_rule="dirichlet", skew_params={"alpha": 0.0})),
    # A case typo of the default: read as 'unbalanced' before [CLM-132], which
    # delivered base()'s proportions instead of ignoring them.
    ("1xx", 132, "balance is not 'balanced' or 'unbalanced'",
     lambda: c(balance="Balanced")),
    # byoc reports blank cluster cells as [CLM-133] and skips the dataset, the
    # same verdict the engine gives missing ids through the Python API. Mixed id
    # types and a coords row mismatch cannot come from a file: byoc reads one
    # column as one type and builds coords from the same rows.
    ("1xx", 133, "the dataset has missing cluster ids (byoc, blank cluster cells)",
     lambda: byoc(133, "missing_cluster_ids", n_clusters=4, n_per=10, blank_ids=2)),
    # A quoted "false" is a non-empty string: before [CLM-141] it switched
    # placement on.
    ("1xx", 141, "a value of the wrong type (centroid_dependence.enabled quoted)",
     lambda: c(centroid_dependence={"enabled": "false", "profile": "linear", "favors": "core"})),
    # Label 1 at the core and at the boundary of cluster 0. Before [CLM-142] the two
    # entries summed their points and kept the last favors: all of it went to the
    # boundary. The same code covers a cluster named twice in assignment_matrix.
    ("1xx", 142, "a cluster named twice for one label (competing_noise core and boundary)",
     lambda: c(competing_noise=[
         {"cluster": 0, "label": 1, "share": 0.3, "favors": "core"},
         {"cluster": 0, "label": 1, "share": 0.3, "favors": "boundary"},
     ])),
    # base()'s rule 1 makes label 1 a target of cluster 1.
    ("1xx", 144, "competing_noise on one of the cluster's own target labels",
     lambda: c(competing_noise=[{"cluster": 1, "label": 1, "share": 0.5, "favors": "boundary"}])),

    # ---- 15x : InfeasibleAllocationError, label left out, exit 3 --------
    ("15x", 150, "one rule's budget exceeds its clusters' capacity",
     lambda: c(proportions=[0.5, 0.2, 0.2, 0.1])),
    ("15x", 151, "two rules jointly over-claim one cluster",
     lambda: c(assignment_matrix=[
         {"clusters": [0], "label": 0, "recall_target": 0.8},
         {"clusters": [0], "label": 1, "recall_target": 0.8},
     ])),
    ("15x", 152, "competing_noise entries over-claim one cluster's leftovers",
     lambda: c(competing_noise=[
         {"cluster": 0, "label": 1, "share": 0.7, "favors": "random"},
         {"cluster": 0, "label": 2, "share": 0.7, "favors": "random"},
     ])),
    ("15x", 153, "two assignment_matrix rules name the same label and over-claim it",
     lambda: c(assignment_matrix=[{"clusters": [0], "label": 0, "recall_target": 0.6},
                                  {"clusters": [1], "label": 0, "recall_target": 0.6}])),
    ("15x", 154, "target_metric strict: the delivered value is outside the tolerance",
     lambda: c(num_classes=3, proportions=[0.34, 0.33, 0.33],
               assignment_matrix=[{"clusters": [i], "label": i} for i in range(3)],
               target_metric={"type": "mcc", "value": 0.99, "max_iter": 15, "strict": True})),

    # ---- 2xx : MissingConfigKey, run stops, exit 2 ----------------------
    ("2xx", 201, "num_classes missing", lambda: c(num_classes=None)),
    ("2xx", 202, "matching_mode missing", lambda: c(matching_mode=None)),
    ("2xx", 203, "skew_rule missing (unbalanced, no proportions)",
     lambda: c(proportions=None, skew_rule=None)),
    ("2xx", 204, "single_match missing under single",
     lambda: c(matching_mode="single", assignment_matrix=None, single_match=None)),
    ("2xx", 205, "cluster missing inside single_match",
     lambda: single(single_match={"label": 0})),
    ("2xx", 206, "assignment_matrix missing under custom",
     lambda: c(assignment_matrix=None)),
    ("2xx", 207, "clusters missing inside a rule",
     lambda: c(assignment_matrix=[{"label": 0, "recall_target": 0.8}])),
    ("2xx", 208, "recall_target missing inside a rule (no target_metric)",
     lambda: c(assignment_matrix=[{"clusters": [0], "label": 0}])),
    ("2xx", 209, "value missing inside target_metric",
     lambda: c(target_metric={"type": "mcc"})),

    # ---- 3xx : warnings, run succeeds ------------------------------------
    ("3xx", 301, "balance balanced with explicit proportions",
     lambda: c(balance="balanced")),
    ("3xx", 302, "perfect ignores proportions/balance/skew_rule/skew_params",
     lambda: c(matching_mode="perfect", assignment_matrix=None)),
    ("3xx", 303, "target_metric present with per-rule recall_target",
     lambda: c(target_metric={"type": "mcc", "value": 0.5, "tolerance": 0.2})),
    # The 160 points the rules leave are drawn uniformly over the four labels, so
    # the counts leave their 200 each.
    ("3xx", 304, "spillover_rule 'uniform' does not keep the label counts",
     lambda: c(spillover_rule="uniform")),
    ("3xx", 305, "competing_noise on a cluster with no unclaimed points",
     lambda: c(assignment_matrix=[{"clusters": [0], "label": 0, "recall_target": 1.0}],
               proportions=[0.25, 0.25, 0.25, 0.25],
               competing_noise=[{"cluster": 0, "label": 1, "share": 0.5, "favors": "random"}])),
    ("3xx", 306, "target_metric did not converge within tolerance",
     lambda: c(num_classes=3, proportions=[0.34, 0.33, 0.33],
               assignment_matrix=[{"clusters": [i], "label": i, "recall_target": 0.8}
                                  for i in range(3)],
               target_metric={"type": "mcc", "value": 0.99, "tolerance": 0.001, "max_iter": 15})),
    ("3xx", 307, "scope pair target outside the pair's reachable range",
     lambda: single(target_metric={"type": "mcc", "value": 0.01, "scope": "pair"})),
    ("3xx", 308, "scope pair resizes the target label",
     lambda: single(target_metric={"type": "mcc", "value": 0.6, "scope": "pair"})),
    # The search scores its probes on target_metric.probe_seed; the delivered
    # labeling is generated on the run seed (label_generation.seed, 42 here).
    # Without probe_seed the two are one stream, the search scores exactly what
    # is delivered, and a missed target is [CLM-306] alone. An explicit
    # probe_seed other than the run seed opens the gap 309 reports: here the
    # search meets the tolerance on its own stream (mcc 0.5000) while the
    # delivered labeling lands outside it (0.4750), so the log shows [CLM-309]
    # without [CLM-306].
    ("3xx", 309, ("explicit probe_seed: the delivered target_metric misses the "
                  "tolerance the search met"),
     lambda: c(target_metric={"type": "mcc", "value": 0.5, "tolerance": 0.01,
                              "probe_seed": 10})),
    # The pair scope's check of the delivered value. Unlike 309 there is no search
    # whose stream could differ: the target label is sized to an integer number
    # of points, so the achieved coefficient lands on a discrete ladder and
    # essentially never equals the request exactly; tolerance 0 makes that
    # visible.
    ("3xx", 310, "delivered pair mcc outside tolerance",
     lambda: single(target_metric={"type": "mcc", "value": 0.6, "scope": "pair",
                                    "tolerance": 0.0})),
    # base()'s centroid_dependence is on. The dataset has no features, so in any
    # other mode this config is refused with [CLM-125].
    ("3xx", 311, "centroid_dependence under random",
     lambda: labels_only(matching_mode="random", assignment_matrix=None)),
    ("3xx", 312, "concentrated_labels without spillover_rule concentrated",
     lambda: c(concentrated_labels=[1])),
]


# Exit code the shipped logs record for each table. A 1xx refuses the config (2),
# also when it skips the only dataset. 3 is a run whose only dataset was written
# without its label: [CLM-120] is judged against that dataset's cluster sizes and
# leaves out only the label, as the 15x codes do. A 2xx key has no default, so it
# stops the run (2). [CLM-133] comes from byoc's import checks, before labeling:
# the source could not deliver the dataset, 1 as for a CSV that is not there.
# [CLM-153] needs no dataset, so without a target_metric it refuses the config
# before the first one (2); under a target_metric it is caught per probe instead.
EXPECTED_EXIT = {"1xx": 2, "15x": 3, "2xx": 2, "3xx": 0}
EXPECTED_EXIT_BY_CODE = {120: 3, 133: 1, 153: 2}


def expected_exit(table, code):
    return EXPECTED_EXIT_BY_CODE.get(code, EXPECTED_EXIT[table])


_TIMESTAMP = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3} - ", re.M)
_RUN_DIR = re.compile(r"\d{8}_\d{6}_[A-Za-z]+(?:_\d+)?")


def normalise(log: str) -> str:
    """Strip everything that changes between two runs of identical behavior.
    """
    log = _TIMESTAMP.sub("", log)
    log = _RUN_DIR.sub("{run}", log)
    log = log.replace("\\", "/")
    # Absolute paths are machine-specific; the cases run in the build folder.
    return log.replace(str(BUILD).replace("\\", "/"), "{catalog}")


def _emitted(table: str, expect: str, log: str) -> bool:
    """Whether `log` emitted `expect` as a primary diagnostic of `table` rather than
    mentioning it inside another record's prose or probe summary."""
    tag = re.escape(expect)
    pattern = (rf"^WARNING - {tag}(?: |$)" if table == "3xx"
               else rf"^(?:CRITICAL|ERROR) - (?:[^\[\n]*?: |  - ){tag}(?: |$)")
    return re.search(pattern, log, re.M) is not None


def run_case(table, code, desc, builder, expect):
    folder = BUILD / TABLES[table]
    folder.mkdir(parents=True, exist_ok=True)
    cfg = builder()

    # Relative to the catalog root, the working directory below, so the shipped
    # fixture is exactly what ran and a reader can rerun it by cd-ing there.
    run_dir = SCRATCH / f"CLM-{code}"
    _checked_rmtree(run_dir)
    cfg["global_settings"]["output_dir"] = f"{SCRATCH_REL}/CLM-{code}"

    cfg_path = folder / f"CLM-{code}.yaml"
    rel_cfg = f"{TABLES[table]}/CLM-{code}.yaml"
    header = (f"# [CLM-{code}] {desc}\n"
              f"# Regenerated against the shipped engine by tools/CLM_catalog_gen.py\n"
              f"# in the CLMSynth source repository.\n"
              f"# Reproduce: cd to this catalog's root, then\n"
              f"#     python -m clmsynth {rel_cfg} --no-viz\n")
    cfg_path.write_text(header + yaml.dump(cfg, sort_keys=False, default_flow_style=False),
                        encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, "-m", "clmsynth", rel_cfg, "--no-viz"],
        cwd=BUILD, capture_output=True, text=True, encoding="utf-8", check=False,
    )
    log = normalise((proc.stdout or "") + (proc.stderr or ""))
    (folder / f"CLM-{code}.log").write_text(
        f"$ python -m clmsynth {rel_cfg} --no-viz\n"
        f"# exit code: {proc.returncode}\n\n{log}", encoding="utf-8")

    # Match the emitted record head for `table`, not bare "CLM-123" in paths or
    # cross-references like "([CLM-307])" inside another diagnostic's message.
    return _emitted(table, expect, log), proc.returncode, log


def duplicate_case_codes() -> list[int]:
    """Codes listed more than once in CASES."""
    counts = Counter(case[1] for case in CASES)
    return sorted(code for code, n in counts.items() if n > 1)


def check_builder_coverage():
    """Every registry code must have a builder here.

    Returns the codes with no builder, and the builders with no code.

    A missing builder stops the run before any files are written.
    """
    built = {case[1] for case in CASES}
    built_without_code = {c for c in built if c not in CODES}
    return sorted(set(CODES) - built), sorted(built_without_code)


def judge_case(case):
    """Run one CASES entry and return its row of the report."""
    table, code, desc, builder = case
    expect = f"[CLM-{code}]"
    want = expected_exit(table, code)
    try:
        hit, rc, _log = run_case(table, code, desc, builder, expect)
    except Exception as exc:                     # broad by design: reporting
        return (table, code, "BUILD-ERROR", f"{type(exc).__name__}: {exc}",
                f"- (expected {want})")
    note = f"matched {expect!r}" if hit else f"EXPECTED {expect!r} NOT FOUND"
    if not hit:
        status = "MISS"
    elif rc == want:
        status = "ok"
    else:
        status = "BAD-EXIT"
    return (table, code, status, note, f"{rc} (expected {want})")


def main(threaded=False):
    duplicates = duplicate_case_codes()
    if duplicates:
        print(f"ABORT: duplicate code(s) in CASES: {duplicates}")
        return 1
    missing, built_without_code = check_builder_coverage()
    if missing:
        print(f"ABORT: {len(missing)} registry code(s) have no builder in this file: "
              f"{missing}")
        print("Regenerating now would drop them from the catalog. Add a CASES entry "
              "for each, then re-run.")
        return 1
    print(f"builder coverage: {len(CODES)} registry codes, all built.\n")
    if built_without_code:
        print(f"WARNING: {len(built_without_code)} builder(s) have no registry code "
              f"({built_without_code}). Regenerating writes a shipped fixture for a "
              "diagnostic the engine can no longer emit. Drop the CASES entry, or "
              "re-register the code.\n")

    # Before anything is written, not only before something is emptied: a
    # catalog generated into a non-empty folder scatters its files there.
    _check_out_dir()
    _clear_build()
    # Made once here, not by the first cases to run at the same time.
    SCRATCH.mkdir(parents=True)
    # Each case has its own config, log and run folder, and its own input file
    # in _data/, so they can run at once. map keeps CASES order for the report.
    workers = (os.cpu_count() or 1) if threaded else 1
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(judge_case, CASES))

    _checked_rmtree(SCRATCH)
    if SCRATCH.exists():
        SCRATCH.rmdir()

    print(f"{'table':<6}{'code':<7}{'status':<12}{'note':<40}exit")
    print("-" * 84)
    miss = 0
    for table, code, status, note, exit_col in results:
        if status != "ok":
            miss += 1
        print(f"{table:<6}{code:<7}{status:<12}{note:<40}{exit_col}")
    print("-" * 84)
    print(f"{len(results) - miss}/{len(results)} produced their expected diagnostic "
          "with the expected exit code")
    if miss:
        print(f"'{OUT}' is unchanged; this run's catalog is in '{BUILD}'.")
        return 1
    # Only the generated folders: a handwritten file next to them survives.
    _swap_in()
    return 0


if __name__ == "__main__":
    sys.exit(main(threaded=ARGS.threaded))
