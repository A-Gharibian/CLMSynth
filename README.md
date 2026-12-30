<!--suppress SpellCheckingInspection -->
# Cluster–label matched dataset synthesizer

[![PyPI](https://img.shields.io/pypi/v/clmsynth)](https://pypi.org/project/clmsynth/)
[![Release](https://img.shields.io/github/v/release/A-Gharibian/CLMSynth?include_prereleases&sort=semver)](https://github.com/A-Gharibian/CLMSynth/releases)
[![Python](https://img.shields.io/badge/python-3.13%20%7C%203.14%20%7C%203.15-blue)](https://github.com/A-Gharibian/CLMSynth/blob/main/pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow)](https://github.com/A-Gharibian/CLMSynth/blob/main/LICENSE.txt)
[![CI](https://img.shields.io/github/actions/workflow/status/A-Gharibian/CLMSynth/ci.yml?branch=main&label=CI)](https://github.com/A-Gharibian/CLMSynth/actions/workflows/ci.yml)
[![Project status: active](https://img.shields.io/badge/repo%20status-active-brightgreen)](https://www.repostatus.org/#active)
[![Cite](https://img.shields.io/badge/cite-CITATION.cff-blueviolet)](https://github.com/A-Gharibian/CLMSynth/blob/main/CITATION.cff)

CLMSynth is a synthetic dataset and label generator for benchmarking semi-supervised
learning algorithms and cluster–label matching metrics. It enables researchers to generate
class labels with a specified target (Adjusted Rand Index or MCC) relative to cluster
assignments, including scenarios with different numbers of classes and clusters.

A generated dataset carries the original features, the ground-truth cluster IDs, and one or more synthetic
labels whose relationship to those clusters is characterized by a user-defined configuration.

## Install

Requires Python 3.13 or newer (PyPI). Tested on Python 3.12, which can be installed from
source (not available from PyPI). Does not run on Python 3.11 or older.

```bash
pip install "clmsynth[yaml,viz]"
```

This installs the console
scripts `clmsynth`, `clmsynth-config`, and `clmsynth-wizard`. The `yaml` extra adds
PyYAML, which reads and writes config files other than `.json`; the wizard and
`clmsynth-config` need it. The `viz` extra adds matplotlib, which draws the plots in
`png/`; `pip install clmsynth` alone runs the engine, `run_pipeline`, and `.json` configs.

**Start with the wizard.** `clmsynth-wizard` asks a question per setting and
writes a runnable config, which is the entry point that needs no files from the
repository. `clmsynth-config` renders a config from a payload file
instead; the repository's `docs/examples/` holds one, `hepta_payload.yaml`, and two
offline configs, `example_config.json` and `target_ari_config.json`. The package ships none of them.

Working on CLMSynth itself, from a clone:

```bash
pip install -e ".[test]"
```

<!--
Or as a conda environment:

```bash
conda env create -f environment.yml
conda activate clmsynth
```
-->

Optional, depending on which source/utility you use:

```bash
pip install git+https://github.com/CN-TU/mdcgenpy    # only needed for data_source: "mdcgen"
```

## Use directly

**CLMSynth** integrates with both downstream and upstream Python pipelines,
and can run without a config file (`load_config` is the only thing that reads one).
For example, you can run: `your algorithm → CLMSynth → measure → tune the
algorithm`. The engine is a pure function of two arrays, a dictionary, and a seed.
The dictionary below (from the `clm_label` documented in the manual) runs directly:

```python
import numpy as np
from clmsynth import generate_clm_labels, clustering_mcc

clusters = np.repeat([0, 1, 2], 200)                        # an arbitrary ground truth
X = np.repeat([[0., 0.], [5., 0.], [0., 5.]], 200, axis=0)  # a feature space, shape (n, d)
# configuration that can also be supplied through a YAML file:
cfg = {
    "num_classes": 3,
    "matching_mode": "custom",
    "assignment_matrix": [{"clusters": [k], "label": k} for k in range(3)],
    "target_metric": {"type": "mcc", "value": 0.6, "tolerance": 0.01},
}

for target in (0.2, 0.4, 0.6, 0.8):
    cfg["target_metric"]["value"] = target
    labels = generate_clm_labels(clusters, X, cfg, rng=42)    # pandas.Series, one entry per point
    achieved = clustering_mcc(clusters, labels)               # 0.1925, 0.4025, 0.6075, 0.8025
    ...                                                       # pass the dataset to an algorithm.
```

For several labels attached to one dataset rather than one label per call, the route
is `build_context` → `generate_additional_labels` → `DatasetContext.to_dataframe`,
which ends in a frame of features, with `Cluster_n` and `Label_n` columns. A fetcher's
frame is only a `DataFrame` carrying a `GroundTruth_*` column so that a
local array can be built without going through the data source route.

### Generate synthetic datasets with a target Adjusted Rand Index (ARI)

`target_metric` also solves for a requested Adjusted Rand Index (`type: "ari"`), including
when the number of synthetic classes differs from the number of ground-truth clusters.
Below, 3 balanced classes are generated across 4 clusters (`K = 4`, `M = 3`, with label `0`
spanning clusters `0` and `1`) at a target `ARI = 0.5`:

```python
import numpy as np
from clmsynth import clustering_ari, generate_clm_labels

clusters = np.repeat([0, 1, 2, 3], 200)                              # 4 clusters, 800 points
X = np.repeat([[0., 0.], [5., 0.], [0., 5.], [5., 5.]], 200, axis=0)

cfg = {
    "num_classes": 3,                                                # 3 classes != 4 clusters
    "balance": "balanced",
    "matching_mode": "custom",
    "assignment_matrix": [
        {"label": 0, "clusters": [0, 1]},                            # merge clusters 0 and 1
        {"label": 1, "clusters": [2]},
        {"label": 2, "clusters": [3]},
    ],
    "target_metric": {"type": "ari", "value": 0.5, "tolerance": 0.01},
}

report = {}
labels = generate_clm_labels(clusters, X, cfg, report=report, rng=42)
achieved = clustering_ari(clusters, labels)
print(f"requested={cfg['target_metric']['value']:.2f}, achieved={achieved:.4f} "
      f"(ceiling={report['ceiling']:.4f})")
# requested=0.50, achieved=0.4991 (ceiling=0.7994)
```

The standalone offline config `docs/examples/target_ari_config.json` runs the same
4-cluster → 3-class `ARI = 0.5` specification through the CLI (`clmsynth docs/examples/target_ari_config.json`).

**Reading `tolerance` when an exact target is infeasible.** Allocation places whole points,
and unequal or imbalanced group counts cap the highest ARI any labeling with those sizes can
reach (`report["ceiling"]`, here `0.7994`; rule constraints can hold a configuration lower,
recorded in `report["highest"]`). `tolerance` (default `0.01`) sets the `value ± tolerance`
band accepted as a match. When a target cannot be reached within `tolerance`—for example,
requesting `value: 0.9` above the `0.7994` ceiling—the solver logs `[CLM-306]` and still
returns the closest feasible labeling, so always read the measured `clustering_ari(clusters, labels)`
(or `report["achieved"]`) as the delivered value. Adding `"strict": true` to `target_metric`
refuses a result outside `value ± tolerance` with `InfeasibleAllocationError` (`[CLM-154]`) instead.

### Diagnostics

Every error and warning the engine raises carries a `[CLM-###]` code
(`1xx` config `ValueError`, `15x` `InfeasibleAllocationError`, `2xx` `MissingConfigKey` (a `KeyError` subclass), and `3xx` warnings),
defined in `clm_errors.py`. The full catalog is available in the CLMSynth
User Manual under the *Configuration Troubleshooting Reference* section. Each code
has a reproducible case in `docs/troubleshooting_catalog/`, a YAML config and the
log it produced; running and reproducing the catalog needs the `yaml` extra.

An invalid configuration 1xx error aborts the whole run for every dataset except
[CLM-102/105/119/125/127/133], which are raised against each dataset's own cluster count,
cluster IDs, or feature columns, so a configuration failure for one dataset does not apply to a batch of datasets.
[CLM-120] (no recall level of a `target_metric` fits a dataset) leaves only that dataset's
label out: the dataset is still written, and the run continues. So does [CLM-154], a
`target_metric` with `strict: true` that misses its tolerance.
A missing required key (2xx) stops the run too: such a key has no default, so no dataset
can be labeled.
For BYOC, [CLM-104] and [CLM-105] are additionally checked across the whole batch before
any work begins, so an ID mismatch refuses the run before a file is written and names
every erroneous dataset; everything else is reported per dataset, and the run continues.

**Diagnostics are either exceptions or logged (but not returned).**
For example, requesting `mcc: 0.9` against clusters of 300/200/100 returns an ordinary `Series` of the right
length with the right label counts but with the achieved MCC of `0.5196`, which is
the same solution obtained if `0.6` were requested as a target. The result logs and plots report the achieved target.

| band                                | is           | how you read the code                             |
|-------------------------------------|--------------|---------------------------------------------------|
| `[CLM-1xx]` `[CLM-15x]` `[CLM-2xx]` | an exception | `e.code`: `except ValueError as e: e.code == 102` |
| `[CLM-3xx]`                         | a warning    | match `[CLM-###]` in the message text             |

For troubleshooting the warnings and exceptions, refer to the troubleshooting section of the user manual.

## Quick start

**The wizard:** run `clmsynth-wizard`. It asks a question for every setting,
writes the config as YAML or JSON,
and can run the pipeline. It works for every source, including user-provided (`byoc`) data.
CLMSynth is fully functional from a config file; the wizard helps to *create* one.

1. Generate a config (edit a copy of `docs/examples/hepta_payload.yaml`, or pass
   your own file). The example payload labels `fcps/hepta` [[4]](#references) from `clustbench`: 212 points
   in 3-D, 7 clusters, one rule per cluster. The `clm_label` block is checked with the
   engine's own checks before it is written; validation requiring the dataset is performed during the run.

   ```bash
   clmsynth-config docs/examples/hepta_payload.yaml   # writes test_data_config.yaml
   clmsynth-config my_payload.yaml    # or your own payload (and optionally an output path)
   clmsynth-config my_payload.yaml my_config.json   # a .json output path writes JSON
   ```

2. Run the pipeline:

   ```bash
   clmsynth                   # reads test_data_config.yaml
   clmsynth my_config.yaml    # or an explicit config path
   clmsynth docs/examples/example_config.json   # offline: no network, no extra
   clmsynth my_config.yaml --no-viz   # skip the plots; matplotlib is never imported
   clmsynth my_config.yaml --keep-failed   # keep a failed run's config and log
   clmsynth a.json b.json c.yaml --jobs 2  # a batch: each config in its own process
   clmsynth sweep/ --jobs 2 --viz          # a folder's configs as a batch, with plots
   clmsynth my_config.yaml --cache         # keep its datasets for the next run (a batch does)
   clmsynth my_config.yaml --allow-network-paths   # Windows: output or input on a \\server\share
   ```

   `python -m clmsynth` runs the same command. A tool that can only run a script *file*, not
   `-m`, cannot use the installed `__main__.py`;
   give it a two-line wrapper instead:

   ```python
   # run_clmsynth.py
   from clmsynth.__main__ import main
   main()
   ```

   Then run `run_clmsynth.py` with the usual `clmsynth` arguments.
   A single run draws the plots whenever matplotlib is installed; a batch draws them only with
   `--viz`, which exits 1 when matplotlib is not installed or cannot be imported. A folder adds the configs directly inside
   it, sorted by name, and must hold one format only (`.json`, or `.yaml`/`.yml`); a folder holding
   run folders is refused. A config named twice, however its path is written, runs once.
   In a batch, every config is a run of its own:
   `--jobs` (default 1) sets how many run at once. Above 1, each run gets `OMP_NUM_THREADS`,
   `OPENBLAS_NUM_THREADS`, and `MKL_NUM_THREADS` of 1 unless you set them, so the runs do not each start a thread per core. A SIGTERM to the batch process alone starts no further configs and lets the running ones finish.

## Output

Each run creates a folder:

```
OUTPUT/{YYYYMMDD}_{HHMMSS}_{Source}/
├── info/
│   ├── {YYYYMMDD}_{HHMMSS}_{Source}.yaml    # the config as the run read it, .json for a
│   │                                        #   .json config: defaults filled in, seeds
│   │                                        #   and datasets as they ran
│   ├── {YYYYMMDD}_{HHMMSS}_{Source}.log     # the run's log
│   └── {source}-{battery}-{dataset}.txt     # seeds + config + MCC/ARI (as shown on plots);
│                                            #   under scope: pair, the reachable pair MCC;
│                                            #   under a target, what the engine reported;
│                                            #   for mdcgen, which features are noise
├── csv/{source}-{battery}-{dataset}.csv     # features + Cluster_n + Label_n
├── png/{source}-{battery}-{dataset}-Cluster_0.png
└── png/{source}-{battery}-{dataset}-Label_0.png   # one per generated label
```

- `{Source}` is the display name: `clustbench` → **Clustbench**, `mdcgen` → **MDCGen**,
  `fabricated_data` → **Fabricated**, `byoc` → **BYOC**, Bring Your Own Clusters.
- The base folder is `global_settings.output_dir` (default `OUTPUT`).
- On Windows, a network share (`\\server\share\...`) in `output_dir` or
  `byoc_suite.input_dir` exits 2 unless the run is given `--allow-network-paths`:
  opening a share signs Windows in to that server as you, so a shared config could
  collect your credentials. A share mapped to a drive letter runs; so do WSL folders
  (`\\wsl.localhost\...`).
- A run that fails before writing a dataset removes its folder. `--keep-failed`
  keeps it, with the config and the log of why it failed.
- **Exit status:**
  - 0: every dataset written with all its labels.
  - 1: nothing written, for a reason beyond the config: a dataset with a missing source (such as a failed download), a data CSV that is unreadable
    or refused by BYOC's import checks, an output folder
    that cannot be created, PyYAML missing for a `.yaml` config, matplotlib
    missing for `--viz`, or a system crash.
  - 2: the command line or the config is wrong: a usage error, a missing or
    malformed config, a folder of configs that is refused, `batteries` or `datasets` unset or naming what the
    source does not understand, a missing required key (`[CLM-2xx]`) or a `[CLM-1xx]` refusal. `clmsynth-config` exits 2 for a payload that is missing, malformed, or of the wrong shape.
  - 3: incomplete: some datasets written, others skipped or without all their
    labels.
  - 130: interrupted (Ctrl-C or SIGINT), 143: terminated (SIGTERM).

  BYOC exits 2 if a requested dataset name is unknown at selection time, but if a selected CSV becomes unavailable during processing, it exits 1 when nothing was written or 3 when another dataset was written.

  Any other status (as far as checked) comes from the shell, the scheduler, or a wrapper such as `timeout` or `xargs`; a `[CLM-nnn]` code with the same number is unrelated. A batch reads its configs as a run reads its datasets: 0 when every config exited 0, 3 when some wrote their datasets and others did not, otherwise 1, or 2 when every config exited 2.
- **Column naming:** ground-truth class labeling such as `Cluster_0`, `Cluster_1`, …
  (by position, `source_labeling: labels0` surfaces as `Cluster_0`); generated
  labels become `Label_0`, `Label_1`, … (0-indexed, one per `n_labels`).
- The MCC/ARI printed in each plot subtitle and in the `.txt` summary are
  computed from the output CSV.

### Data sources

- **`clustbench`**, geometries from Gagolewski's **A Framework for Benchmarking Clustering Algorithms**
  [[1]](#references), downloaded from the framework's data repository (`clustering-data-v1`, v1.1.0)
  when a run uses this source. CLMSynth neither ships nor imports any of it; the source key is named after the
  framework's own Python package, `clustbench`. Every available reference labeling (`labels0`, `labels1`, …) is
  fetched. Cite [[1]](#references), the suite version, and each dataset's own references.
- **`mdcgen`**, fully synthetic geometries via `mdcgenpy` [[2]](#references).
  Use when specific properties (dimensionality, overlap, outliers) are needed that the clustering-benchmarks
  datasets may not cover. Its presets, by battery:

  | Battery       | Datasets                                                                                                                                                                   |
  |---------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
  | `basic`       | `blobs_2d_5c`, `blobs_3d_10c`                                                                                                                                              |
  | `high_dim`    | `hd_50d_5c`, `hd_100d_10c`                                                                                                                                                 |
  | `challenging` | `overlapping_2d`, `noisy_3d` (75 outliers)                                                                                                                                 |
  | `noise_dims`  | `noise_5d_2n` (two noise features in every cluster), `noise_5d_per_cluster` (noise features chosen per cluster)                                                            |
  | `varied`      | `sizes_2d_4c`, `min_size_3d_6c`, `ki_coeff_3d_6c` (cluster sizes), `mixed_dist_2d_3c` (a distribution per cluster), `correlated_3d_4c`, `axis_aligned_2d_4c` (no rotation) |

  A preset defines the arguments for mdcgenpy's `ClusterGenerator`, and any other key of `mdcgen_suite` goes to it
  under mdcgenpy's own name, such as `n_samples`, `n_feats`, `compactness_factor`, `outliers`, or `n_noise`.
  mdcgenpy labels its outliers `-1`, which a run reads as one more cluster: a dataset has them only where the
  preset or `mdcgen_suite.outliers` names a count. The summary `.txt` of an `mdcgen` dataset records which features
  carry cluster structure and which are noise.
- **`fabricated_data`**, the default `data_source`, offline. Cluster IDs are integers `0..K-1`, as in the other generated sources;
  the generator's readable class names are mapped to codes on import. The `labels_only_4class` preset emits
  **cluster IDs with no feature columns at all**, a valid CLM run, since recall, balance, allocation, and spillover
  do not need feature values.
- **`byoc`**, bring-your-own-clusters: your own CSV with feature columns and one cluster-id column (see below).

### Dataset cache

A batch keeps each `clustbench` and `mdcgen` dataset it fetches and reads it back the next
time, so a sweep downloads or generates each dataset once, apart from runs that start
together and fetch the same one; `--no-cache` turns this off. A single run uses the cache
only with `--cache`. A fetch that warned, such as a download short of a labeling, is not kept in the cache.
An entry belongs to its source, battery, dataset, `<source>_suite` keys (a
clustbench `base_url`, an mdcgen key) and, for `mdcgen`, the seed; one kept by another
version of `clmsynth`, `numpy`, `pandas`, or `mdcgenpy` is fetched again. `byoc` and
`fabricated_data` are never cached.

The cache is in `CLMSYNTH_CACHE_DIR` when it is set, otherwise in `~/.cache/clmsynth` on Linux
(`$XDG_CACHE_HOME/clmsynth` when set), `~/Library/Caches/clmsynth` on macOS, and
`%LOCALAPPDATA%\clmsynth\Cache` on Windows. Nothing is removed on its own, and the folder is
safe to delete at any time.

### Bring-your-own-clusters (`byoc`)

Point the pipeline at your own CSV containing feature columns with **exactly one** cluster-id column, and it generates CLM labels
against *your* clusters:

```yaml
global_settings:
  data_source: "byoc"
  output_dir: "OUTPUT"

byoc_suite:
  batteries: ["local"]          # fixed label, kept for pipeline uniformity
  input_dir: "INPUT"            # folder holding your CSV(s)
  datasets: ["my_clusters"]     # file STEMS (no ".csv"); one output per file
  cluster_column: "group"       # the single ground-truth cluster column
  tag_columns: ["outcome"]      # optional: carried through, never features
  standardize: false            # optional: min-max rescale features to [0,1] at import
  seed: 42

label_generation:
  # ... identical to any other source ...
  clm_label:
    num_classes: 2
    matching_mode: "perfect"
```

- Every column other than `cluster_column` becomes a feature unless `tag_columns` names it
  (original names are kept, so plot axes show them as imported). Features must be numeric;
  a non-numeric column that is not declared a tag **rejects the file**.
- **`tag_columns`** lists columns that travel with the data without entering the CLM matching: an outcome variable,
  a second labeling from another method, or an identifier. They are copied to the output CSV unchanged, are excluded from
  the geometry and from `standardize`, and need not be numeric.
- One `cluster_column` is required; the run is **rejected** (logged, dataset skipped) if it is missing or names
  more than one column.
- `standardize: true` min-max rescales the features to `[0, 1]` at import, applied once, before both the
  geometry/centroid math and writing the CSV. Off by default.
- Cluster IDs are integers, in the file and wherever the config names a cluster (`single_match`,
  `assignment_matrix`, `competing_noise`); `1.0`, `"C1"`, or `true` is refused (`[CLM-133]` in the file,
  `[CLM-141]` in the config). Any column name is allowed.
- **[repliclust](https://repliclust.org)** datasets are supported through `byoc`, not as a source of their own.
  Run repliclust yourself, save each dataset as a CSV of its
  features plus the cluster IDs in one column (repliclust's integer IDs `0..K-1` are accepted as they are), and
  list the file stems under `byoc_suite.datasets`. A cluster of one or two points, which repliclust can produce
  with a small `n_samples` and a large `imbalance_ratio`, is refused.

### `matching_mode` reference

- `perfect`: fixed cluster↔label bijection; label counts are forced to the paired cluster sizes.
  Requires `num_classes == K`. `balance`, `proportions`, `skew_rule`, and `skew_params` are
  neither read nor validated (`[CLM-302]` warns when any is set).
- `single`: routes label `l*`'s point budget into cluster `k*`.
  **Note:** the current implementation places up to `recall_target × m_{l*}` points of `l*` into `k*`,
  so it requires `|k*| ≥ m_{l*}`.
- `random`: labels drawn from the resolved proportions, ignoring cluster structure entirely.
  `centroid_dependence` and `feature_dependence` are ignored there (`[CLM-311]`), so data
  without features runs.
- `custom`: one or more explicit `assignment_matrix` rules, each routing a `recall_target`
  fraction of one label's points into a set of clusters. Supports surjective (many clusters → one label),
  partial, and overlapping alignments. Unclaimed cluster capacity follows `spillover_rule`.

### Target-metric solving

`target_metric` (only under `single`/`custom`) has two scopes. In both, the
solver varies only the recall level; every setting above (`split_rule`,
`spillover_rule`, `competing_noise`, `proportions`) is held fixed across
probes, so noise structure changes the solved recall rather than being
applied after it.

- **`scope: "global"` (default)**: targets the whole-partition metric. A single
  global recall level is solved (coarse grid scan → Brent's method) so the achieved
  MCC or ARI meets the requested value within tolerance. When the grid alone finds no
  recall level that fits, or misses the target, the search also looks between two
  neighboring grid levels where the outcome changes: a level that fits next to one
  refused with `[CLM-15x]`, or `[CLM-152]` next to another code. If the target exceeds
  what the geometry/proportions can
  reach, the solver returns its closest feasible value and logs a
  non-convergence warning. Supports `type: mcc` and `type: ari`.
- **`scope: "pair"` (`type: mcc`, `single` mode only)**: targets the `2×2` MCC
  of the `single_match` cluster/label pair (that cluster vs. the rest against
  that label vs. the rest). This inverts in **closed form**, so it is an
  exact solve, and the delivered pair MCC is measured afterward and reported as achieved
  (see Section 2.2.2, Generative conditions, of the
  [article](https://doi.org/10.1016/j.softx.2026.103077)).
  The whole-partition `R_K` and ARI reported on the plots then serve as
  independent views of the same labeling.

A miss is delivered as the closest value with a warning. With `strict: true`
(either scope), a delivered value outside `value ± tolerance` is refused with
`[CLM-154]` and the label is not written; without a `tolerance`, strict asks for
the exact value.

> **What metric is being solved.** The global MCC is Gorodkin's multiclass
> `R_K` that `clustering_mcc` computes (permutation-invariant via Hungarian
> matching), while the pair MCC is the `2×2` Matthews φ that `clustering_mcc_pair`
> computes for a single cluster/label pair. The global `R_K` and ARI between an
> `M`-label and a `K`-cluster partition have no closed form, so their solver is
> numerical, which is why `scope: pair` is exact. For that reason, the pair (binary)
> measure is the natural choice for
> single-label to single-cluster matching, whereas the scikit-learn multiclass
> implementation (`R_K`) is meant for multi-label cases. The pair MCC can still be
> requested against a target cluster inside a custom-distribution configuration to
> check one label's precision and recall (rather than its specificity). If you are
> only interested in a single target label and cluster, prefer
> `matching_mode: single` with `scope: pair` over a custom distribution coupled
> with a binary MCC solver [[3]](#references).

### Labels that follow a feature

`feature_dependence` (only under `single`/`custom`) places a label's points by one feature
column instead of at random. Each entry names a label and a feature:

```yaml
clm_label:
  feature_dependence:
    - {label: 1, feature: Feature_3, favors: high}
    - {label: 0, feature: Feature_7, favors: value, value: 0.75, profile: step}
```

- `favors`: `high` (default) or `low` takes the highest or the lowest values of the feature
  in each cluster; `value` takes the values closest to `value`, in the units of the output
  CSV (after BYOC's `standardize`, when that is on).
- `profile`: `linear` (default) leans toward the favored points; `step` takes exactly the
  best ones. On a single feature, `linear` is weak, above all for `value`.
- An entry moves only the points the matching places (an `assignment_matrix` row or
  `single_match`), inside their cluster. Spillover and `competing_noise` points stay where
  they are, so the effect fades as the agreement falls. The label counts, MCC, and ARI are
  those of the same config without the block.
- One entry per label. Entries are placed in the order written, before the other labels.
- It cannot be combined with `centroid_dependence` enabled (`[CLM-141]`). A dataset without
  the named column, or with fewer than two features, is skipped (`[CLM-125]`). An entry that
  moves nothing warns (`[CLM-305]`; under `random`, `[CLM-311]`).
- A feature is named by its column, so the block needs a `DatasetContext`
  (`generate_additional_labels`, or a run). A direct `generate_clm_labels` call has no
  column names and refuses it (`[CLM-125]`).

## Citing

If you use this software as a benchmark, you can export the citation file from the
project information panel and cite the software itself. Sharing the results on Zenodo
and linking them to the software repository there is encouraged, so that results from
different studies can be compared. The software description has been published in *SoftwareX* [[5]](#references);
cite the [paper](https://doi.org/10.1016/j.softx.2026.103077) only if you discuss CLM, target-metric solutions,
or general benchmarking solutions in clustering and classification, and CLMSynth is relevant
to your discussion.

## References

1. Gagolewski, M. (2022). A framework for benchmarking clustering algorithms.
   *SoftwareX*, 20, 101270. <https://doi.org/10.1016/j.softx.2022.101270>
2. Iglesias, F., Zseby, T., Ferreira, D., et al. (2019). MDCGen:
   Multidimensional Dataset Generator for Clustering. *Journal of
   Classification*, 36, 599–618. <https://doi.org/10.1007/s00357-019-9312-3>
3. Gorodkin, J. (2004). Comparing two K-category assignments by a K-category
   correlation coefficient. *Computational Biology and Chemistry*, 28(5–6),
   367–374.
4. Thrun, M. C., & Ultsch, A. (2020). Clustering benchmark datasets exploiting the
   fundamental clustering problems. *Data in Brief*, 30, 105501.
   <https://doi.org/10.1016/j.dib.2020.105501>
5. Gharibian, A., & Kudělka, M. (2026). A synthetic data generator for cluster and label matching evaluation.
   *SoftwareX*, 36, 103077. <https://doi.org/10.1016/j.softx.2026.103077>
