# Changelog

All *notable* changes to CLMSynth are documented here; major changes to the
label generator behavior are additionally explained in the user manual.

---

## [0.8.0rc3] — 2026-12-29 (TestPyPI)

### Changed

- `PyYAML` optional floor is now `>=6.0.2`.
- `TypeError` diagnostics for `seed` and `noise` now report removal in `0.8.0` rather
  than deprecation.

### Fixed

- Batch worker and wizard subprocess runs pass `-P` to Python so the working folder
  cannot shadow the installed `clmsynth` package.
- `plot_run_folder` accepts only `Cluster_<n>` ground-truth column names from summary
  files before building `png/` output paths.
- `generate_clm_labels` counts cluster sizes in one `np.unique` pass and checks
  `[CLM-127]` before per-cluster work.

## [0.8.0rc2] — 2026-12-11 (TestPyPI)

### Added

- Sphinx documentation under `docs/site/`.

### Changed

- `requires-python` is now `>=3.13` (Python 3.13–3.15 under SPEC 0).
    - Python 3.12 will be supported while compatible with the rest of the libraries.

### Fixed

- `matching_mode: 'random'` validates `centroid_dependence` and `feature_dependence`
  block shapes (`[CLM-141]`) before skipping spatial placement.
- `clmsynth-config` renders falsy non-null payload settings instead of dropping them, so
  validation reports their `[CLM-###]` diagnostic.
- `--keep-failed` preserves rejected `clm_label` blocks and early-rejected raw configs in
  `info/` so replaying a saved failed configuration reproduces the original diagnostic.

## [0.8.0rc1] — 2026-12-06 (TestPyPI)

### Changed

- deprecated `seed` or `noise` arguments (by keyword or position),
  use `rng=` and `clm_config` as replacements. `generate_clm_labels` is now keyword-only,
  and boolean `rng` values are rejected.

### Fixed

- Linear and exponential spatial placement can now select points tied at the
  minimum weight when the input scores use `float16`.
- Ragged label inputs validate before generation and scoring.
- Ceiling calculations handle large count totals without integer overflow.
- MCC ceilings handle highly uneven group sizes.
- Applicability checks handle malformed centroid settings.
- BYOC rejects CSVs that would shift values into the wrong columns.

## [0.7.9] — 2026-11-22

Similar to release [0.7.2] (2026-10-04), this patch is an AI-assisted audit of the code,
with more advanced models: GPT-6 Sol/Astra (OpenAI), Gemini 4 Carbon (Google), and Claude Fable 5.2 (Anthropic).
Issues were categorized, triaged, and resolved (prompts and correctness data are available upon request).

### Changed

- On Windows, an `output_dir` or `byoc_suite.input_dir` naming a network share (`\\server\share\...`) exits 2 before it
  is opened, unless `--allow-network-paths` is given. `SECURITY.md`
  lists the exposure. *[Security improvement]*

- A key the run does not read is refused with `[CLM-141]` before the first dataset (exit
  2). A key with no value is still ignored. *[improvement]*

- A config with more than 10,000 values, or whose text is
  not valid Unicode, is refused as a file error (exit 2). A config section written as
  `false`, `0`, `""` or `[]` is refused (exit 2, read as absent). *[improvement]*

- `[CLM-305]` warns for a `competing_noise` entry placed by distance that does not get the
  core or boundary it favors because of another setting. *[improvement]*

- A key written twice in one mapping of a config or a payload file is refused when the
  file is read (exit 2). *[improvement]*

- `assignment_matrix` rules on one label whose `recall_target` values add up past 1.0,
  with no `target_metric`, are refused with `[CLM-153]` before the first dataset (exit 2);
  `clmsynth-config` refuses to write them. *[improvement]*

- A key that is not text under `mdcgen_suite`, such as `1: 2`, is refused with
  `[CLM-141]` before the first dataset (exit 2). *[improvement]*

- `generate_clm_labels` and `generate_additional_labels` take a keyword-only `rng`
  (Scientific Python SPEC 7). An int is the seed, so `rng=42` gives the labels `seed=42`
  gave; a `numpy.random.Generator`, `SeedSequence` or any other value
  `numpy.random.default_rng` takes gives one seed drawn from it. A call that passes
  neither `rng` nor `seed` now draws a fresh seed from the operating system; it used 42.
  `seed` still works but will be removed in 0.8.0; passing both raises `TypeError`. *[improvement]*

### Fixed

- byoc datasets spelled differently that name one file (`1` and `"1"`; on Windows also
  `A` and `a`) run once, with a warning. *[fixed]*

- A config file that exists but cannot be read exits 2 with a message naming it, where it
  ended in a traceback. *[fixed]*

- On Windows, a dataset-cache write refused because another process holds the entry is
  tried again, as a read is, before it is given up with a warning. *[fixed]*

- A dataset whose summary cannot be written, or a run stopped while it is written,
  leaves a CSV and summary already under its names as they were, where it deleted the
  CSV. *[fixed]*

- The config a Python run saves (`config_out`) from numpy float32 `proportions`,
  `recall_target`, `ratio`, `dominant_share` or `share` values replays the same label
  counts, and one holding a numpy array gets the engine's code (`[CLM-101]`, `[CLM-141]`). *[fixed]*

- `dataset_sources.fetch` refuses a `fabricated_data` battery other than `fabricated`, and
  `get_datasets_for_battery` gives no dataset for a battery the source does not have;
  both took what they were given. A clustbench labeling with more than one column is
  dropped with a warning, where the whole dataset was lost. The centroid profile is
  marked as not read under `random`. *[fixed]*

## [0.7.8] — 2026-11-17 (TestPyPI)

### Added

- `[CLM-312]` warns for a setting given where nothing reads it.
- A dataset cache for clustbench and mdcgen: on in a batch (`--no-cache`), off in a single
  run (`--cache`); `CLMSYNTH_CACHE_DIR` sets its folder. A folder the run cannot write,
  such as one filled on a login node, is only read.

### Changed

- The pandas minimum is 2.3 (was 3.0, changed to match SPEC0).

- An empty `num_classes`, `skew_rule` or `target_metric.value` reports `[CLM-201]`,
  `[CLM-203]` or `[CLM-209]`.

- A setting of the wrong type, `n_labels` above 10 000, or a
  `fabricated_data_suite.n_samples` below 1 exits 2 before the run folder is made (`n_samples: 0` exited 1).
  A direct `run_pipeline` call refuses the same settings
  before any dataset is fetched and returns 0, a `global_settings` value among them.

- `[CLM-311]` also covers `concentrated_labels` under `random`.

- `[CLM-150]` advises the highest recall that runs.

- The engine is three modules. The checks on a `clm_label` block are in
  `clmsynth.config_validation`, and choosing the points of each cluster, with the checks
  on the coordinates, in `clmsynth.spatial_placement`. Every public name stays importable
  from `clmsynth.clm_label_engine`. `[CLM-302]`, `[CLM-303]`, `[CLM-311]` and `[CLM-312]`
  are logged through `clmsynth.config_validation`, and `[CLM-305]` for a
  `feature_dependence` entry through `clmsynth.spatial_placement`.

### Fixed

- Dict configs: a read-only mapping in a nested block is accepted, and NumPy-array
  `proportions` the run ignores no longer mark the dataset skipped.
- The wizard asks again for a seed below 0, for `n_labels` above 10 000, and for
  several ids where one cluster is asked, where it kept the first.

### Removed

- The names deprecated in 0.7.6: `clmsynth.main`, `generate_config`, `config_template`,
  `label_context`, `label_generator`; `dataset_sources.fetch_clustbench_data`,
  `fetch_clustbench_labelings`, `fetch_mdcgen_data`, `fetch_fabricated_data`,
  `CLUSTBENCH_TIMEOUT` and `_loadtxt_url`. Also `dataset_sources.resolved_for_report`.

## [0.7.7] — 2026-11-11

### Added

- **Labels that follow a feature.** `feature_dependence`, a list in `clm_label`: each entry
  places the points allocated by one feature column, with `favors: high`, `low`, or `value`, and
  `profile: linear` or `step`. The label counts, MCC, and ARI are unchanged. *[feature]*

- **Noise dimensions from `mdcgen`.** A new battery, `noise_dims`: `noise_5d_2n`
  (two noise features in every cluster) and `noise_5d_per_cluster` (noise features chosen per cluster). *[feature]*

- **More of mdcgenpy through `mdcgen`.** A new battery, `varied`: cluster sizes
  (`sizes_2d_4c`, `min_size_3d_6c`, `ki_coeff_3d_6c`), a distribution per cluster
  (`mixed_dist_2d_3c`), correlation (`correlated_3d_4c`) and no rotation
  (`axis_aligned_2d_4c`). *[feature]*

- **`--help` for `clmsynth-config` and `clmsynth-wizard`.**
  *[improvement]*

### Changed

- **`mdcgen` presets pass the parameters mdcgenpy reads** (`n_samples`, `n_feats`,
  `compactness_factor`, `outliers`), so each has the size and dimension it names: every
  preset was 2000 points in 2 features before.
- An `mdcgen` dataset has outliers, which mdcgenpy labels -1 and a run reads as one more
  cluster, only where its preset or `mdcgen_suite.outliers` names a count.
- The old `mdcgen_suite` keys `m`, `n`, `cp` and `out` are passed on under mdcgenpy's
  names, with a warning each; mdcgenpy ignored them.
- `[CLM-125]` is reworded to cover `feature_dependence`. `[CLM-305]` and `[CLM-311]` name the
  block they are about; messages only.

### Fixed

- Stricter input and config checks.
- Labels differ from 0.7.6 only where a placement score spans below 1e-6 or above 1e150,
  and where a config holds numpy float32 values, which now count as written.
- The summary txt has a `Features: N` line, and says `k of n labels written` for a dataset
  short of its labels.
- A dataset named twice in a config runs once, with a warning.
- A setting of the wrong type or shape is refused with a code instead of a traceback.
- clmsynth-config creates its output folder and exits 2 for a payload it cannot read.
- The wizard asks no seed for byoc and clustbench.

## [0.7.6] — 2026-11-04

### Added

- **repliclust datasets through `byoc`.** repliclust is not a source but imports through
  `byoc_suite`, and `byoc` is now compatible with its output. Its integer ids 0 to
  k-1 and numeric features are accepted today; a cluster of one or two points, which
  repliclust can make when `n_samples` is small and `imbalance_ratio` large, is
  refused. *[feature]*

- **Dependency pins** to `>=` in `environment.yml`.

### Changed

- Wizard's `dominant_share` default is now 0.5.
- clmsynth-config: `balance` defaults to `balanced`.
- clmsynth-config: `profile` defaults to `linear`.
- `n_labels` defaults to 1 in the run, as in the wizard and clmsynth-config. Without a
  `clm_label` block, set `n_labels: 0`, or the run is refused with [CLM-207].
- byoc: an absent or empty `input_dir` reads from `INPUT`, as the wizard and clmsynth-config
  write it, no longer from the working folder.
- `data_source` defaults to `fabricated_data` (was `clustbench`).
- Wizard and clmsynth-config modules are now private.
- Importing `clmsynth.generate_config` warns; removed in 0.7.8.
- Importing `clmsynth.config_template` warns; removed in 0.7.8.
- New public `labeling`: `DatasetContext`, `build_context`, `generate_additional_labels`, and
  `LabelGenerator`, the run's `label_generation` block. Labels unchanged.
- Importing `clmsynth.label_context` or `clmsynth.label_generator` warns; removed in 0.7.8.
- New public `config_tree`: defaults, choices, bounds.
- Engine and resolved config read `config_tree`.
- The offline example `example_config.json` (was `test_data_config_offline.json`) and the example
  payload `hepta_payload.yaml` (was `upstream_payload.yaml`) are in `docs/examples/`; neither the
  wheel nor the sdist ships them.
- New public `dataset_sources.fetch(source, battery, dataset, seed=...)`.
- `dataset_sources.fetch_clustbench_data`, `fetch_clustbench_labelings`, `fetch_mdcgen_data`,
  `fetch_fabricated_data`, `CLUSTBENCH_TIMEOUT` and `_loadtxt_url` warn; removed in 0.7.8.
- matplotlib is now the recommended `viz` extra: `pip install "clmsynth[viz]"`. A run
  without it writes everything but the plots.
- A folder of configs runs as a batch: the configs directly inside it, sorted, of one
  format. A folder holding run folders, both JSON and YAML configs, or no config exits 2.
- The wizard asks whether its run draws the plots, when matplotlib is installed.
- The batch and the plots move to the private `_extras/` folder, and the code they share
  with the run to the private `_utils/`.
- `main.py` is split: `__main__.py` reads the command line and hands the configs to a single
  run or a batch, and the private `_single_run.py` is the run. The `clmsynth` command, its
  options, output and exit statuses are unchanged.
- Importing `clmsynth.main` warns, and so does `python -m clmsynth.main`; removed in 0.7.8. Use
  `clmsynth` or `python -m clmsynth`.
- `run_pipeline` and `load_config` are public from `clmsynth`. From there `load_config` raises
  a `ValueError` for a config file it cannot read, or `ImportError` for a YAML config without
  PyYAML, instead of exiting.

## [0.7.5] — 2026-10-29 (PyPI)

This PyPI release implemented three features of the roadmap, ss a result of the changes from 0.7.2,
labels differ from 0.7.0 when the probes between grid levels count against `max_iter`.

1) Batch run compatibility:

- An unknown command-line argument now exits 2; it used to be ignored silently.
- Invalid YAML exits 2 and a blocked output dir exits 1.
- The end of a run counts the skipped datasets.
- Configs are written atomically, and clmsynth-config never overwrites its payload.
- A config section of the wrong shape exits 2 before anything is created.
- [CLM-120] skips only that dataset's label instead of aborting the whole run.
- The report= argument of generate_clm_labels returns the delivered value and the ceiling.
- Batch runs: clmsynth a.json b.json --jobs N runs each config in its own process.
- A SIGTERM exits 143. Exit statuses are documented (0/1/2/3/130/143) and skipped in the CLM catalog.
- Each run folder keeps the config as it actually ran in info/<run>.yaml (or .json) and its log in info/<run>.log.
  --keep-failed keeps a failed run's folder.
- JSON configs work and PyYAML is optional, so 3.15 nodes without a C compiler are fine. pyplot and seaborn are gone from the pipeline,
  which helps on headless nodes. The offline example test_data_config_offline.json is for nodes with no internet.
- Coded warnings carry record.clm_code.
- An unknown <source>_suite key is refused before anything is downloaded.
- PyYAML became optional, --no-viz skips plotting.
- Each worker gets one BLAS thread above --jobs 1;
- A batch exits 3 when some of its configs wrote their datasets and others did not.
- The checks come before the allocation: the matching mode before label sizing, competing_noise entries
  once before the allocation and the target search, [CLM-119] before the rules claim a point, and a
  clm_label block that is wrong for every dataset before any dataset is fetched.

2) Rounding consistency:

- Counts are rounded exactly from the values as written (0.7 is 7/10), and a tie goes to the earlier.
- Label counts add up to N for proportions that sum to 1 within the tolerance.
- Rules that name the same label, and competing_noise entries on the same cluster, are rounded together.
- [CLM-150] and [CLM-151] refuse only when no rounding of the rules' counts fits.
- [CLM-152] refuses shares on one cluster, and [CLM-153] recall targets on one label, that add up past 1.0.
- [CLM-305] reports a competing_noise entry that places fewer points than its share asks, and the
  summary txt lists what each assignment_matrix row and competing_noise entry asked for and took.
- [CLM-304] names only the spillover rule.

3) Target ceiling:

- Under scope: global, each run reports the highest value the search found and the size ceiling, in
  the log and under each label in the summary txt. For mcc the ceiling is exact, for ari a bound.
- [CLM-306] reports the ceiling and says when the target lies above it, or for mcc below 0.
- A target_metric run with competing_noise under proportional_to_marginal now reports the ceiling;
  uniform and concentrated spillover can move the counts, so they report none.
- Under scope: pair, the reachable pair MCC range [phi_min, 1] is reported on every run.
- [CLM-310] names the cause of a pair miss: the label holds a whole number of points, or the target
  was clamped by [CLM-307].
- target_metric.strict: true refuses a label whose delivered value is outside the tolerance with
  [CLM-154], which quotes the delivered value, the highest value found and the ceiling. Off by default.

Also to proactively prevent future issue build-up, issues found by adversarial code review by 3 LLMs were
included in this release; the next release will include the same type of code review with three of the more
advanced models. Every non-issue is recorded so that a directory of possible future findings is available.

## [0.7.5rc1] — 2026-10-29 (TestPyPI)

### Added

- **`check_release_metadata.py --recipe recipe.yaml` checks a conda recipe.**
  A disagreement is a warning through 0.7.9 and an error after it (developer only).
- **A coded warning carries its code on the log record**, as `record.clm_code`.
- **`py.typed` (PEP 561)**
- **Each public module lists its public names in `__all__`**: `metrics`,
  `clm_label_engine`, `clm_errors`, `generate_config`, `config_template`,
  `resolved_config`, `main`, `label_context` and `label_generator`.
- **The summary txt lists what each `assignment_matrix` row and `competing_noise`
  entry placed**, below each label's counts: the points it asks for and the points it
  took.
- **`target_metric.strict: true` refuses a label whose delivered value is outside the
  tolerance**, with `[CLM-154]`, which quotes the delivered value, the highest value the
  search found and the size ceiling. Without a `tolerance`, strict means the exact
  value. The dataset is still written without that label and the run exits 3.

### Changed

- **`clmsynth-config` writes no `clm_label` block the engine refuses.**
- **A clustbench reference labeling that fails to download no longer ends the list.**
- **The metric functions refuse input no run passes them** with one plain `ValueError`
  (Python API only): label arrays that are not 1-D, differ in length, are empty, hold
  NaN, None or inf, or mix id types; for the pair measures, a cluster or label that is
  absent, or one group on both sides, where MCC is 0 and ARI 1. They raised numpy or
  scikit-learn errors, or returned a value. `MetricCeilings` refuses NaN sizes.
- **The wizard says when a spillover rule will not keep your proportions.**
- **CLMSynth's lookup tables are typed read-only.**
- **`competing_noise` takes what the matching leaves of a label's count.**
- **Counts are rounded from the values as written.**
- **Exit 2 for a wrong config, exit 3 for an incomplete run.**
- **`centroid_enabled` defaults to `false` in `clmsynth-config`**, and
  under `perfect`, `clmsynth-config` writes no `proportions`, `balance`,
  `skew_rule` or `skew_params`.
- **A `clm_label` block that is wrong for every dataset stops the run before any
  dataset is fetched.**

#### Changed CLM code behavior

- **`[CLM-111]` refuses `target_metric` under `custom` with one class or one cluster.**
- **`[CLM-133]` also refuses infinite cluster IDs.**
- **`[CLM-310]` names the cause of a pair miss**: the label holds a whole number of
  points, or the target was clamped by `[CLM-307]`. It reported points outside the
  cluster, which `[CLM-130]` rules out. Messages only.
- **`[CLM-308]` warns only when `scope: pair` changes the label's size.**
- **Placement on single-feature data is refused.** `centroid_dependence` requires at least two features (`[CLM-125]`).
- **`[CLM-305]` also reports an entry that places fewer points than its share asks.**
- **`[CLM-304]` names only the spillover rule**, since `competing_noise` no longer
  moves the counts. A `target_metric` run with `competing_noise` under
  `proportional_to_marginal` now reports the size ceiling.
- **An empty `spillover_rule` runs the default, `proportional_to_marginal`**, and the
  run's `info/<run>.yaml` records that rule. It was refused with `[CLM-109]`.
- **`[CLM-150]` and `[CLM-151]` refuse only when no rounding of the rules' counts
  fits.**
- **Under `matching_mode: random`, `centroid_dependence` is ignored with `[CLM-311]`.**
- **A payload without `single_match` writes `single_match: {}`**, so `matching_mode:
  single` without it is refused with `[CLM-205]` ("single_match.cluster is
  required"); the `{cluster: null, label: null}` written before gave `[CLM-104]`.
- **Cluster IDs are refused with `[CLM-133]` if not integers.** Clusters are unsupervised, so an ID only says which
  points belong together; a name reads as a human label.

### Removed

- **`generate_config.VALID_BALANCE` and `generate_config.VALID_SKEW_RULES`.** They
  served only the render-time warnings that the engine's checks replaced.
  `clm_label_engine.BALANCE_VALUES` lists the balance values.

### Fixed

- **Label counts add up to `N` for `proportions` that sum to 1 within the tolerance.**
- **Rules that name the same label, and `competing_noise` entries on the same cluster,
  are rounded together.**
    - **`[CLM-153]` refuses recall targets on one label that add up past 1.0.**
    - **`[CLM-152]` refuses shares on one cluster that add up past 1.0.**
    - **`[CLM-119]` comes before the allocation.**
    - **`[CLM-306]` says how many iterations the search used**, e.g. "after 27 of 40
      iterations". It quoted `max_iter` alone, though the search often stops earlier.
- **One-dimensional `coords` no longer crash a `favors: random` competing_noise
  entry** (Python API).
- **`clustering_mcc` returns a Python `float`.**
- **`clmsynth-config` reports a payload block of the wrong shape.**
- **The `target_metric` search looks between its grid levels.** Two cases change:
    - **`[CLM-120]` becomes a label.** No grid level fits, one is refused with
      `[CLM-152]` and the next with another code (`competing_noise` shares past 1.0 on a
      cluster a rule fills exactly). The search looks between the two; where levels fit,
      the label is delivered, within tolerance or with `[CLM-306]`.
    - **`[CLM-306]` becomes a hit, or a closer miss.** The target is missed, and a grid
      level that fits is next to one refused with `[CLM-150]`, `[CLM-151]`, `[CLM-152]`
      or `[CLM-153]`.

- **`[CLM-131]` refuses a dirichlet `alpha` above about 1.8e308 / `num_classes`.**
- **An integer too large for a float is refused by its key's code:** `[CLM-131]` for
  `ratio` and `alpha`, `[CLM-141]` for `proportions`, `recall_target`, `steepness` and
  `tolerance`. Each stopped the run with an uncoded `OverflowError`.

## [0.7.4] — 2026-10-16 (TestPyPI)

Initial support for Python 3.15, seaborn is removed, and PyYAML is an optional dependency.
Initial support for batch runs.

### Added

- **Python 3.15.** `requires-python` is `>=3.12,<3.16`, with the 3.15 CI and tests.

- **`json` config.** `load_config` reads a
  `.json` file with `json` and any other with PyYAML. PyYAML remains for manual
  editing and human-editable files, specifically for the troubleshooting catalog.
  `clmsynth-config` writes JSON to a `.json` output path.

- PyYAML is now optional; however, until the PyYAML project is on PyPI for Python 3.15,
  installing it on 3.15 is a source build without a C compiler
  ([yaml/pyyaml#951](https://github.com/yaml/pyyaml/issues/951)).
  `pip install "clmsynth[yaml]"` installs the optional YAML support.
  The bundled offline example changed to `test_data_config_offline.json` and
  `check_release_metadata.py` reads `CITATION.cff` without PyYAML.

- **The run folder records the config that was executed.** `info/<run folder>.yaml`, or
  `.json` for a `.json` input, replaces the copy of the input: every key
  the run read, with its value or its default, the seeds as numbers, and `datasets` as
  the list that ran.

- **`--keep-failed` keeps a failed run's folder.**

- **The wheel's offline checks run on the base install.** CI runs it from a fresh
  install with no extras (developer only).

- **End-of-run report.** Example: `Of the 3 resolved dataset(s): 1
  written with all labels, 1 written with not all labels, 1 skipped (see the errors
  above)`. The run's log is kept in its folder as `info/<run folder>.log`.

- **A batch of configs: `clmsynth a.json b.json c.yaml --jobs 2`.** Each config runs
  in its own process, `--no-viz` and `--keep-failed` optional in every run.

- **The wizard asks whether to save the config as YAML or JSON.**

- **A run stopped by SIGTERM logs and exits 143.** When a scheduler sends SIGTERM to
  cancel a job or upon reaching its time limit, it logs `Terminated; stopping.`

- **`CLM_catalog_gen.py --threaded` runs the catalog's cases in a thread pool.**

### Changed

- **`[CLM-134]` is now `[CLM-141]`, because 134 is an abort code.** Codes 134 to
  140 and 143 are left reserved; new 1xx codes start at 144.

- **The run folder is named `YYYYMMDD_HHMMSS_<Source>`**.

- **`clustbench` is displayed as Clustbench**.

- **The summary txt writes its config block as JSON.** PyYAML rendered it; the standard
  library now does, so it reads the same whatever is installed.

- **seaborn is removed.** `_visualization.py` draws with matplotlib alone.

- **Optional dependencies are imported in one place.** `_compat.py`'s
  `import_optional_dependency` names what needs the package and how to install it.

- **The Faker code is removed.**

- **The troubleshooting catalog's cases run with `--no-viz`**.

- **Target labels pick their points before competing noise.**

- **Private modules may change in any release**, since they are not part of the core CLMSynth program.

### Fixed

- **A dataset written with some of its labels is no longer reported as unlabeled.**

- **A cluster named twice for one label is refused with `[CLM-142]`.**

- **Competing noise on one of the cluster's own target labels is refused,
  `[CLM-144]`.** The entry's `favors` also moved the target's own points in that
  cluster. Competing noise places another label in a cluster.

- **`competing_noise` entries are checked once, before allocation and the target
  search.** Their keys, cluster ids, labels, shares and placements (`[CLM-207]`,
  `[CLM-141]`, `[CLM-116..118]`) were checked during allocation, so a dataset's
  `[CLM-15x]`, or under `target_metric` a `[CLM-120]`, came first. Whether the cluster
  exists in the dataset (`[CLM-119]`) is still checked there.

- **An empty `target_metric.probe_seed` as the run seed is now an absent one.**

- **A `probe_seed` that is not an integer >= 0 is refused with `[CLM-141]`.**

- **pyplot is removed from the pipeline.**

## [0.7.3] — 2026-10-11

Better type checking, fixing more edge cases, new set of tests and the target ceiling.
This version is the initial release with added measures for calculating and reporting
the maximum possible target for each metric. There is no action following the calculation;
it is only reported in the text file.

### Added

- **Under `scope: pair`, the reachable pair MCC is reported on every run.** The
  range `[phi_min, 1]` follows from `N` and the size of the `single_match` cluster and
  was already computed.

- **Under `scope: global`, a run reports the highest value found and the size
  ceiling.** The search scored every probe and kept only the one closest to the
  target, and a missed target never said whether any labeling could reach it. Each
  run now logs the highest value. For `mcc` it is exact and some labeling with those counts
  reaches it, though a config's rules may not; for `ari` it is a bound that is not
  always reached. It is computed from the counts, not from `M` and `K`:
  `sqrt(M(M-1)/(K(K-1)))` holds only for equal clusters and equal labels. `uniform`
  and `concentrated` spillover and `competing_noise` can move the counts, so no size
  ceiling is reported for them. `[CLM-306]` reports the ceiling and says when the target
  lies above it, or for `mcc` below 0, which the matched R_K never goes below; it
  fires exactly as before. `generate_clm_labels` takes an optional
  `report` dict that receives the request, the delivered value, the highest value
  found and the ceiling; `DatasetContext.label_reports` keeps it per label, and the
  summary txt lists it under each label. A target above the ceiling is still searched.

### Changed

- **mypy checks the tests and the bodies of untyped functions.** `[tool.mypy]` now
  covers `tests/` and turns on `check_untyped_defs`, `warn_return_any`,
  `warn_unused_ignores`, `warn_redundant_casts`, `warn_unreachable` and
  `strict_equality`.

- **Negative values are `[CLM-134]`, checked where they are read.** A negative
  `proportions` entry, `recall_target`, `tolerance` or `steepness` was refused with an
  uncoded `ValueError`, reported as an "unexpected error" for each dataset (exit 1).
  It is now `[CLM-134]` (exit 2), checked by the same test that refuses NaN for that
  key. Like NaN, a negative value in a key the run does not read is no longer
  refused: `steepness` outside an `exponential` profile, `proportions` under
  `balance: balanced`, `recall_target` under `target_metric`, and a stray
  `assignment_matrix` under `single`. Under `perfect`, a negative `tolerance` now
  reports `[CLM-111]`.

- **The example payload labels `fcps/hepta`.** `upstream_payload.yaml` used
  `g2mg/g2mg_4_20`, two clusters of 1024 points from a battery flagged as heavy. It
  now uses `fcps/hepta` (212 points in 3-D, 7 clusters),
  one rule per cluster at recall 0.9.

- **A config section that is not a mapping exits 1 and is named.** `global_settings`,
  the active `*_suite` and `label_generation` given as a list or a string stopped with
  a traceback, and the last two left an empty run folder behind. An integer
  `label_generation` exited 2 without a message. `global_settings` now stops before
  anything is created; the other two stop the run like an unset `batteries`. A suite
  the run does not use is still not read.

- **The catalog's byoc inputs are named after their code.**

### Fixed

- **Configs written atomically; `clmsynth-config` never overwrites its payload.**

- **`generate_clm_labels` declares `coords` as optional.**

- **A block of the wrong shape is `[CLM-134]`.** `target_metric`,
  `centroid_dependence` and `single_match` must be mappings, and `assignment_matrix`
  and `competing_noise` lists of mappings. A cluster ID is one number or string, in
  `single_match`, `assignment_matrix`, and `competing_noise` alike. A wrong shape
  crashed with an uncoded `AttributeError` or `TypeError` (exit 1). A mapping written
  without its YAML dash, or a string, was reported as a missing key (`[CLM-205]`,
  `[CLM-207]`), which writes the dataset without a label and exits 0. A cluster ID
  given as a list was a cluster the dataset lacks (`[CLM-105]`), which skips the
  dataset. Each is now refused where the key is read, with exit 2, and `byoc` agrees
  with the other sources.

- **`generate_clm_labels` refuses a `cfg` that is not a mapping.** `None` or a number
  crashed with a `TypeError`, and a list or a string was reported as a missing
  `num_classes` (`[CLM-201]`). Through `clmsynth`, a `clm_label` given as a list or a
  string wrote every dataset without a label and exited 0, and `byoc` stopped with a
  traceback. It is now `[CLM-134]` (exit 2). A read-only mapping is still accepted,
  as the `cfg` and as the blocks inside it; only `skew_params` must still be a `dict`
  (`[CLM-131]` otherwise).

- **A missing `clm_label` is `[CLM-207]`.** It raised an uncoded `KeyError`,
  logged in quotes and naming the dataset twice. It now reads `[CLM-207]
  label_generation: 'clm_label' is required.`, the code already used for a key
  missing from a rule or a `competing_noise` entry.

- **The plot's info box shows only what the label was made with.**

- **The catalog generator refuses a folder that holds no catalog.**
  `OUT_DIR` must now be absent, empty, or
  an earlier catalog, checked before anything is written.

- **A cluster ID written as `null` is `[CLM-134]`.** In `single_match.cluster`, in a
  rule's `clusters: [null]` and in a `competing_noise` entry's `cluster`, it was read
  as a cluster named `None` that the dataset lacks (`[CLM-105]`/`[CLM-119]`).
  It is now a wrong value, as a NaN ID is refused the same way
  `clusters: null` already was, and stops the run (exit 2) for every source.

- **`matching_mode` written with no value is `[CLM-202]`.** It was reported as an
  unknown mode named `None` (`[CLM-101]`, exit 2). It now reads as left out, like any
  other missing key: the dataset is written without a label and the run exits 0.

- **`[CLM-120]` names what blocked each recall level, and skips only that dataset's
  label.** Under `target_metric` the search dropped every infeasible recall level
  without its reason, so a `competing_noise` over-claim surfaced only as `[CLM-120]`,
  whose advice is about rule capacity. Each blocking `[CLM-15x]` code is now logged
  once, with the levels it blocked and its message at the lowest one, before
  `[CLM-306]` or `[CLM-120]`. `[CLM-120]` also aborted the whole run (exit 2) although
  it is judged against one dataset's cluster sizes; that dataset is now written
  without the label and the run continues.

- **Under `target_metric`, `[CLM-150]` names the search's recall level.** Its advice
  said "The rule's recall_target=0.3 is feasible up to ... Lower it", a key the search
  does not read (`[CLM-303]`), and printed a level. It
  now names the level being probed, and the highest level that fits.

- **`[CLM-309]` reports only a search that scored another labeling.** A missed target
  fired `[CLM-306]` and `[CLM-309]` for the same value. `[CLM-309]` now fires only when
  the delivered value differs from the one the search scored at that alpha, which
  takes an explicit `target_metric.probe_seed` other than the run seed; its message
  names both values. A missed target is reported by `[CLM-306]` alone, and its
  closest label is still delivered.

## [0.7.2] — 2026-10-04

This patch release is the first release after the availability of the SoftwareX article,
including the SoftwareX fork. To see what issues may arise if the program were
checked by large language models, the whole source code was uploaded to three models:
`GPT-6 Luna` (OpenAI), `Gemini 3.1 Pro` (Google), and `Claude Opus 5.5` (Anthropic),
with prompts crafted to identify issues.

We categorized, triaged, and resolved the identified issues when they were relevant
(prompts and correctness data are available upon request). None of the issues changed the
output of the core label allocation engine; however, three new diagnostic codes
were added: `[CLM-132]`, `[CLM-133]`, and `[CLM-134]`. The fixes were applied by the
same model that identified them and were checked individually.

### Added

- **`--no-viz` skips rendering and matplotlib import.** `clmsynth cfg.yaml --no-viz`
  writes CSVs and summaries only; `png/` stays empty. `clmsynth.main` no longer
  imports the plotting stack at module scope (h/t Reviewer #2).

### Changed

- **The command line is parsed by `argparse`.** `--help` works. An unrecognized
  argument is now a usage error with exit code 2, where it used to be ignored.

- **A config or payload that is not valid YAML exits 1.** `clmsynth` and
  `clmsynth-config` report the line and column of the mistake, where they used to
  stop with a traceback.

- **An `output_dir` blocked by a file exits 1.** When `output_dir`, or a folder
  above it, is an existing file, `clmsynth` names that file and exits 1 before
  creating anything. On Windows the run used to hang, retrying run-folder names
  forever; other systems stopped with a traceback.

- **Skipped datasets are counted at the end of a run.** The run ends with "N of
  the M resolved dataset(s) were skipped" when any were. An unexpected error names
  its type (`unexpected KeyError: 'cluster'`, where it used to read
  `unexpected error: 'cluster'`).

- **`run_pipeline` reads its config without changing it.** The suite block is read
  with `.get()` and typed as a read-only `Mapping`, so mypy rejects a `.pop()`; it
  used to be copied and emptied. A suite given as a list now stops with a
  traceback instead of a silent exit 2.

- **Three ruff rules replace three tests.** TID251 (no core import of the wizard,
  no stdlib `random`), TID253 (no module-level plotting imports) and NPY002 (no
  global `np.random`). Eleven tests that duplicated another check or could not
  fail left `tests/` (397 tests now). The test files are formatted with
  `ruff format`.

### Fixed

- **An unknown `split_rule` is reported under `custom` whatever the rules' shape.**
  It used to be read only for a rule spanning two or more clusters, so a typo with
  one cluster per rule passed silently. `[CLM-108]` now fires before any
  allocation. Other modes still do not read it. Labels are unchanged.
- **`num_classes` must be an integer.** A quoted `"4"` or a float crashed with an
  uncoded `TypeError`, and `yes`/`true` passed as one class. Both are `[CLM-126]`
  now. Labels are unchanged.

- **BYOC refuses cluster IDs that differ only by whitespace.** `A` beside `A ` used
  to become two clusters without a word. An ID padded the same way on every row
  is still accepted as written. Labels are unchanged.

- **ruff now lints the package.** The `.gitignore` entry `clmsynth/` also matched
  `src/clmsynth/`, and ruff skips ignored paths, so CI linted only `tests/` and
  `tools/`. The entry is now `/clmsynth/`.

- **An unknown `balance` is refused with `[CLM-132]`.** `balance` was compared only
  against `'balanced'`, so a typo (`Balanced`, `balnced`), `''`, or a valueless
  `balance:` was read as `'unbalanced'`. With `proportions` set, `Balanced`
  delivered the proportions it was meant to ignore; without them, `[CLM-203]`
  blamed `skew_rule`. An absent key still means `'balanced'`. `clmsynth-config`
  warns at render time, and no longer warns about `balance`, `proportions`, or
  `skew_rule` under `perfect`. Labels are unchanged for every valid config.

- **`perfect` no longer reads or validates the label-sizing keys.** `balance`,
  `proportions`, `skew_rule`, and `skew_params` were resolved and checked, then
  discarded, so `[CLM-121]`, `[CLM-106]`, `[CLM-107]`, `[CLM-131]`, and `[CLM-203]`
  could stop a `perfect` run that `[CLM-302]` said ignored them. `[CLM-302]` now
  also names `skew_params`. Labels are unchanged.

- **The matching mode is checked before label sizing.** A missing `matching_mode`
  (`[CLM-202]`), an unknown one (`[CLM-101]`), and `perfect` with `M != K`
  (`[CLM-102]`) used to lose to a sizing error such as `[CLM-203]` or `[CLM-121]`.
  A misspelled mode with a `target_metric` now reads `[CLM-101]`, not `[CLM-111]`.
  Labels are unchanged.

- **`[CLM-304]` fires only when the delivered counts differ from their targets.**
  Its `competing_noise` part was predicted before placement, so it fired whenever
  noise was placed. Under `proportional_to_marginal` the noise usually only
  displaces spillover and the counts stay exact; they move only when the noise
  gives a label more points than its target. The warning lists both count vectors
  and is logged once, not once per solver probe. Labels are unchanged.

- **`[CLM-150]` names where the label's size came from.** Under `single`, which has
  no `recall_target` key, it advised a "max feasible recall_target". It now gives
  the label's largest feasible size and the setting behind it (`proportions[3] =
  0.4`, `balance 'balanced'` or the `skew_rule`); under `custom` it also gives the
  feasible `recall_target`, rounded down so the advice itself fits, and a
  `recall_target` above 1 is told it must be at most 1.0. Labels are unchanged.

- **A valueless `assignment_matrix:` with a `target_metric` is `[CLM-206]`.** It
  crashed with `TypeError`, also under `single`, which never reads the matrix;
  without a target it already gave `[CLM-206]`. Under `single` the stray key is now
  ignored. Labels are unchanged.

- **Unusable cluster IDs or `coords` are refused with `[CLM-133]`.** Through the
  Python API, missing IDs (NaN/None) were merged into one cluster that counted no
  points, so they were never labeled: an uncoded crash, or labels under `random`.
  IDs mixing strings and numbers crashed the sort, and extra `coords` rows were
  silently dropped.
  - Now it is judged per dataset, like `[CLM-127]`. `byoc` already
    refused blank cluster cells and skipped the dataset; that refusal now carries
    `[CLM-133]` too.

- **A string `batteries` or `datasets` stops the run and names the key.** A value
  other than `"all"` was read letter by letter: `datasets: "mydata"` became `m`,
  `y`, `d`, `a`, `t`, `a`, and `batteries: "fabricated"` matched nothing. It now
  stops like an unset `batteries`.

- **A valueless `seed:` draws a seed and reports it.** A bare
  `label_generation.seed:` crashed on `None + 0`, and a bare suite `seed:` reached
  the generator as `None`, so the data could not be reproduced. One integer is now
  drawn, used and logged ("Set 'label_generation.seed: N' to reproduce this run").
  An absent key is still 42. Labels are unchanged for any seed that is set.

- **Each summary `.txt` records its seeds.** A new Seeds section gives the
  `label_generation` seed and, for `mdcgen` and `fabricated_data`, the suite seed,
  with how each was decided (set, the default 42, or drawn). Every generated label
  lists its own seed (label i uses seed + i). `clustbench` and `byoc` never read
  the suite seed, so it is neither drawn nor listed for them. A drawn seed is no
  longer only in the log. Labels are unchanged.

- **A value of the wrong type is refused with `[CLM-134]`.** Each of these ran as
  something else, with exit 0:

  - `proportions: {0: 0.8, 1: 0.2}` was read by its keys (0 + 1 = 1), passed
    `[CLM-106]`, and gave every point label 1.

  - `centroid_dependence.enabled: "false"` (quoted) or `"no"` switched placement
    on.

  - `true` matched cluster 1 in `single_match.cluster`, `clusters`, and
    `competing_noise.cluster`.

  - `true` as a `recall_target` meant 1.0, and as a `max_iter` it meant one
    iteration.

  - A NaN, infinite, or `true` `tolerance` meant `[CLM-309]`/`[CLM-310]` could
    never fire.

  - A negative `max_iter` skipped the search refinement.

  - `clusters` that is not a list (a string was read letter by
    letter), and NaN in `proportions`, `recall_target` or an `exponential`
    `steepness` are also refused. Each check runs only where its key is read.

- **Booleans and NaN/inf are refused by the existing codes too.** `share: true`
  is `[CLM-117]`, `target_metric.value: true` or a valueless `value:` is
  `[CLM-113]`, a NaN or infinite `ratio`/`alpha` is `[CLM-131]` (they used to
  crash later), and an infinite `concentrated_labels` entry is `[CLM-128]`. The
  wizard asks again when given `nan` or `inf`. Labels are unchanged.

- **A misspelled `profile` is refused wherever placement can read it.**
  `[CLM-110]` used to fire only when a label was actually placed by profile, so
  `profile: bogus` passed with no rule-claimed label or a `competing_noise` entry
  that placed nothing. Labels are unchanged.

- **A `competing_noise` entry without `cluster` or `label` is `[CLM-207]`.** It
  was a bare `KeyError` that logged only `'cluster'`. It is still a per-dataset
  skip. Labels are unchanged.

## [0.7.1] — 2026-09-17

### Changed

- **`run_pipeline` split into helpers; behavior unchanged.**

### Fixed

- **`[CLM-205]` and `[CLM-207]` catch missing `label`.**
- **The wizard rejects negative `proportions`.**
- **The engine rejects negative `proportions`, `recall_target`, `tolerance`, `steepness`.**
  A plain `ValueError`, not a `[CLM-###]` code.
- **A noninteger `label` is refused by type.** `1.0` and `True` were accepted,
  then failed later as an uncoded `IndexError`.
- **`[CLM-104]` and `[CLM-118]` name the type, not the range.** A label that is a
  column name no longer reads as out of range.

## [0.7.0] — 2026-09-01 (PyPI)

First published release on PyPI.

This is the release pinned to the published SoftwareX paper, with one notable
behavioral change of the engine from release 0.6.2, which was the submitted version.
The change affected how the target was reached and reported for MCC; as a result,
the Zenodo repository of the article data reproduction and validation tests was also
updated with traceable changes to the results.

## [0.7.0rc2] — 2026-09-01 (TestPyPI)

Documentation corrections.

### Fixed

- **`[CLM-309]`'s documented cause** in the troubleshooting reference from 0.6.4.

- **Two `README.md` Known-limitations bullets** are added in response to reviews.
  The `scope: pair` description overstated the delivered value: The solve is
  exact; the delivered pair MCC is measured afterward and reported as achieved.

- **Additions in response to reviewer comments.**

## [0.7.0rc1] — 2026-08-30 (TestPyPI)

Testing release on `test.pypi.org`.

## [0.7.0b1] — 2026-08-30

### Added

- **BYOC `tag_columns`.** Columns listed are carried to the output CSV,
  so an outcome variable, a second labeling, or an identifier can travel with the data.
- **`MissingConfigKey` is exported at the package root.**
- Tests for the shown-figure and catalog file-target fixes.

### Changed

- **`clustering_mcc` aligns to maximize R_K, not accuracy.** The Hungarian step
  now runs on `n*C - outer(t, p)`, which is the same single assignment call and
  returns `max` over matchings rather than R_K read off the accuracy-optimal one.
  Balanced runs with `M <= K` are bit-identical; imbalanced and surplus-label
  configurations move, and the value can no longer come out negative.
- **The recall solver uses SciPy.** It is now
  `brentq`, with a bounded minimization when the grid shows the target is not settled.
- **`_loadtxt_url` refuses any scheme but http(s).** `base_url` comes from a
  config, and a config is a shareable artifact.
- **Plotting and `run_pipeline` now separate.** Behavior is
  unchanged; `_render_dataset_plots` can be skipped now.

### Removed

- **Python 3.11.** `requires-python` is now `>=3.12`. NumPy and SciPy both moved
  to `>=3.12` under SPEC 0, so `ignore/requirements.txt` could not be installed on 3.11.

### Fixed

- **`[CLM-302]` fired even when nothing was ignored.** `matching_mode: perfect`
  warned that `proportions`, `balance`, and `skew_rule` were being ignored on every
  run, including configs that set none of them. It now warns only when at least
  one is present. Labels are unchanged; the code and its message are unchanged.

- Config generator, one root cause across five sites:
  - A valueless `assignment_matrix:` renders `[]`, so `[CLM-206]` fires.
  - A valueless `centroid_enabled:` keeps the documented default of true.
  - Scalar keys render their default instead of the literal `None`.
  - A bare `batteries: "g2mg"` is one name, not four characters.
  - `target_metric` renders every key, so a typo stays visible.
- `[CLM-104]` is checked before any dataset-dependent guard.
- A malformed config value aborts cleanly instead of escaping as a traceback.
- A valueless `datasets:` no longer crashes the run.
- Wizard corrections:
  - Perfect mode respects the label-count cap it bypassed.
  - `concentrated_labels` is capped like every sibling label question.
  - The name-clash guard renames the file, not its parent folder.
  - A bound message no longer prints `None` for an absent bound.
  - The registry seed prompt goes through the question schema.
- Non-numeric BYOC columns have one policy, not two disagreeing ones.
- An interactively shown figure is no longer closed immediately.
- The catalog generator refuses a file target with a clear message.

## [0.6.9] — 2026-08-23

**Config and Wizard corrections.**

### Fixed

- Wizard and config generator improvements:
  - The wizard's `num_classes` upper bound matches the engine.
  - Catalog generator refuses to delete a non-catalog target.
  - Valueless config keys render their documented default.
- A figure-creation failure returns `False` like every other.
- `[CLM-104]` is reported once, not per dataset.

## [0.6.8] — 2026-08-20

A patch release.

### Added

- **`[CLM-201]`–`[CLM-209]`: the missing-key band is coded `KeyError`s.** `MissingConfigKey`
  subclasses, next to the `1xx` `ValueError` band, separate an
  *absent* key from a *wrong* key.

- **`target_metric.probe_seed` is renderable.**
  (when `[CLM-309]` sets it, the config renderer can now emit it).

### Fixed

- **Which failures are per dataset, corrected in both directions.** The rule is
  whether a code judges the *configuration* or *this dataset*. `[CLM-102]` (M == K), `[CLM-119]`
  (a `competing_noise` cluster this dataset does not have), `[CLM-125]` (no features), and `[CLM-127]`
  (K over the cap) are statements about the dataset
  and now skip it and continue, where they used to
  abort a batch that later datasets could have satisfied. `[CLM-104]` moves the
  other way: its bound is `num_classes`, which no dataset can change, so it is a
  configuration error and now aborts like the rest of the band. `[CLM-105]` is
  unchanged, and the BYOC precheck is unchanged.

- **A bare `concentrated_labels:` key no longer crashes uncoded.**
  `dict.get(key, default)` returns the default only when the key is *absent*,
  and YAML parses a valueless key to `None`, so `spillover_rule: concentrated`
  with an empty `concentrated_labels:` reached `rng.choice(None, ...)`.

- **`clmsynth-config` exits non-zero when it writes nothing.** A failed write was
  logged and then reported success to the shell. It also now writes UTF-8.

- **`clmsynth`, `clmsynth-config`, and `clmsynth-wizard` cancel with `KeyboardInterrupt`.**

- **The wizard's last two free-text prompts re-ask.** The BYOC filename list and
  the dataset picker were the only prompts bypassing `questions.SCHEMA`.

- `plot_feature_scatter` saves the figure it built rather than whatever pyplot
  considers current.

### Removed

- **`evaluate_cluster_label_matching`.** `pyivm` is scheduled for release 1.0.0
  and is pinned to `numpy<2.0`, which may prevent implementation; removed until decided.

### Staging for CLMSynth-GUI

CLMSynth-GUI development started here; the goal is to be able to configure the clusters,
cluster-label matching and allocation in an accessible graphical user interface.
CLMSynth-GUI will be a separate package and will not include the CLMSynth core.

## [0.6.7] — 2026-08-12

**The wizard, in isolation.**

Scope is one file plus a sibling schema module: `config_wizard.py` and the new
`questions.py`.
The wizard's guided path already mitigates several uncoded paths at the config
layer, as of 0.6.1: `num_classes` is floored at 2 (closing the `M=1`
`ZeroDivisionError` and the `M=1` single-mode rejection), and `scope: pair` pins
`proportional_to_marginal` spillover (closing a `[CLM-130]` path). Those are
guards in `config_wizard.py` only. Handwritten and library configs bypass them
entirely, which is why the engine still needs its own diagnostics regardless of
what the wizard does.
The reusable half is not the wizard but the **question schema**.

### Added

- **A declarative question schema** (`questions.py`), one `Question` per prompt
  carrying its wording, help text, default, range, choices, and a `visible_when`
  predicate. Making the flow data rather than control flow makes it reorderable,
  testable without driving stdin, and reusable by the upcoming `help` command.

  **Question ranges belong in the schema.** The engine's `[CLM-131]` guard exists
  because `skew_params` values did not crash but *returned*: a negative `ratio`,
  and `dominant_share`/`dominant_index` out of range, produced label counts that
  still summed to `N`, so largest-remainder rounding was satisfied and nothing
  downstream objected. A schema entry carrying a range makes those un-enterable at
  the point of asking, which is arithmetic on values already in hand. It is the
  same move as the existing `num_classes` floor of 2, generalized.

- **A wizard-only floor on a target metric.** MCC is defined on
  `[-1, 1]`, and a negative *target* is possible, but the promise of the program
  is not to solve for one. So the wizard floors the target at
  `0.0` while the engine **can solve**.

- **A path-length warning where `output_dir` is asked for.** Plot writes fail on
  Windows past the 260-character `MAX_PATH` limit; the engine names that cause in
  its failure message as of 0.6.4, but only after a run has already produced
  partial output. The `MAX_PATH`
  literal is duplicated rather than imported from `visualization.py`, which pulls
  matplotlib and seaborn.

### Fixed

- Dirichlet `alpha` is floored *strictly* (`> 0`, matching the engine's
  divide-by-zero guard, where the wizard previously accepted `0`), and
  `dominant_index` gains its `0..M-1` upper cap at the point of asking.

---
## [0.6.6] — 2026-08-11

A patch release.

### Added

- **A run states where it writes, before it writes.** `global_settings.output_dir`
  and `byoc_suite.input_dir` are now resolved to absolute paths and logged once
  per run, before the run folder is created or a CSV is read.

  A report and **not** a restriction, and the reasoning is recorded
  in `SECURITY.md` so it is not relitigated. 0.6.4 refuses path-shaped battery
  and dataset names because a *name* is not supposed to be a path, so a
  separator in one is a category error. A directory setting **is** a path, so
  there is no category error to detect and every candidate restriction refuses
  something legitimate: scratch space on a cluster, an output volume,
  `../results`. The asymmetry is the correct outcome rather than a gap.

  `build_run_dir` creates a fresh
  timestamped folder with `mkdir(exist_ok=False)`, so no existing file can be
  overwritten. It also stays correct under
  parallel, cluster, and pipeline execution, because it reports rather than
  prompts once per run rather than once per dataset.

- **A configuration-safety test category**, `tests/test_05_config_safety.py`.
  The stated condition for its return was that the program itself implement a
  measure protecting the machine that runs a configuration.

### Fixed

- **A configuration value containing a newline could forge a log line.**
  Reported by CodeQL as `py/log-injection`. Configuration values reach log
  messages by design: a warning naming an unrecognized `skew_rule` has to quote
  it. A value carrying a newline split one record into what read as two, and the
  second could be shaped to look like a line the program never emitted,
  a fabricated `Pipeline ready. 99 dataset(s) processed.`, for instance. A
  configuration is a shareable artifact here, so the value need not have been
  written by whoever reads the output.

  The new `cli_logging.py` gives the package a single point where a record is
  finished, and `SingleLineFilter` escapes `\r` and `\n` there. Escaped rather
  than stripped: a visible `\n` says a newline was present and was neutralized,
  where deleting it would leave a plausible single line and hide the attempt.

  The filter attaches to the **handlers**, not to the `clmsynth` logger. A
  logger-level filter only sees records logged directly to it; records from
  child loggers reach ancestors through `callHandlers`, which consults ancestor
  handlers and never re-applies ancestor filters.

### Changed

- **Logging configuration belongs to the console scripts, not to the package.**
  `configure_cli_logging()` is called by `clmsynth` and `clmsynth-config`, and by
  nothing on import. A library running inside another process keeps its own
  handlers, format, and levels; importing `clmsynth` configures nothing. This also
  settles a divergence: `main` set its own format while `generate_config` took
  `basicConfig`'s default, so the same workflow produced two line shapes.

- **CI actions moved to their Node 24 builds**, `actions/checkout` v4 → v7 and
  `actions/setup-python` v5 → v7.

- **Test taxonomy corrected.** The new measures were first filed under
  `03_isolation` on the strength of a convenient heading. Only the two genuinely
  about ownership of state stayed; the defenses moved to `05`, and
  "a report must not be why a run fails" moved to `04_failure_modes`, whose
  subject it is. Suite is 266 tests across eight modules.

- **`03_isolation`'s two identical pipeline configs are one factory.** Flagged as
  duplicate code by static analysis. Kept local to the module rather than hoisted
  into `conftest.py`: `run_pipeline(...) == 1` is only meaningful while that
  config names exactly one dataset, so a fixture shared across modules would let
  a change made elsewhere silently redefine what these tests check.

## [0.6.5] — 2026-08-10

The test suite.

### Added

- **A tracked pytest suite, `tests/`.** 257 tests across seven modules (refer to more recent changes).

- **Continuous integration.** The workflow was a
  placeholder that installed the package and imported it. It now runs three
  jobs on every push request:

    - **Tests** across Python 3.11, 3.12, 3.13, and 3.14, the full range
      `requires-python` declares, without `fail-fast` so one interpreter failing
      alone is distinguishable from all of them failing.
    - **Lint, typing and security**: `ruff`, `mypy` and `bandit`, all three
      gating.
    - **Packaging**: builds the sdist and wheel.

- **`ROADMAP.md` is published.**
  Planned work from 0.6.6 through 1.0.0 (refer to more recent changes).

- **`SECURITY.md`.** CLMSynth is a local single-user CLI and library with no privilege
  boundary between the person supplying input and the person running it. The configuration
  file is shareable, and its values can come from someone else, which is the only internal
  source of vulnerability. The security of online clustering data is not covered by this project.
  The file also records each accepted scanner finding, including bandit's `B310`.

### Fixed

- **A run that produced nothing left a run folder.**
  Both failure exits now discard the folder, and only when it holds exactly the
  scaffolding and nothing else. A single written file, expected or not, means the
  folder stays untouched. This also makes `precheck_byoc_matching_ids` truthful:
  it documented itself as aborting "before any output is written".

- **The sdist was missing the byoc catalog input.** `MANIFEST.in` included
  `docs/**` for `.tex`, `.yaml`, and `.log` but not `.csv`;
  this is now asserted by CI rather than by reading the manifest.

### Changed

- **The `[tool.bandit]` judgements are recorded in `pyproject.toml`**, with the
  reason for each, in the same form as the `ruff` exemptions added in 0.6.4.
  Four findings (`B101`, `B404`, `B603`, `B310`) were traced by hand and judged
  unexploitable under this package's threat model, a local single-user CLI and
  library with no auth boundary. `B310` in particular is revisited the moment
  URL-scheme restriction is implemented.

- **The test suite is laid out flat.** Each category was a directory containing
  exactly one module of the same name; the directory added a level that held
  nothing. `tests/00_contract/test_00_contract.py` is transferred to
  `tests/test_00_contract.py`, and `smoke_test.py` follows the `test_*` prefix.

## [0.6.4] — 2026-08-09

A solved target metric is now the value actually delivered,
rather than a value the search reached on a stream the output
did not use.

### Added

- **Lint, typing and test configuration now live in `pyproject.toml`.** The
  project previously had no `[tool.ruff]`, `[tool.mypy]`, or
  `[tool.pytest.ini_options]` section.

- **BYOC imports are checked against stated requirements.** BYOC is an import
  path, not a generator: the premise is that the user clustered a subset of
  features and is importing the result. A file is now rejected, with every
  problem reported in one pass rather than one per attempt, when it is empty, has
  duplicate column names, uses a name the pipeline reserves (`Cohort_Class`,
  `GroundTruth_*`, `Cluster_n`, `Label_n`), has missing values in the cluster
  column or in a feature, holds fewer than two clusters, contains a cluster of
  fewer than three points, or has a non-numeric feature column.
  The full list, with the reason for each, is in the troubleshooting reference
  under *Uncoded Rejections (data import)*. These deliberately carry no
  `[CLM-###]` code: the coded diagnostics describe the cluster-label matching
  engine, while these describe whether the data is a usable clustering at all.

  - The rule regarding number of points in a cluster will change based on feedback.

- **A `labels_only_4class` preset for the `fabricated_data` source**, cluster
  IDs with no feature columns. The engine has always accepted such a dataset,
  because recall targets, class balance, allocation and spillover never look at
  coordinates, but until now no configuration could produce one, so the
  capability was reachable only from Python.

### Fixed

- **A solved `target_metric` is now the value actually delivered.** Under
  `scope: global` the solver scores candidate recall levels on one fixed random
  stream so that candidates compare fairly. The labeling that was written out,
  however, was generated on the run's own stream, and the two could drift apart:
  allocation continued a stream that a Dirichlet skew may already have consumed
  draws from, which no probe could reproduce. A search could therefore report
  success and deliver something outside tolerance by up to 0.07 on small
  datasets. This has changed one validation test from version 0.6.2 which is documented
  in the Zenodo repository.

  Allocation now draws from its own stream, started from the run seed, and the
  search uses that same stream. `[CLM-306]` reports the ordinary case of a target
  the data cannot reach;
    - At small dataset sizes, the achievable values form a coarse ladder, and a tight tolerance
      can fall between two rungs; this is a known limitation (refer to README).
      `[CLM-309]`'s message has been rewritten accordingly; it previously explained
      a cause that no longer applies.

- **Battery and dataset names that look like paths are refused.** These names are
  used to build file paths in both directions: `byoc` resolves
  `input_dir/<dataset>.csv` to read, and every source writes
  `csv/<source>__<battery>__<dataset>.csv`. A name containing a separator or
  `..` therefore reached outside both configured folders. The registry sources
  filter their names against a known list and were never exposed; `byoc` trusts
  the configuration's list verbatim, which is the route this closes.

### Changed

- `config_wizard` reports a non-zero exit code from the pipeline run it launches
  instead of discarding it.
- A section for rejections that are not
  `[CLM-###]` diagnostics is added to the troubleshooting reference.
- Every `[CLM-###]` code now has a runnable catalog fixture, and the generator
  refuses to run if a registry code has no builder.

## [0.6.3] — 2026-08-08

A correctness release. Every entry below closes a case where the program either
gave an answer that was wrong without warning, stopped with an error that did
not explain, or reported a number it had not actually delivered. Plus one new
feature: a dataset can now consist of cluster IDs with no features.

### Added

- **A labels-only data source.** The CLM engine can accept a dataset
  with cluster IDs and no feature space, because recall targets, class balance,
  allocation and spillover are all counting problems that never look at
  features. No configuration could produce such a dataset; every
  source emitted at least one feature column, so the capability was reachable
  only by calling the library from Python.

  The `fabricated_data` source has a `labels_only_4class` preset that emits
  cluster IDs and nothing else. Spatial placement is the one feature that does
  need coordinates, so asking for `centroid_dependence` on top of this dataset is
  refused with `[CLM-125]`; the generator logs a warning saying as much when the
  preset is used.

- **Full diagnostic coverage in the troubleshooting catalog.** Every one of the
  45 `[CLM-###]` codes now has a runnable example config, up from 42. The three
  that were missing, `[CLM-125]`, `[CLM-131]`, and `[CLM-310]`, are now present,
  and the test suite fails if a future code is added without a catalog config.

### Fixed

- **Out-of-range skew settings silently produced negative class sizes.** When
  class sizes come from a `skew_rule` rather than explicit `proportions`, the
  parameters controlling that rule were never checked. Three settings did not
  fail, they returned. A `geometric` rule with `ratio: -0.5` produced the class
  sizes `[1600, -800, 400, -200]`, and `dominant_minority` with a
  `dominant_share` above 1 or below 0 produced similar. Because those still added
  up to the dataset size, nothing downstream objected and the run completed with
  a labeling that was not expected.

  Four more settings crashed with a raw Python error instead of an explanation:
  a `dominant_index` past the last class, `dominant_minority` with only one
  class, and `dirichlet` with an `alpha` of zero or less.

  All of them are now **`[CLM-131]`**, checked before any class sizes are
  computed. The check only applies when the skew rule is used, so a
  configuration that supplies explicit `proportions` ignores the skew.

- **An empty YAML key crashed instead of taking the default.** Writing
  `skew_params:` or `centroid_dependence:` with nothing after it produces a null
  value in YAML, not an empty block, and the engine passed that null on as if it
  were a set of options. Both now fall back to their documented defaults.

- **`target_metric` ignored `tolerance` when using `scope: pair`.** The
  check that compares the delivered result against the requested one was fixed at
  0.01 on that path, so asking for 0.001 quietly got you 0.01, and asking for
  0.05 quietly got you 0.01 as well. `tolerance` now applies to both scopes.
  `max_iter` remains meaningful only for `scope: global`.

- **Concurrency failure.** Fixed by allocating folder before run starts.

- **The run summary could report success for datasets that got no labels.**

- **Plot failures caused by long Windows paths.** Windows
  rejects file paths of 260 characters or more, so the plots could fail to write
  while the CSV and summary landed.

### Changed

- **A cluster ID that is missing from one dataset no longer aborts a whole
  batch.** `[CLM-104]` and `[CLM-105]` report that a label or cluster ID named in
  a configuration does not exist in the data. Unlike every other configuration
  error, that is a statement about one dataset rather than about the
  configuration; under `byoc`, each CSV brings its own cluster IDs, and nothing
  requires them to match. Now, for `byoc`, every input file's cluster column is read:
  if IDs are missing anywhere, the run is refused immediately, with every
  offending file named, and nothing is written. For the other sources, where IDs
  cannot be known without downloading or generating each dataset, the mismatch is
  reported for that dataset and the batch continues.

- **The configuration wizard now asks for `tolerance` under both target-metric
  scopes**, since `scope: pair` reads it as of this release.

- **`validate_matching_ids` is available from the engine** for callers who want
  to check a configuration's cluster and label IDs against a dataset before
  running it. The pipeline uses it for the pre-flight check described above.

## [0.6.2] — 2026-08-02

First public release on GitHub, accompanying the article submission.
The engine behaves exactly as in 0.6.0.

## [0.6.1] — 2026-08-02

### Changed

- Repository contents restored for ongoing development:
  They were deliberately withheld from 0.6.0 for the archive on Zenodo.

## [0.6.0] — 2026-08-02 - Pre-release

Six diagnostics, archived on Zenodo: <https://doi.org/10.5281/zenodo.21751081>.

### Fixed

- **`proportions` longer than `num_classes` silently enlarged the label space.**
  The counts array was sized from `proportions` and `_spillover_draws` derived
  `M` from that array rather than from the config, so six proportions under
  `num_classes: 4` wrote labels `4` and `5` into the dataset. Only
  `proportional_to_marginal` failed, and then with an uncoded NumPy broadcasting
  error, which is why `uniform` and `concentrated` went unnoticed. Now
  **`[CLM-121]`**, previously reserved as documentation-only.
- **`concentrated_labels` was never validated.** An ID outside `0..M-1` reached
  the written dataset; a noninteger was truncated on write; a bare number was
  read by NumPy as a *range*, scattering the remainder over that many labels.
  With a `target_metric` set, the solver reported a score "within tolerance"
  computed over a label that did not exist. Now **`[CLM-128]`**, checked before
  the solver runs.
- **A capitalization slip in `centroid_dependence.favors` inverted the spatial
  placement.** `favors == "core"` was tested directly and everything else
  treated as boundary, so `Core`, `CORE`, or a typo placed labels on the cluster
  rim with no error. Now **`[CLM-129]`**.
- **`target_metric.scope: pair` was exact only under the default spillover
  rule.** The closed form sizes the target label so that all of it sits inside
  the target cluster; `uniform` spillover delivered `0.347` and `concentrated`
  onto that label delivered `0.000` against a request of `0.765`. Now **`[CLM-130]`**
  rejects the combinations that can move the label out of its
  cluster, and **`[CLM-310]`** verifies the delivered coefficient afterward,
  the counterpart of `[CLM-309]` for the global solver.
- **Several `assignment_matrix` rules naming the same label could overshoot that
  label's budget.** A rule's `recall_target` is a fraction of the label's whole
  budget, so repeated labels add up: two rules at `recall 0.6` on a 200-point
  label claimed 240, and `proportional_to_marginal` spillover cannot compensate
  because its pool clips at zero. Now **`[CLM-153]`**.

## [0.5.0] — 2026-07-31

The research release, accompanying the submitted article and the Code
Ocean capsule. No change to the label-generation core.

### Added

- **`CITATION.cff`.**

### Changed

- **Coded `[CLM-1xx]` configuration errors abort the run.**
  `InfeasibleAllocationError` (`15x`) is unchanged: it remains a per-dataset
  skip, because another dataset's cluster sizes may well satisfy the same rules.

## [0.4.0] — 2026-07-31

Wizard and config-renderer. No change to the label-generation core.

### Added

- **`generate_config.py` can now emit every documented `clm_label` option.**
  `skew_params`, `concentrated_labels`, `competing_noise`, `target_metric`
  (including `scope`, `tolerance`, `max_iter`) and `centroid_dependence.steepness`
  previously had no template slot, so the payload path could not express features
  the manual documents in full; they could only be added by hand-editing the
  rendered YAML. Each block renders only when the payload carries it, so an
  existing payload produces the same config as before.
- **Render-time warnings for configs the engine will reject**. Matching the
  existing `skew_rule`/`data_source` checks: `target_metric` outside
  `single`/`custom` (`[CLM-111]`/`[CLM-114]`), `scope: pair` without `type: mcc`
  *and* `matching_mode: single` (`[CLM-123]`/`[CLM-124]`), and `competing_noise`
  under `random` (`[CLM-115]`).
- **Wizard now asks for `spillover_rule` in `single` mode.** It was a
  `custom`-only question, so a `single` run silently took the default even though
  spillover governs every point the rule does not claim.
- **Wizard now asks for `concentrated_labels`** when `spillover_rule:
  concentrated` is chosen.

### Fixed

- **`generate_config` raised `NameError` on import under Python 3.11–3.13.**
  The new optional-block renderers annotated `List[str]` without importing
  `List` from `typing`. Python 3.14 defers annotation evaluation (PEP 649).
- **The `mdcgen` source.**
  `fetch_mdcgen_data` did
  `import mdcgenpy` and then reached for `mdcgenpy.clusters.ClusterGenerator`,
  so every run failed with
  `module 'mdcgenpy' has no attribute 'clusters'`. Fixed import to
  `from mdcgenpy.clusters import ClusterGenerator` directly, and the import
  guard reports the underlying `ImportError`.
- **The wizard printed a command that fails.**
  On completion, it suggested
  `python main.py <config>`, which raises `ImportError` under the package layout;
  it now prints `python -m clmsynth.main <config>`.
- **The wizard crashed on empty input at the cluster-id prompts.**
  Parsing `single_match.cluster` or a `competing_noise` cluster raised an uncaught
  `IndexError`; an empty cluster list in a `custom` rule was accepted silently and
  surfaced much later as a confusing `[CLM-150]` (zero capacity).

## [0.3.0] — 2026-07-31

### Added

- `clustering_mcc_pair` is now exported from the package's public API (`clmsynth.__all__`),
  alongside `clustering_mcc` and `clustering_ari`. It is
  the 2x2 Matthews phi that `target_metric.scope: pair` inverts in closed form,
  so callers can now verify that result directly rather than reaching into
  `clmsynth.metrics`.
- `maintainers` field in `pyproject.toml`, distinguishing shared authorship of
  the method from sole ownership of the program.
- Added `CHANGELOG.md`.

### Fixed

- Repository URL in `pyproject.toml` corrected.
- `[CLM-309]`'s explanation corrected in the README and the engine comment. The
  probe and output streams differ because they are seeded differently (`default_rng(probe_seed)` vs
  `default_rng(seed)`), not because the label-count
  draw had advanced the run stream; that only happens under `skew_rule: dirichlet`,
  and is now described as the secondary effect it is.

### Changed

- **`fabricated_data` cluster IDs are now integers `0..K-1`**, matching
  `clustbench` and `mdcgen`. They were strings (`"Class_0"`, …), which meant a
  `clm_label` config's `clusters:` / `single_match.cluster` values had to be
  retyped when moving between sources. The conversion happens in the source
  adapter (`fetch_fabricated_data`); `fabricated_generator` still emits readable
  string labels, so its own standalone CSV output is unchanged.
  `test_data_config_offline.yaml` updated accordingly.
- Authorship recorded.
- **`metrics.evaluate_cluster_label_matching` remains a provisional hook** that no
  part of the pipeline calls. Previously the README both asserted and denied
  that the dependency had been verified.
- `dataset_sources.py` module docstring now describes all four sources (`byoc` was missing) and
  notes that the registry shape is the extension point.

### Removed

- The erroneous-configuration catalog. Its logs had been captured from a
  pre-package layout and no longer matched the current engine, stale module
  paths, the old `dummy` source name, and in one case a raw `IndexError` where
  `[CLM-102]` now fires.

## [0.2.0] — 2026-07-15

Internal, unpublished. Repository and packaging housekeeping; no functional or
user-facing changes.

## [0.1.0] — 2026-07-07

Initial release state: the CLM label engine, four interchangeable data sources:
`clustbench`, `mdcgen`, `fabricated_data`, `byoc`, the `[CLM-###]`
diagnostics registry, the config wizard and template renderer, MCC/ARI
evaluation, and scatter-plot output.

---

*The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).*
