# Test modules

[![Version](https://img.shields.io/badge/version-0.8.0rc3-brightgreen)](https://github.com/A-Gharibian/CLMSynth/releases)

## Main tests

Located in the main tests directory; refer to README for instructions.

| module                       | defends                                                                                     |
|------------------------------|---------------------------------------------------------------------------------------------|
| `test_smoke`                 | First pass                                                                                  |
| `test_00_contract`           | right input produces right output, sensitive                                                |
| `test_01_logic`              | named suspicions and previous bugs, selective                                               |
| `test_02_edge_cases`         | input edge cases, BYOC import rules                                                         |
| `test_03_isolation`          | ownership of state: RNG, config, run folder, logging, plotting imports                      |
| `test_04_failure_modes`      | the pipeline reports instead of aborts, exit codes, `--help`, mdcgen presets, dataset cache |
| `test_05_config_safety`      | the defensive checks for configurations                                                     |
| `test_06_diagnostics`        | the `[CLM-###]` registry safety net, synced with the catalog                                |
| `test_07_text_wizard`        | the wizard's schema                                                                         |
| `test_08_resolved_config`    | running a folder's config reproduces the run                                                |
| `test_09_feature_dependence` | labels that follow a feature: placement, refusals, warnings, the run                        |

Run the offline suite from a checkout. The sdist omits the tests.

```bash
pip install -e ".[test]"
pytest
```

`pytest --fast` skips the tests marked `slow` (about 20: those that start a child
Python process, and a few heavy computations) and lists them as skipped. CI and
release checks run the whole suite; `pytest -m slow` runs only the slow ones.

## CLM Catalogue

Run `python tools/CLM_catalog_gen.py [OUT_DIR] [--threaded]` to regenerate the 62 cases.
OUT_DIR defaults to docs/troubleshooting_catalog. Pass a different one to
generate a candidate catalog for comparison before filing an issue. It must be
absent, empty, or a catalog from an earlier run; anything else is refused before
a file is touched. The catalog is built beside it, in `.<OUT_DIR name>.new`, and
its folders replace OUT_DIR's only when every case gives its diagnostic and exit
code; otherwise, or when the run is stopped, OUT_DIR is as it was. Files in OUT_DIR
outside the generated folders are never touched.
--threaded runs the cases in a thread pool, one worker per CPU. Each case has its
own folder, so the catalog and the report are the same as a serial run's.

## STATIC CI tests

For the static analysis CI gates to run, install the dev extra instead:

```bash
pip install -e ".[dev,viz]"
```

```bash
ruff check src/ tests/ tools/ && mypy && bandit -c pyproject.toml -r src/clmsynth -q
```

All three should pass. Where a finding was traced and
deliberately exempted, the exemption is recorded with its reason next to the
rule it exempts, in `[tool.ruff.lint]` and `[tool.bandit]` in `pyproject.toml`.

The `test` and `dev` dependency groups also support tools such as uv:

```bash
uv sync --group dev
uv run pytest
```

The existing `test` and `dev` extras remain available for pip installs.

<!--
CI runs the suite on Python 3.13–3.15, the static analysis above, and a
packaging job that builds the distributions. The packaging job also runs
`tools/check_release_metadata.py`, which checks that both shipped manuals declare the
current package version. 
-->

## Testing policy

**Ship criterion.** A testing script ships as pytest only if it is deterministic (no
wall-clock timing races, no unbounded network), fast (sub-second to a few
seconds), and asserts a standing invariant or regression rather than documenting a
one-time investigation.

**`06_diagnostics` is the safety net, not the owner.** Registry coverage is a
**union** property across the whole suite: a code asserted in `01_logic` or
`02_edge_cases` is covered and does not need repeating, and overlap is fine. 06
exists so no code falls through; every code that needs testing and has
no home elsewhere gets one there. Coded assertions are not to be stripped out of
the other modules to centralize them.

**Characterisation tests are a feature.** A test may assert current *broken*
behavior on purpose, so that fixing the defect can invert the assertion. Example:
`proportions` given as a mapping got no coded diagnostic when 0.7.2
refused it with `[CLM-134]`, now `[CLM-141]`, and was replaced by
`test_01_logic::test_proportions_given_as_a_mapping_are_refused`.

**What CI leaves out of the test suite**

- **Regression against the manual's Test Data table and the article's results
  tables.** Article and manual material, deferred to CLMSynth-GUI, where a
  front-end for research use is being introduced.
- **Property and fuzz tests over the config surface.** Valuable for *finding*
  new uncoded paths, which is what the 0.7.2 robustness work used them for.

To reproduce a catalog case directly, run it from `docs/troubleshooting_catalog`.

```bash
python -m clmsynth InfeasibleAllocation_15x/CLM-150.yaml --no-viz
```


## Reproducibility tests (upcoming)

The reproducibility tests must pass for every major release (N.x.x)
and are actionable errors if they fail to validate.

## Data generated for publication (upcoming)

The results of the data generated for the accompanying article (*SoftwareX*, 2026)
are archived in Zenodo (embargoed). The code producing those results is not public yet.
