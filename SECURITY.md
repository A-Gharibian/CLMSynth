# Security Policy

[![Security: bandit](https://img.shields.io/badge/security-bandit-yellow.svg)](https://github.com/PyCQA/bandit)

## Supported Versions

Security fixes are applied to the latest release; there is no long-term support branch.

| Version    | Supported                           |
|------------|-------------------------------------|
| >= `0.8.0` | Currently latest GitHub commit only |
| < `0.8.0`  | No, not secure                      |

Fixes target Python 3.13 and newer. Python 3.12 is unsupported: it is still tested,
but a fix is not made or checked for it.

## Reporting a vulnerability

Report privately through GitHub's
[private vulnerability reporting](https://github.com/A-Gharibian/CLMSynth/security/advisories/new)
rather than in a public issue. If you would rather use email, the maintainer's
email address is the one published in `CITATION.cff` and `pyproject.toml`.

## Threat model

This document exists because the static analysis of CLMSynth raises findings that are
*real data flows* but not vulnerabilities in intended use cases.

**CLMSynth is a local, command-line Python program.** It has no
persistent state shared between users apart from configuration files that are shareable artifacts, and
cluster cache data downloaded from the Internet.
As a consequence, **there is no privilege boundary between the person supplying
input and the person running the program.** Guards therefore apply to configuration values and the download cache.
For cached data, guards apply to the data values, since an infected
file can be executed by other means as well.

The dataset cache is the only state kept between runs. It is in the user's own cache folder,
created `0700` on POSIX, or in the folder specified by `CLMSYNTH_CACHE_DIR`. Its files are read with
`allow_pickle=False`, so an entry cannot run code, and a link under an entry's name is replaced.
Whoever can write to the folder can still change the data.

## Standing findings and why they are accepted

### `py/path-injection`: paths from argv and interactive prompts

CodeQL reports "uncontrolled data used in path expression" where a path typed by
the invoking user reaches `open()`:

- `__main__.py` — `sys.argv[1]`, the config path (`clmsynth my_config.yaml`)
- `_config_gen/generate_config.py` — `sys.argv[1]` and `sys.argv[2]`, the payload and output paths
- `_config_gen/config_wizard.py` — the save path the wizard asks for at the prompt

These are part of the program's interface. Refusing a file name or path because the user
typed it would remove documented functionality while hardening nothing: the same
user, at the same privilege level, can reach the same paths that they can read/write with
the program. These findings are dismissed in code scanning as *Won't fix*.

### `py/path-injection`: paths from the configuration file

`output_dir` in the configuration reaches the
run-folder and summary writes in `_single_run.py`. Under the shareable-config case
above, that value can come from someone else.

Impact is nonetheless limited:

- `build_run_dir` creates a fresh `YYYYMMDD_HHMMSS_Source` folder with
  `mkdir(exist_ok=False)` and retries the suffix on collision, so a hostile
  `output_dir` can create a directory tree somewhere unintended but **cannot
  overwrite a chosen existing file**; furthermore, the destination is the first thing the run states.
- `byoc_suite.input_dir` is read-only, and what it can read is constrained by the
  BYOC import requirements: at least two clusters, at least three points each,
  numeric feature columns, no reserved column names. Anything it does read is
  written to the user's own output folder.
- On Windows, opening a network share (`\\host\share\...`) signs Windows in to that
  host as the user, so an `output_dir` or `byoc_suite.input_dir` naming one
  could potentially collect their credentials. The `clmsynth` command refuses such a path (exit 2)
  before opening it, unless it is given `--allow-network-paths`; a location
  mapped to a drive letter or a WSL folder (`\\wsl.localhost\...`) runs. A program
  that calls `run_pipeline` directly is not checked.

- **Names are guarded; directories are deliberately not.** Battery and dataset
  names from the configuration are refused when path-shaped — `_is_plain_name` and
  `_drop_path_shaped_names` in `_single_run.py` reject any name containing `/`, `\`, or `:`,
  or equal to `.` or `..`. A name is not supposed to be a path, so a separator is a category
  error and can be refused without ambiguity.

- `output_dir` and `byoc_suite.input_dir` **are** paths, so there is no category
  error to detect, and every candidate restriction refuses something legitimate:
  rejecting absolute paths breaks scratch space on a cluster and output on another
  volume; requiring containment under the working directory breaks the same cases;
  rejecting `..` breaks `../results`.

Since 0.6.6, both directories are instead **resolved and logged before any work
begins**, so a configuration cannot quietly direct a run somewhere unexpected. The run folder is created
fresh with `mkdir(exist_ok=False)`, so no existing file can be overwritten.

- This alert therefore stays **dismissed** rather than becoming closable.

## What would change this document

The model above rests on the presumption that CLMSynth is being used as intended. It no longer holds if, for example, the
package is run as a service that accepts configurations from untrusted submitters.
