"""
Shared setup for the whole suite.
"""

import gzip
import io
import logging
import urllib.error
from email.message import Message

import numpy as np
import pytest

import clmsynth
from clmsynth._input_sources import clustbench_source, dataset_cache


def pytest_addoption(parser):
    """`pytest --fast` skips the tests marked slow; a plain `pytest` runs them all."""
    parser.addoption("--fast", action="store_true", default=False,
                     help="skip tests marked slow: child Python processes and heavy computations")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--fast"):
        return
    skip = pytest.mark.skip(reason="slow; run without --fast")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    """This test's dataset cache folder, named by CLMSYNTH_CACHE_DIR."""
    folder = tmp_path / "cache"
    monkeypatch.setenv(dataset_cache.ENV_VAR, str(folder))
    return folder


class Network(list[str]):
    """Every clustbench URL requested, in order. A URL ending in one of `flaky`
    times out once. Each dataset has `rows` points."""

    rows = 40

    def __init__(self) -> None:
        super().__init__()
        self.flaky: set[str] = set()


def _gz(lines) -> io.BytesIO:
    return io.BytesIO(gzip.compress("\n".join(lines).encode()))


@pytest.fixture
def network(monkeypatch):
    """clustbench's downloads, stubbed: each dataset and each base_url has data of its
    own, two labelings, three clusters."""
    calls = Network()

    def urlopen(url, timeout=None):
        calls.append(url)
        for ending in [e for e in calls.flaky if url.endswith(e)]:
            calls.flaky.discard(ending)
            raise urllib.error.URLError("timed out")
        n = calls.rows
        shift = sum(map(ord, url.rsplit(".", 2)[0])) % 97
        if url.endswith(".data.gz"):
            return _gz(f"{(i * 0.37 + shift) % 11:.4f} {np.sin(i + shift):.6f}" for i in range(n))
        if url.endswith(".labels0.gz"):
            return _gz(str(i % 3) for i in range(n))
        if url.endswith(".labels1.gz"):
            return _gz(str(i % 2) for i in range(n))
        raise urllib.error.HTTPError(url, 404, "not found", Message(), None)

    monkeypatch.setattr(clustbench_source._OPENER, "open", urlopen)
    return calls


@pytest.fixture(autouse=True, scope="session")
def _session_environment(tmp_path_factory):
    """No test reads or writes the user's dataset cache: a run a test starts, a
    batch's runs included, finds it in a folder of the session's own."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("CLMSYNTH_CACHE_DIR", str(tmp_path_factory.mktemp("dataset_cache")))
        # Select a headless backend without importing the optional plotting stack.
        patch.setenv("MPLBACKEND", "Agg")
        yield


def pytest_report_collectionfinish(config):
    """Which clmsynth the suite imports: the source tree or an installed copy.
    Unlike `pytest_report_header`, this also prints under `-q`."""
    return f"clmsynth {clmsynth.__version__}: {clmsynth.__file__}"


@pytest.fixture(autouse=True)
def _restore_root_logging():
    """In-process CLI `main()` calls run `configure_cli_logging()`, which attaches
    `SingleLineFilter` to root handlers and sets the root level."""
    root = logging.getLogger()
    level = root.level
    handlers = list(root.handlers)
    root_filters = list(root.filters)
    handler_settings = [(h, h.level, list(h.filters)) for h in handlers]
    disabled = logging.root.manager.disable
    try:
        yield
    finally:
        root.setLevel(level)
        root.handlers[:] = handlers
        root.filters[:] = root_filters
        for handler, handler_level, filters in handler_settings:
            handler.setLevel(handler_level)
            handler.filters[:] = filters
        logging.disable(disabled)


@pytest.fixture
def visualization():
    """Load plotting support only for tests that exercise it."""
    pytest.importorskip("matplotlib")
    from clmsynth._extras import visualization

    return visualization


@pytest.fixture
def no_plots(monkeypatch):
    """Stop `run_pipeline` from rendering anything: the patched plotter returns True.

    Patched on `clmsynth._extras.visualization`, which `_single_run` imports per call.
    """
    try:
        import clmsynth._extras.visualization as visualization
    except ImportError:
        return
    monkeypatch.setattr(visualization, "plot_feature_scatter", lambda *a, **k: True)


@pytest.fixture
def yaml():
    """PyYAML, which is optional (the `yaml` extra). A test that reads or writes
    YAML takes this fixture, and skips where PyYAML is not installed."""
    return pytest.importorskip("yaml")
