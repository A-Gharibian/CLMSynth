# SPDX-License-Identifier: MIT
"""Sphinx configuration for the CLMSynth site: the Markdown documents and the API."""

import functools
import importlib
import inspect
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_GITHUB_URL = "https://github.com/A-Gharibian/CLMSynth"

# clmsynth is not installed; without src first, the repository's clmsynth/ folder
# imports as an empty namespace package.
sys.path.insert(0, str(_REPO / "src"))

import clmsynth  # noqa: E402

project = "CLMSynth"
author = "Arootin Gharibian"
copyright = "2026, Arootin Gharibian"
release = clmsynth.__version__
version = release

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.linkcode",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinxcontrib.mermaid",
]

source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
root_doc = "index"
exclude_patterns = ["_build"]

myst_enable_extensions = ["dollarmath"]
# engine_internals.md draws its diagram in a ```mermaid fence, as GitHub does.
myst_fence_as_directive = ["mermaid"]
# README links its references by heading, as GitHub resolves them.
myst_heading_anchors = 3

autosummary_generate = True
autosummary_ignore_module_all = False
autodoc_default_options = {"members": True, "show-inheritance": True}
autodoc_member_order = "bysource"
autodoc_typehints = "description"
napoleon_google_docstring = False
napoleon_numpy_docstring = True

html_theme = "pydata_sphinx_theme"
html_title = f"CLMSynth {release}"
html_theme_options = {
    "github_url": _GITHUB_URL,
}


def linkcode_resolve(domain: str, info: dict[str, str]) -> str | None:
    """GitHub source URL (with line range) for a documented Python object."""
    if domain != "py" or not info.get("module"):
        return None
    try:
        obj: object = importlib.import_module(info["module"])
        for part in info["fullname"].split("."):
            obj = getattr(obj, part)
    except Exception:
        return None
    if isinstance(obj, property):
        obj = obj.fget
    elif isinstance(obj, functools.cached_property):
        obj = obj.func
    if obj is None:
        return None
    obj = inspect.unwrap(obj)
    try:
        source_file = inspect.getsourcefile(obj)
        if source_file is None:
            return None
        rel_path = Path(source_file).resolve().relative_to(_REPO).as_posix()
        lines, start = inspect.getsourcelines(obj)
    except (TypeError, OSError, ValueError):
        return None
    end = start + max(len(lines) - 1, 0)
    return f"{_GITHUB_URL}/blob/main/{rel_path}#L{start}-L{end}"
