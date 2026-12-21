"""Sphinx configuration for the kernelkit documentation (Read the Docs)."""

from __future__ import annotations

import os
import sys
import tomllib
from typing import TYPE_CHECKING
from unittest import mock

if TYPE_CHECKING:
    from sphinx.application import Sphinx

DOCS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(DOCS)
PACKAGE = os.path.join(ROOT, "packages", "kernelkit-pytorch")

# Import the package from source. The compiled '_C' extension is not built for the docs,
# so the module that loads it is replaced with a stub; autodoc only needs the Python code.
sys.path.insert(0, os.path.join(PACKAGE, "torch-ext"))
sys.path.insert(0, os.path.join(DOCS, "_ext"))
sys.modules["kernelkit._cmake_ops"] = mock.MagicMock()

with open(os.path.join(PACKAGE, "pyproject.toml"), "rb") as _f:
    _pyproject = tomllib.load(_f)["project"]

project = "kernelkit"
author = "Vedran Hrabar"
copyright = "2026, Vedran Hrabar"
release = _pyproject["version"]
version = ".".join(release.split(".")[:2])

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "myst_parser",
    "sphinx_copybutton",
    "kernelkit_seo",
]

exclude_patterns = ["_build", ".venv*", "Thumbs.db", ".DS_Store"]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
myst_enable_extensions = ["colon_fence"]

autoclass_content = "both"
autodoc_typehints = "description"
autodoc_member_order = "bysource"
autodoc_default_options = {"members": True, "show-inheritance": True}

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "torch": ("https://docs.pytorch.org/docs/stable", None),
}

html_theme = "furo"
html_title = f"kernelkit {release}"
html_static_path = ["_static"]
html_css_files = ["seo.css"]
templates_path = ["_templates"]
html_theme_options = {
    # "edit this page" and "view source" buttons on every page
    "source_repository": "https://github.com/vhrabar/kernelkit-pytorch/",
    "source_branch": "main",
    "source_directory": "docs/",
    "footer_icons": [
        {
            "name": "GitHub",
            "url": "https://github.com/vhrabar/kernelkit-pytorch",
            "html": (
                '<svg stroke="currentColor" fill="currentColor" stroke-width="0" viewBox="0 0 16 16">'
                '<path fill-rule="evenodd" d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 '
                "0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 "
                "1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 "
                "0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 "
                ".27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 "
                "3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0 0 16 8c0-4.42-3.58-8-8-8z"
                '"></path></svg>'
            ),
            "class": "",
        },
    ],
}

# Read the Docs sets the canonical URL of the version being built; the canonical link, sitemap, llms.txt and
# JSON-LD use it.
seo_fallback_url = "https://kernelkit-pytorch.readthedocs.io/en/latest/"
html_baseurl = os.environ.get("READTHEDOCS_CANONICAL_URL", seo_fallback_url)
seo_description = _pyproject["description"]
seo_keywords = _pyproject["keywords"]
seo_author_url = "https://github.com/vhrabar"
seo_repository = "https://github.com/vhrabar/kernelkit-pytorch"
seo_languages = ["Python", "C++", "CUDA", "HIP"]
seo_runtime = "Python 3.12+, PyTorch 2.13+"
seo_license_url = "https://spdx.org/licenses/MIT.html"
seo_summary = """
kernelkit provides kernels that PyTorch lacks, and faster versions of ones it has (import name `kernelkit`). It targets
CUDA 12 and 13, ROCm 10 and CPU, for torch 2.13 and every later release.
"""
seo_links = {
    "GitHub": "https://github.com/vhrabar/kernelkit-pytorch",
    "PyPI": "https://pypi.org/project/kernelkit-pytorch/",
    "Changelog": "https://github.com/vhrabar/kernelkit-pytorch/blob/main/CHANGELOG.md",
}


def _escape_trailing_underscore(
    app: Sphinx, what: str, name: str, obj: object, options: dict[str, object], lines: list[str]
) -> None:
    # ``input_`` would otherwise be parsed as a reST hyperlink reference.
    for i, line in enumerate(lines):
        lines[i] = line.replace(":param input_:", r":param input\_:")


def setup(app: Sphinx) -> None:
    app.connect("autodoc-process-docstring", _escape_trailing_underscore)
