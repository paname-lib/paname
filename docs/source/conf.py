# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import os
import sys
import tomllib
from pathlib import Path
from urllib.parse import quote


sys.path.insert(0, str(Path(__file__).parent / "_ext"))
# The local guidance extension imports docs.source._ext as a namespace package.
# Keep the repository root importable when the project itself is not installed.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

with (Path(__file__).resolve().parents[2] / "pyproject.toml").open("rb") as _f:
    _project = tomllib.load(_f)["project"]

project = _project["name"].upper()
author = ", ".join(a["name"] for a in _project["authors"])
project_copyright = f"2025-2026, {author}"
release = _project["version"]

# Language of the rendered docs. English is the source language of the RST
# files; the French build renders the same tree with the translations from
# docs/locale (set PANAME_DOCS_LANG=fr, see `make html-fr` in docs/Makefile).
language = os.environ.get("PANAME_DOCS_LANG", "en")
locale_dirs = ["locale/"]

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

# -- General configuration ---------------------------------------------------

extensions = [
    "markdown_include",
    "paname_guidance",
    "sphinx.ext.autodoc",  # Core library for generating docs from docstrings
    "autoapi.extension",  # Generate API docs from source without importing PANAME
    "sphinx.ext.napoleon",  # Support for Google and NumPy style docstrings
    "sphinx.ext.viewcode",  # Add links to highlighted source code
    "sphinx.ext.intersphinx",  # Link to other project's documentation
    "nbsphinx",  # Expose notebooks in sphinx directly
    "nbsphinx_link",
]

# -- Type Hint Configuration ---------------------------
autodoc_typehints = "description"
autodoc_typehints_description_target = "documented"
autodoc_typehints_format = "short"
python_use_unqualified_type_names = True  # Drops the module prefix for readability
napoleon_use_ivar = True  # Avoid duplicate attribute directives with AutoAPI

# -- Autodoc settings --------------------------------------------------------
autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "private-members": True,
    "special-members": False,
    "show-inheritance": True,
}

# Optional extras may not be installed when building the docs (e.g. vllm on macOS/CPU).
autodoc_mock_imports = [
    "diffusers",
    "llama_cpp",
    "onnx",
    "onnxruntime",
    "vllm",
]

# AutoAPI reads the source tree statically, so building the API reference does
# not require importing PANAME or installing its runtime dependencies.
autoapi_dirs = ["../../src/paname"]
autoapi_root = "generated"
autoapi_add_toctree_entry = False
autoapi_options = [
    "members",
    "private-members",
    "show-inheritance",
    "show-module-summary",
]

nbsphinx_execute = "never"
nbsphinx_link_target_root = "conf.py"
templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", ".venv"]

# -- Options for HTML output -------------------------------------------------

notebook_source_url = "https://github.com/paname-lib/paname/blob/main"

# Using Furo
html_theme = "furo"

# Furo-specific customization
# Documentation: https://pradyunsg.me/furo/customisation/
# Brand palette: primary #7F47DD, secondary #88A80D, accent #FBAE17
BRAND_PRIMARY = "#7F47DD"
BRAND_PRIMARY_DARK = "#512F8D"
BRAND_SECONDARY = "#667E06"
BRAND_ACCENT = "#FBAE17"

# Light theme brand colors. Tints use color-mix() for theme backgrounds.
BRAND_CSS_VARIABLES = {
    "color-brand-primary": BRAND_PRIMARY,
    "color-brand-secondary": BRAND_SECONDARY,
    "color-brand-content": BRAND_PRIMARY,
    "color-link": BRAND_PRIMARY_DARK,
    "color-link--hover": BRAND_SECONDARY,
    "color-link--visited": BRAND_PRIMARY_DARK,
    "color-announcement-background": BRAND_ACCENT,
    "color-announcement-text": "#1A1A1A",
    "color-sidebar-brand-text": BRAND_PRIMARY,
    "color-sidebar-caption-text": BRAND_SECONDARY,
    # "color-sidebar-search-border": BRAND_PRIMARY,
    # "color-sidebar-search-icon": BRAND_PRIMARY,
    "color-toc-title-text": BRAND_SECONDARY,
    "color-toc-item-text--hover": BRAND_SECONDARY,
    "color-toc-item": BRAND_PRIMARY_DARK,
    "color-api-name": BRAND_PRIMARY,
    "color-sidebar-link-item": BRAND_PRIMARY_DARK,
    "color-topic-title": BRAND_PRIMARY,
    "color-topic-title-background": f"color-mix(in srgb, {BRAND_PRIMARY} 15%, transparent)",
    "color-inline-code-background": f"color-mix(in srgb, {BRAND_PRIMARY} 10%, transparent)",
    "color-table-header-background": f"color-mix(in srgb, {BRAND_PRIMARY} 10%, transparent)",
    "color-highlighted-background": f"color-mix(in srgb, {BRAND_ACCENT} 25%, transparent)",
}

DARK_PRIMARY = "#CBB0FF"
DARK_SECONDARY = "#BEDB67"
DARK_BRAND_CSS_VARIABLES = {
    **BRAND_CSS_VARIABLES,
    "color-brand-primary": DARK_PRIMARY,
    "color-brand-secondary": DARK_SECONDARY,
    "color-brand-content": DARK_PRIMARY,
    "color-link": DARK_PRIMARY,
    "color-link--hover": DARK_SECONDARY,
    "color-link--visited": DARK_PRIMARY,
    "color-sidebar-brand-text": DARK_PRIMARY,
    "color-sidebar-caption-text": DARK_SECONDARY,
    "color-toc-title-text": DARK_SECONDARY,
    "color-toc-item-text--hover": DARK_SECONDARY,
    "color-toc-item": DARK_PRIMARY,
    "color-api-name": DARK_PRIMARY,
    "color-sidebar-link-item": DARK_PRIMARY,
    "color-topic-title": DARK_PRIMARY,
    "color-topic-title-background": f"color-mix(in srgb, {DARK_PRIMARY} 15%, transparent)",
    "color-inline-code-background": f"color-mix(in srgb, {DARK_PRIMARY} 10%, transparent)",
    "color-table-header-background": f"color-mix(in srgb, {DARK_PRIMARY} 10%, transparent)",
}

html_theme_options = {
    "sidebar_hide_name": True,
    "navigation_with_keys": True,
    "light_logo": "paname-logo-light.svg",
    "dark_logo": "paname-logo-dark.svg",
    "light_css_variables": BRAND_CSS_VARIABLES,
    "dark_css_variables": DARK_BRAND_CSS_VARIABLES,
}

html_context = {
    "repository_url": _project["urls"]["Repository"],
    "current_language": language,
}

html_static_path = ["_static"]
# Sphinx appends a content-based "?v=" checksum to static assets, so changed
# stylesheets are re-fetched by browsers without a manual cache clear.
html_css_files = ["paname.css"]


def notebook_source_link(app, pagename, _templatename, context, _doctree):
    """Point linked notebook pages to their original source."""
    target = app.env.metadata.get(pagename, {}).get("nbsphinx-link-target")
    if target is not None:
        notebook = (Path(app.srcdir) / target).resolve()
        repository_root = Path(__file__).resolve().parents[2]
        relative_path = notebook.relative_to(repository_root).as_posix()
        context["theme_source_view_link"] = f"{notebook_source_url}/{quote(relative_path)}"


def setup(app):
    app.connect("html-page-context", notebook_source_link)
