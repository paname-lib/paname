# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import tomllib
from pathlib import Path


# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

with (Path(__file__).resolve().parents[2] / "pyproject.toml").open("rb") as _f:
    _project = tomllib.load(_f)["project"]

project = _project["name"].capitalize()
author = ", ".join(a["name"] for a in _project["authors"])
project_copyright = f"2025-2026, {author}"
release = _project["version"]

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",  # Core library for generating docs from docstrings
    "sphinx.ext.autosummary",  # Generate summary tables
    "sphinx.ext.napoleon",  # Support for Google and NumPy style docstrings
    "sphinx.ext.viewcode",  # Add links to highlighted source code
    "sphinx.ext.intersphinx",  # Link to other project's documentation
]

# -- Type Hint Configuration ---------------------------
autodoc_typehints = "description"
autodoc_typehints_description_target = "documented"
autodoc_typehints_format = "short"
python_use_unqualified_type_names = True  # Drops the module prefix for readability

# -- Autodoc settings --------------------------------------------------------
autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "private-members": True,
    "special-members": False,
    "show-inheritance": True,
}

autosummary_generate = True
templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", ".venv"]

# -- Options for HTML output -------------------------------------------------

# Using Furo
html_theme = "furo"

# Furo-specific customization
# Documentation: https://pradyunsg.me/furo/customisation/
html_theme_options = {
    "sidebar_hide_name": True,
    "navigation_with_keys": True,
    "light_logo": "paname-logo-light.svg",
    "dark_logo": "paname-logo-dark.svg",
    "light_css_variables": {
        "color-brand-primary": "#0055ff",
        "color-brand-content": "#0055ff",
    },
}

html_static_path = ["_static"]
