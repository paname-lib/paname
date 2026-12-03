# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Report generation for PANAME audits.

This package exposes :func:`~paname.reporting.report.generate_mia_report`, which
builds a localised report (Markdown text plus figures) from MIA and
reconstruction results. The user-facing strings live in
:mod:`paname.reporting.lang`.
"""

from paname.reporting.report import generate_mia_report


__all__ = ["generate_mia_report"]
