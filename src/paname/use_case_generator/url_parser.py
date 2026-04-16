# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Parse URLs and plain identifiers into a normalized source descriptor."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class SourceType(Enum):
    OPENML_DATASET = "openml_dataset"
    HF_MODEL = "hf_model"
    HF_DATASET = "hf_dataset"
    GITHUB_REPO = "github_repo"
    ARXIV_PAPER = "arxiv_paper"
    SKLEARN_MODEL = "sklearn_model"
    UNKNOWN = "unknown"


@dataclass
class ParsedSource:
    source_type: SourceType
    identifier: str  # canonical ID: openml data_id, HF model/dataset id, arxiv id, etc.
    raw_input: str


def parse_source(raw: str) -> ParsedSource:
    """Parse a URL or plain identifier into a typed source descriptor.

    Supported formats:
        https://www.openml.org/d/1590           -> OPENML_DATASET, "1590"
        https://www.openml.org/search/data/1590 -> OPENML_DATASET, "1590"
        openml:1590                             -> OPENML_DATASET, "1590"
        https://huggingface.co/EleutherAI/pythia-70m            -> HF_MODEL
        https://huggingface.co/datasets/EleutherAI/pile         -> HF_DATASET
        EleutherAI/pythia-70m                   -> HF_MODEL (assumed)
        https://github.com/user/repo            -> GITHUB_REPO
        https://arxiv.org/abs/2304.01373        -> ARXIV_PAPER
        GradientBoostingClassifier              -> SKLEARN_MODEL
    """
    stripped = raw.strip()

    # OpenML URL: openml.org/d/1590 or openml.org/search/data/1590
    m = re.match(r"https?://(?:www\.)?openml\.org/(?:d|search/data(?:/list)?)/(\d+)", stripped)
    if m:
        return ParsedSource(SourceType.OPENML_DATASET, m.group(1), stripped)

    # OpenML shorthand: openml:1590
    m = re.match(r"openml:(\d+)$", stripped)
    if m:
        return ParsedSource(SourceType.OPENML_DATASET, m.group(1), stripped)

    # HuggingFace dataset URL
    m = re.match(r"https?://huggingface\.co/datasets/([^/]+/[^/?#]+)", stripped)
    if m:
        return ParsedSource(SourceType.HF_DATASET, m.group(1), stripped)

    # HuggingFace model URL
    m = re.match(r"https?://huggingface\.co/([^/]+/[^/?#]+)", stripped)
    if m:
        return ParsedSource(SourceType.HF_MODEL, m.group(1), stripped)

    # GitHub URL
    m = re.match(r"https?://github\.com/([^/]+/[^/?#]+)", stripped)
    if m:
        return ParsedSource(SourceType.GITHUB_REPO, m.group(1), stripped)

    # arXiv URL
    m = re.match(r"https?://arxiv\.org/(?:abs|pdf)/(\d+\.\d+)", stripped)
    if m:
        return ParsedSource(SourceType.ARXIV_PAPER, m.group(1), stripped)

    # arXiv shorthand
    m = re.match(r"arxiv:(\d+\.\d+)$", stripped)
    if m:
        return ParsedSource(SourceType.ARXIV_PAPER, m.group(1), stripped)

    # Bare HuggingFace model ID: org/model-name
    m = re.match(r"^[a-zA-Z0-9_-]+/[a-zA-Z0-9._-]+$", stripped)
    if m:
        return ParsedSource(SourceType.HF_MODEL, stripped, stripped)

    # Sklearn model class name: PascalCase, no slashes
    m = re.match(r"^[A-Z][a-zA-Z0-9]+$", stripped)
    if m:
        return ParsedSource(SourceType.SKLEARN_MODEL, stripped, stripped)

    return ParsedSource(SourceType.UNKNOWN, stripped, stripped)
