# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import matplotlib


matplotlib.use("Agg")  # headless backend, since we only inspect the produced Markdown

import pytest

from paname.metrics.mia import MIAResult
from paname.reporting.lang import LEXICON
from paname.reporting.report import _get_disclaimer, _get_header_line, _get_paname_version, generate_mia_report


@pytest.fixture
def mia_results() -> dict[str, MIAResult]:
    return {
        "LossMIA": MIAResult(
            membership=[True, False, True, False, True, False],
            mia_scores=[0.9, 0.1, 0.85, 0.2, 0.8, 0.15],
        ),
        "PerplexityMIA": MIAResult(
            membership=[True, False, True, False, True, False],
            mia_scores=[0.7, 0.3, 0.75, 0.25, 0.72, 0.28],
        ),
    }


def test_disclaimer_and_header_line_mention_paname_version_and_commit():
    """The header line and disclaimer must embed the PANAME version and build commit."""
    lex = LEXICON["fr"]

    version = _get_paname_version()
    header = _get_header_line(lex)
    disclaimer = _get_disclaimer(lex)

    assert version in header and version in disclaimer
    # both are composed from the same template pieces
    assert header.startswith("Rapport généré par PANAME v")
    assert disclaimer.startswith("Rapport généré par PANAME v")
    assert "Ce rapport est un outil d'aide à la décision technique" in disclaimer
    assert "certification de conformité juridique délivrée par la CNIL" in disclaimer


def test_generate_mia_report_contains_header_and_disclaimer(tmp_path, mia_results):
    """The generated Markdown report must contain the header mention and the footer disclaimer."""
    md_path = generate_mia_report(
        results=mia_results,
        output_dir=tmp_path,
        filename="mia_report",
        title="MIA Report — Synthetic Classification",
        language="en",
        generated_by="Some entity name",
        model_wrapper="ScikitClassifierWrapper",
        target_model_name="RandomForestClassifier",
        random_state=42,
    )
    lex = LEXICON["en"]
    content = md_path.read_text(encoding="utf-8")
    version = _get_paname_version()
    header = _get_header_line(lex)
    disclaimer = _get_disclaimer(lex)

    assert md_path.exists()
    # Header mention appears right under the title
    assert f"*{header}*" in content
    # Footer disclaimer appears in the report
    assert disclaimer in content
    assert version in content
    # The disclaimer must come after the Score Distributions section (footer)
    assert content.index(disclaimer) > content.index("## Score Distributions")


def test_generate_mia_report_language(tmp_path, mia_results):
    for lang, lex in LEXICON.items():
        md_path = generate_mia_report(
            results=mia_results,
            output_dir=tmp_path,
            filename="mia_report",
            language=lang,
            generated_by="Some entity name",
            model_wrapper="ScikitClassifierWrapper",
            target_model_name="RandomForestClassifier",
            random_state=42,
        )
        content = md_path.read_text(encoding="utf-8")

        assert lex.metadata_heading in content
        assert lex.operator_metadata in content
        assert lex.execution_metadata in content
        assert lex.use_case_metadata in content
