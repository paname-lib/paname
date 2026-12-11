# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

import matplotlib


matplotlib.use("Agg")  # headless backend, since we only inspect the produced Markdown

import pytest

from paname.metrics.mia import MIAResult
from paname.reporting import MIAReport, ReconstructionReport
from paname.reporting.lang import LEXICON
from paname.reporting.report import (
    _get_disclaimer,
    _get_header_line,
    _get_paname_version,
    generate_mia_report,
    generate_reconstruction_report,
)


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


@pytest.fixture
def mia_results_few_non_members() -> dict[str, MIAResult]:
    """Results with 10 non-members: both default TPRs are unmeasurable (smallest measurable FPR is 10%)."""
    membership = [True] * 10 + [False] * 10
    return {"LossMIA": MIAResult(membership=membership, mia_scores=[0.9, 0.1] * 10)}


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
    md_path = MIAReport(
        results=mia_results,
        title="MIA Report — Synthetic Classification",
        language="en",
        generated_by="Some entity name",
        model_wrapper="SklearnClassifierWrapper",
        target_model_name="RandomForestClassifier",
        random_state=42,
    ).generate(output_dir=tmp_path, filename="mia_report")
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
            model_wrapper="SklearnClassifierWrapper",
            target_model_name="RandomForestClassifier",
            random_state=42,
        )
        content = md_path.read_text(encoding="utf-8")

        assert lex.metadata_heading in content
        assert lex.operator_metadata in content
        assert lex.execution_metadata in content
        assert lex.use_case_metadata in content


def test_generate_mia_report_tpr_not_measurable(tmp_path, mia_results_few_non_members):
    """With too few non-members, the unmeasurable TPRs are shown as n/a with an explanatory note, in every language."""
    for lang, lex in LEXICON.items():
        md_path = generate_mia_report(
            results=mia_results_few_non_members,
            output_dir=tmp_path,
            filename=f"mia_report_{lang}",
            language=lang,
            random_state=42,
        )
        content = md_path.read_text(encoding="utf-8")
        assert lex.metric_unavailable in content
        note = lex.tpr_measurability_note.format(n_non_members=10, min_measurable_fpr="10")
        assert note in content


def test_generate_mia_report_custom_tpr_fprs(tmp_path):
    """A user-chosen FPR gives a TPR metric whose description is built from the localized template."""
    membership = [True] * 10 + [False] * 600
    results = {"LossMIA": MIAResult(membership=membership, mia_scores=list(range(610)), tpr_fprs=[2e-3])}
    for lang, lex in LEXICON.items():
        md_path = generate_mia_report(
            results=results,
            output_dir=tmp_path,
            filename=f"mia_report_fpr_{lang}",
            language=lang,
            random_state=42,
        )
        content = md_path.read_text(encoding="utf-8")
        assert "TPR@0.2%" in content
        # 1/fpr = 500 non-members to be measurable, 10/fpr = 5000 recommended
        description = lex.tpr_metric_description.format(
            fpr="0,2" if lang == "fr" else "0.2",
            n_measurable="500",
            n_recommended="5 000" if lang == "fr" else "5,000",
        )
        assert description in content
