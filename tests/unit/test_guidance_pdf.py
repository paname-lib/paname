# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Keep the published questionnaire PDF, its TeX and the web guide in agreement.

The source checks always run. Checking the actual PDF text additionally requires
Poppler's ``pdftotext`` executable; no models, downloads or Sphinx build are used.
"""

import json
import re
import shutil
import subprocess
import unicodedata
from pathlib import Path

import pytest

from paname.guidance.taxonomy import ATTACK_CATALOG, BACKENDS, TASKS


ROOT = Path(__file__).resolve().parents[2]
GUIDE = ROOT / "docs/source/_static/guidance.js"
DOCUMENT = ROOT / "docs/questionnaire/fiches-attaques-wrappers"
TEX = DOCUMENT.with_suffix(".tex").read_text(encoding="utf-8")
JAVASCRIPT = GUIDE.read_text(encoding="utf-8")


def wording(name: str) -> dict[str, list[str]]:
    """Read the literal wording displayed by the browser, without executing JS."""
    block = JAVASCRIPT.split(f"const {name} = {{", 1)[1].split("\n  };", 1)[0]
    return {key: json.loads(value) for key, value in re.findall(r"^\s*(\w+): (\[.*\]),$", block, re.MULTILINE)}


def normalize(text: str) -> str:
    """Ignore PDF line wrapping, hyphenation, punctuation and font ligatures."""
    return re.sub(r"[\W_]", "", unicodedata.normalize("NFKD", text).casefold())


def question_ids() -> dict[str, str]:
    """Associate PDF reference numbers with the actual web questions."""
    result = {}
    for group in (wording("taskLabels"), wording("facts")):
        for key, (question, _) in group.items():
            match = re.search(r"\\textbf\{(\d\.\d+) " + re.escape(question), TEX)
            assert match, f"Web question absent from TeX: {key}: {question}"
            result[key] = match[1]
    return result


def technique_boxes() -> dict[str, dict[str, str]]:
    """Read the displayed task/resource/signal rows of each technique box."""
    boxes = {}
    current = None
    for line in TEX.splitlines():
        title = re.search(r"\\href\{[^{}]+\}\{([^{}]+)\}\};$", line)
        if title and title[1] in ATTACK_CATALOG:
            current = title[1]
        elif current and r"{\textbf{1. Task:" in line:
            content = line.split(r"{\textbf", 1)[1].removesuffix("};")
            boxes[current] = {}
            for row in (r"\textbf" + content).split(r"\\[1.6mm]"):
                match = re.fullmatch(r"\\textbf\{([^{}]+)\}(.*)", row)
                assert match, f"Unrecognised PDF row: {row}"
                boxes[current][match[1]] = match[2]
            current = None
    return boxes


@pytest.fixture(scope="module")
def pdf_text() -> str:
    """Extract the committed binary PDF, so a stale PDF cannot pass unnoticed."""
    executable = shutil.which("pdftotext")
    if executable is None:
        return pytest.skip("Actual PDF comparison requires Poppler pdftotext; TeX checks still run")
    result = subprocess.run(
        [executable, "-raw", str(DOCUMENT.with_suffix(".pdf")), "-"],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    return normalize(result.stdout)


@pytest.mark.parametrize("group", ["taskLabels", "facts"])
def test_web_questions_and_explanations_match_tex(group: str):
    for key, texts in wording(group).items():
        for text in texts:
            assert text in TEX, f"TeX wording differs from web {group}.{key}: {text}"
    ids = question_ids()
    assert len(set(ids.values())) == len(ids), "PDF question numbers must be unique"
    assert set(wording("taskLabels")) == set(TASKS) | {"other"}


@pytest.mark.parametrize("group", ["taskLabels", "facts"])
def test_web_questions_and_explanations_match_pdf(group: str, pdf_text: str):
    for key, texts in wording(group).items():
        for text in texts:
            assert normalize(text) in pdf_text, f"PDF wording differs from web {group}.{key}: {text}"


def test_pdf_starts_with_the_model_task(pdf_text: str):
    assert normalize("1. What does your model do?") in pdf_text
    assert normalize("What would you like to evaluate?") not in pdf_text
    assert 'const stages = ["task"]' in JAVASCRIPT
    for label in BACKENDS.values():
        assert normalize(label) in pdf_text


def test_every_catalogue_technique_has_a_pdf_source_box():
    assert set(technique_boxes()) == set(ATTACK_CATALOG)


@pytest.mark.parametrize("name", ATTACK_CATALOG)
def test_technique_box_matches_questionnaire_prerequisites(name: str):
    spec = ATTACK_CATALOG[name]
    rows = technique_boxes()[name]
    ids = question_ids()
    tasks = re.findall(r"\b1\.\d+\b", rows["1. Task:"])
    assert set(tasks) == {ids[task] for task in spec.tasks}
    mandatory = set()
    alternatives = []
    for label in ("2. Knowledge and resources:", "3. Model access:"):
        for condition in rows[label].split("; "):
            references = set(re.findall(r"\b[23]\.\d+\b", condition))
            if condition.strip().startswith("At least ONE:"):
                assert " OR " in condition
                alternatives.append(frozenset(references))
            else:
                mandatory.update(references)
    assert mandatory == {ids[key] for key in spec.requires}
    assert set(alternatives) == {frozenset(ids[key] for key in group) for group in spec.any_of}
    assert spec.source in TEX


@pytest.mark.parametrize("name", ATTACK_CATALOG)
def test_committed_pdf_contains_current_technique_box(name: str, pdf_text: str):
    """Check the binary as well as its source, including the prerequisite rows."""
    assert normalize(name) in pdf_text
    for label, content in technique_boxes()[name].items():
        text = re.sub(r"\\\\\[[^\]]+\]", " ", label + content)
        assert normalize(text) in pdf_text, f"PDF box differs from TeX: {name}: {label}"


def test_wrapper_outputs_match_questionnaire_and_pdf(pdf_text: str):
    """Keep the wrapper reference page aligned with the cards shown online."""
    block = JAVASCRIPT.split("const wrappers = [", 1)[1].split("\n  ];", 1)[0]
    wrappers = re.findall(r'name: ("[^"\n]+"),.*?outputs: ("[^"\n]+")', block, re.DOTALL)
    assert wrappers, "No wrapper cards found in the web questionnaire"
    for name, outputs in wrappers:
        for literal in (name, outputs):
            text = json.loads(literal)
            assert text in TEX, f"Wrapper wording differs in TeX: {text}"
            assert normalize(text) in pdf_text, f"Wrapper wording differs in PDF: {text}"
