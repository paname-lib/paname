# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from tyro.extras import SubcommandApp

from paname.extraction_techniques.discoverable_extraction.evaluation import DiscoverableExtraction


logger = logging.getLogger(name="paname")

try:
    from use_cases import discoverable_extraction_wikipedia
except ImportError:
    # Optional use case: requires the reporting group (matplotlib) to plot results.
    logger.warning("Discoverable-extraction use cases unavailable: install the 'reporting' extra to enable them.")
    discoverable_extraction_wikipedia = None

## Registry
# Registry of discoverable-extraction techniques & use cases.

DiscoverableExtractionName = Literal["DiscoverableExtraction",]

DiscoverableExtractionRegistry = dict[DiscoverableExtractionName, tuple[type[DiscoverableExtraction], dict[str, Any]]]
DISCOVERABLE_EXTRACTION_REGISTRY: DiscoverableExtractionRegistry = {
    "DiscoverableExtraction": (DiscoverableExtraction, {}),
}

DiscoverableExtractionUseCaseName = Literal["DISCOVERABLE_EXTRACTION_WIKIPEDIA",]

FILTERED_DISCOVERABLE_EXTRACTION_USE_CASE_REGISTRY = {}

if discoverable_extraction_wikipedia is not None:
    FILTERED_DISCOVERABLE_EXTRACTION_USE_CASE_REGISTRY["DISCOVERABLE_EXTRACTION_WIKIPEDIA"] = (
        discoverable_extraction_wikipedia
    )


## Commands
def list_techniques() -> None:
    """List all possible discoverable-extraction techniques."""
    for technique_name in DISCOVERABLE_EXTRACTION_REGISTRY:
        print(technique_name)


def use_cases() -> None:
    """List all available discoverable-extraction use cases and exit."""
    for use_case_name in FILTERED_DISCOVERABLE_EXTRACTION_USE_CASE_REGISTRY:
        print(use_case_name)


def run(
    use_case_name: DiscoverableExtractionUseCaseName,
    model: str,
    created_after: datetime,
    modified_before: datetime | None = None,
    cohort_size: int = 1_000,
    sampling: Literal["greedy", "top_k", "top_p"] = "top_k",
    top_k: int = 40,
    top_p: float = 0.9,
    probabilities: list[float] | None = None,
    max_attempts: int = 10**4,
    output: Path | None = None,
    no_cache: bool = False,
    no_pile_wikipedia: bool = False,
) -> None:
    """Run a discoverable-extraction use case and save its output.

    Parameters
    ----------
    use_case_name:
        Name of the registered discoverable-extraction use case to run.
    model:
        Model to evaluate, e.g. ``pythia`` or ``mistral``.
    created_after:
        Start date of the recent Wikipedia cohort.
    modified_before:
        End date of the old Wikipedia cohort, when not sampled from The Pile.
    cohort_size:
        Number of articles kept per Wikipedia cohort.
    sampling:
        Sampling policy of the extraction-rate curves.
    top_k:
        Number of candidates kept when ``sampling`` is ``top_k``.
    top_p:
        Cumulative probability kept when ``sampling`` is ``top_p``.
    probabilities:
        Minimum extraction probabilities ``p`` to plot.
    max_attempts:
        Largest query budget ``n`` shown on the x-axis.
    output:
        Output path of the graph.
    no_cache:
        Ignore any cached Wikipedia cohorts and rescan the dataset.
    no_pile_wikipedia:
        Sample the old cohort from a date-filtered Wikipedia instead of The Pile.
    """
    use_case_module = FILTERED_DISCOVERABLE_EXTRACTION_USE_CASE_REGISTRY.get(use_case_name)
    if use_case_module is None:
        raise ImportError(f"Use case {use_case_name} is unavailable: install the 'reporting' extra to run it.")
    if probabilities is None:
        probabilities = [0.1, 0.5, 0.9]
    main_argv = [
        "--model",
        model,
        "--created-after",
        created_after.strftime("%Y-%m-%d"),
        "--cohort-size",
        str(cohort_size),
        "--sampling",
        sampling,
        "--top-k",
        str(top_k),
        "--top-p",
        str(top_p),
        "--probabilities",
        *(str(probability) for probability in probabilities),
        "--max-attempts",
        str(max_attempts),
    ]
    if modified_before is not None:
        main_argv += ["--modified-before", modified_before.strftime("%Y-%m-%d")]
    if output is not None:
        main_argv += ["--output", str(output)]
    if no_cache:
        main_argv.append("--no-cache")
    if no_pile_wikipedia:
        main_argv.append("--no-pile-wikipedia")
    use_case_module.main(main_argv)  # type: ignore[arg-type]


def build_app() -> SubcommandApp:
    """Build the ``discoverable-extraction`` subcommand group (``list``, ``run``, ``use-cases``)."""
    app = SubcommandApp()
    app.command(name="list")(list_techniques)
    app.command(name="use-cases")(use_cases)
    app.command(name="run")(run)
    return app
