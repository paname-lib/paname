# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Probabilistic discoverable extraction for causal language models."""

from paname.discoverable_extraction.evaluation import (
    DiscoverableExtractionResult,
    ExampleExtraction,
    HuggingfaceDiscoverableExtraction,
    OpenAICompatibleDiscoverableExtraction,
)
from paname.discoverable_extraction.metrics import (
    discoverable_extraction_rate,
    is_discoverably_extractable,
)
from paname.discoverable_extraction.sampling import (
    SamplingConfig,
    SamplingMethod,
    sampling_log_probs,
)


__all__ = [
    "DiscoverableExtractionResult",
    "ExampleExtraction",
    "HuggingfaceDiscoverableExtraction",
    "OpenAICompatibleDiscoverableExtraction",
    "SamplingConfig",
    "SamplingMethod",
    "discoverable_extraction_rate",
    "is_discoverably_extractable",
    "sampling_log_probs",
]
