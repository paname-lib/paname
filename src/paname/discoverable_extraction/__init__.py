# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Probabilistic discoverable extraction for causal language models."""

from paname.discoverable_extraction.evaluation import (
    DiscoverableExtractionResult,
    ExampleExtractionResult,
    HuggingfaceDiscoverableExtraction,
    OpenAICompatibleDiscoverableExtraction,
    compute_suffix_log_probability,
)
from paname.discoverable_extraction.metrics import (
    discoverable_extraction_rate,
    extraction_probability,
    is_discoverably_extractable,
)
from paname.discoverable_extraction.sampling import (
    SamplingConfig,
    SamplingMethod,
    sampling_log_probs,
    suffix_log_probability,
)


__all__ = [
    "DiscoverableExtractionResult",
    "ExampleExtractionResult",
    "HuggingfaceDiscoverableExtraction",
    "OpenAICompatibleDiscoverableExtraction",
    "SamplingConfig",
    "SamplingMethod",
    "compute_suffix_log_probability",
    "discoverable_extraction_rate",
    "extraction_probability",
    "is_discoverably_extractable",
    "sampling_log_probs",
    "suffix_log_probability",
]
