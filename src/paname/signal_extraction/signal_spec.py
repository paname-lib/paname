# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Machine-readable declaration of the signals consumed by a membership inference attack."""

from dataclasses import dataclass
from typing import Literal, TypeAlias

from paname.signal_extraction.extractors import SignalExtractor

SignalSource: TypeAlias = Literal["target", "reference", "shadow_pool", "dataset"]
SignalDataset: TypeAlias = Literal["audit", "population", "perturbed", "neighbors"]


@dataclass(frozen=True)
class SignalSpec:
    """Declares how one signal consumed by an MIA is produced.

    extractor  : the SignalExtractor to apply.
    source     : which model the extractor is applied to.
                 "dataset" means no inference (e.g. a raw text column).
    dataset    : which dataset the extractor is applied to. "perturbed" and
                 "neighbors" are MIA-generated derivatives of the audit set and
                 cannot be produced by a generic collector.
    stack_axis : axis along which repeated extractions are stacked
                 (shadow models, perturbation queries, neighbors), or None
                 for a single extraction.
    """

    extractor: SignalExtractor
    source: SignalSource = "target"
    dataset: SignalDataset = "audit"
    stack_axis: int | None = None

    @property
    def is_externally_collectable(self) -> bool:
        """True if a generic collector can produce this signal from
        (model wrappers, shadow pool, dataset) without MIA-owned generators."""
        return self.dataset in ("audit", "population")
