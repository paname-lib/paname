# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Parametric reference-free MIA defined by a per-batch scoring function."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Generic, TypeVar

import numpy as np

from paname.extraction_techniques.mia import scores
from paname.extraction_techniques.mia.base import AbstractMIA
from paname.extraction_techniques.mia.registry import register_mia
from paname.io.dataset import DataloaderBuilder, MIADataset


BatchT = TypeVar("BatchT")
ModelWrapperT = TypeVar("ModelWrapperT")
MIAScore = np.ndarray
ScoreFn = Callable[[ModelWrapperT, BatchT], MIAScore]


@register_mia("Loss", score_fn=scores.loss, name="Loss")
@register_mia("Perplexity", score_fn=scores.perplexity, name="Perplexity")
@register_mia("Z-lib", score_fn=scores.zlib_ratio, name="Z-lib")
@register_mia("Min-k-prob", score_fn=partial(scores.min_k_logprob, k=10), name="Min-k-prob")
class ScoreMIA(AbstractMIA[ModelWrapperT, BatchT], Generic[ModelWrapperT, BatchT]):
    r"""Reference-free MIA parameterised by a pure scoring function.

    Concrete score functions live in
    :mod:`paname.extraction_techniques.mia.scores` (loss, perplexity,
    zlib_ratio, min_k_logprob). New reference-free attacks should typically
    be added as a function there, not as a new subclass.

    Parameters
    ----------
    model_wrapper : ModelWrapperT
        Target model wrapper. The protocol it must satisfy is dictated by
        ``score_fn`` (e.g. :class:`LossModelWrapper` for ``scores.loss``,
        :class:`CausalProbsModelWrapper` for ``scores.perplexity``).
    score_fn : Callable[[ModelWrapperT, BatchT], np.ndarray]
        Pure function mapping ``(model_wrapper, batch)`` to a 1D array of
        per-sample scores. Higher = more likely member.
    name : str | None
        Human-readable label used as the result key in reports. Falls back to
        ``score_fn.__name__`` when omitted.
    """

    requires_fitting: bool = False

    def __init__(
        self,
        model_wrapper: ModelWrapperT,
        score_fn: ScoreFn,
        name: str | None = None,
    ):
        super().__init__(model_wrapper)
        self._score_fn = score_fn
        self._name = name or getattr(score_fn, "__name__", "ScoreMIA")

    @property
    def name(self) -> str:
        return self._name

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        pass

    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        return self._score_fn(self._model_wrapper, batch)
