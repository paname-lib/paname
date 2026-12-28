# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Perplexity-based Membership Inference Attack.

This module provides :class:`PerplexityMIA`, a standard reference-free baseline
for large language models that scores membership with the (negated) sequence
perplexity, under the assumption that training sequences have lower perplexity.
"""

from itertools import chain
from typing import NamedTuple

import numpy as np

from paname.extraction_techniques.mia.base import SignalBasedAbstractMIA
from paname.io.dataset import DataloaderBuilder, PanameDataset
from paname.signal_extraction.extractors import ActualCausalLogProbsExtractor
from paname.signal_extraction.model_wrappers.base import ActualCausalLogProbsWrapper
from paname.typing import MIAScore, RaggedArraySignal, TextData


class PerplexitySignals(NamedTuple):
    """Signals extracted by :class:`PerplexityMIA._acquire_signals`."""

    target_model_causal_logprobs: RaggedArraySignal


class PerplexityMIA(SignalBasedAbstractMIA[ActualCausalLogProbsWrapper, TextData]):
    r"""
    Perplexity-based Membership Inference Attack.

    This is a standard baseline for Large Language Models (LLMs) and
    other generative sequence models. It assumes that sequences the model was
    trained on will have lower perplexity than unseen sequences.

    **Overview**

    Perplexity is a measure of how well a probability distribution or model
    predicts a sample. In the context of LLMs, it is the geometric mean of
    the inverse probability of the tokens in a sequence. This method uses the
    **negated perplexity** as a membership score, as higher values (closer to 0)
    indicate lower perplexity and thus a higher likelihood of membership.

    .. note::
        Perplexity is mathematically equivalent to the exponential of the
        cross-entropy loss. Therefore, this method is the generative
        counterpart to :class:`~paname.extraction_techniques.mia.loss_mia.LossMIA`.

    **Mathematical Principle**

    Given a sequence of tokens :math:`X = (x_1, \dots, x_n)`, the perplexity
    :math:`PP(X)` is defined as:

    .. math::
       PP(X) = \exp\left( -\frac{1}{n} \sum_{i=1}^{n} \log P(x_i | x_{<i}) \right)

    The MIA score :math:`S(X)` is then:

    .. math::
       S(X) = -PP(X)

    **Threat Model**

    +-----------------------+-------------------------------------------------------+
    | Attribute             | Description                                           |
    +=======================+=======================================================+
    | **Knowledge**         | Black-box (Token-level probabilities)                 |
    +-----------------------+-------------------------------------------------------+
    | **Signal**            | Sequence Perplexity                                   |
    +-----------------------+-------------------------------------------------------+
    | **Computation**       | Low (Single forward pass)                             |
    +-----------------------+-------------------------------------------------------+
    | **Data Requirements** | None (Reference-free)                                 |
    +-----------------------+-------------------------------------------------------+

    Parameters
    ----------
    model_wrapper : ActualCausalLogProbsWrapper
        The model wrapper capable of extracting causal (next-token) log-probabilities.

    See Also
    --------
    :class:`paname.extraction_techniques.mia.loss_mia.LossMIA`
        The non-generative equivalent based on scalar loss.
    :class:`paname.extraction_techniques.mia.min_k_prob_mia.MinKProbMIA`
        A more robust LLM extraction technique that looks at the "tail" tokens rather than the mean.
    """

    requires_fitting: bool = False

    def __init__(self, model_wrapper: ActualCausalLogProbsWrapper):

        super().__init__(model_wrapper)
        self._actual_causal_logprobs_extractor = ActualCausalLogProbsExtractor()

    def fit_mia(self, mia_dataset: PanameDataset, dataloader_builder: DataloaderBuilder[TextData]) -> None:
        """
        No-op for PerplexityMIA as it is a reference-free extraction technique.
        """
        ...

    def _acquire_signals(
        self, mia_dataset: PanameDataset, dataloader_builder: DataloaderBuilder[TextData]
    ) -> PerplexitySignals:
        """Acquire the per-token causal log-probabilities of the target model on the audited dataset.

        Parameters
        ----------
        mia_dataset : PanameDataset
            The dataset to compute the membership scores on.
        dataloader_builder : DataloaderBuilder[TextData]
            A callable that returns an iterable dataloader over the dataset.

        Returns
        -------
        signals : PerplexitySignals
            A NamedTuple holding `target_model_causal_logprobs`: per-token causal
            log-probabilities of the audited sequences
        """
        with self._model_wrapper.eval() as model:
            causal_logprobs = [
                self._actual_causal_logprobs_extractor.extract(model, batch)
                for batch in dataloader_builder(mia_dataset)
            ]
        return PerplexitySignals(target_model_causal_logprobs=list(chain.from_iterable(causal_logprobs)))

    @staticmethod
    def compute_mia_score_from_signals(target_model_causal_logprobs: RaggedArraySignal) -> MIAScore:  # pylint: disable=arguments-differ
        r"""Compute the MIA score from precomputed causal log-probabilities.

        The score is calculated as :math:`-\exp(-\text{mean}(\log P))`.

        Parameters
        ----------
        target_model_causal_logprobs : RaggedArraySignal
            Per-token causal log-probabilities of the audited sequences, as extracted by
            :class:`~paname.signal_extraction.extractors.ActualCausalLogProbsExtractor`.
            One 1D array per sequence.

        Returns
        -------
        mia_scores : np.ndarray
            A 1D array of MIA scores (negated perplexity). Shape: `(n_samples,)`.
        """
        mean_logprobs = np.array([logprobs.mean() for logprobs in target_model_causal_logprobs])
        perplexity = np.exp(-mean_logprobs)

        return -perplexity
