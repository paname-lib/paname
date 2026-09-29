# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

from typing import TypeVar

import numpy as np

from paname.extraction_techniques.mia.base import AbstractMIA
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extraction.extractors import ActualCausalLogProbsExtractor
from paname.signal_extraction.model_wrappers.base import (
    ActualCausalLogProbsWrapper,
    RaggedArraySignalBatch,
)
from paname.signal_extraction.signal_spec import SignalSpec

BatchT = TypeVar("BatchT")
MIAScore = np.ndarray


class PerplexityMIA(AbstractMIA[ActualCausalLogProbsWrapper, BatchT]):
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
        A more robust LLM attack that looks at the "tail" tokens rather than the mean.
    """

    requires_fitting: bool = False

    signal_requirements = {"causal_logprobs": SignalSpec(ActualCausalLogProbsExtractor())}

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        """
        No-op for PerplexityMIA as it is a reference-free attack.
        """
        ...

    @staticmethod
    def compute_mia_score_from_signals(causal_logprobs: RaggedArraySignalBatch) -> MIAScore:
        r"""Compute the MIA score from precomputed causal log-probabilities.

        The score is calculated as :math:`-\exp(-\text{mean}(\log P))`.

        Parameters
        ----------
        causal_logprobs : RaggedArraySignalBatch
            Per-token causal log-probabilities of the audited sequences, as extracted by
            :class:`~paname.signal_extraction.extractors.ActualCausalLogProbsExtractor`.
            One 1D array per sequence.

        Returns
        -------
        mia_scores : np.ndarray
            A 1D array of MIA scores (negated perplexity). Shape: ``(n_samples,)``.
        """

        mean_logprobs = np.array([logprobs.mean() for logprobs in causal_logprobs])
        perplexity = np.exp(-mean_logprobs)

        return -perplexity

    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        r"""
        Compute the negative perplexity for a batch of sequences.

        The score is calculated as :math:`-\exp(-\text{mean}(\log P))`.

        Parameters
        ----------
        batch : BatchT
            The batch of sequences to evaluate.

        Returns
        -------
        mia_scores : np.ndarray
            A 1D array where higher values (closer to 0) indicate higher
            membership probability. Shape: ``(n_samples,)``.
        """
        extractor = self.signal_requirements["causal_logprobs"].extractor
        causal_logprobs = extractor.extract(self._model_wrapper, batch)
        return self.compute_mia_score_from_signals(causal_logprobs)
