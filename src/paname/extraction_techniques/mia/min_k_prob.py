# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

from collections.abc import Iterable
from typing import TypeVar

import numpy as np

from paname.extraction_techniques.mia.base import AbstractMIA
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extraction.extractors import SignalExtractor, TokenLogprobsExtractor
from paname.signal_extraction.model_wrappers.base import CausalProbsModelWrapper


BatchT = TypeVar("BatchT")
MIAScore = np.ndarray


class MinKProbMIA(AbstractMIA[CausalProbsModelWrapper, BatchT]):
    r"""
    Min-K% Prob Membership Inference Attack.

    Min-K% Prob is an efficient, reference-free MIA designed specifically for
    Causal Language Models (LLMs). It is based on the hypothesis that while a
    model might assign high probabilities to many tokens in a sequence,
    memorized training examples are uniquely characterized by having unusually
    high probabilities for their "least likely" (Min-K%) tokens.

    **Overview**

    Instead of averaging the log-likelihood of all tokens in a sequence (which
    can be noisy), Min-K% Prob selects the :math:`k\%` of tokens with the lowest
    probabilities and computes their mean. This focus on the "tail" of the
    distribution makes the attack more robust to naturally high-probability
    sequences (e.g., common phrases) that weren't necessarily in the training set.

    .. note::
        **Reference:**
        Shi, W., et. al. (2023).
        *Detecting Pretraining Data from Large Language Models*.
        `arXiv:2310.16789 <https://arxiv.org/abs/2310.16789>`_

    **Mathematical Principle**

    Given a sequence of tokens :math:`x = (x_1, \dots, x_n)`, let :math:`p_i = P(x_i | x_{<i})`
    be the probability assigned by the model to the i-th token.

    1.  We collect all token probabilities: :math:`\mathcal{P} = \{p_1, p_2, \dots, p_n\}`.
    2.  We identify the subset :math:`\mathcal{P}_{min-k}` containing the :math:`\lceil n \cdot \frac{k}{100} \rceil`
        elements of :math:`\mathcal{P}` with the smallest values.
    3.  The MIA score is the average of these values (typically in log-scale):

    .. math::
       S(x) = \frac{1}{|\mathcal{P}_{min-k}|} \sum_{p \in \mathcal{P}_{min-k}} \log(p)

    **Threat Model**

    +-----------------------+-------------------------------------------------------+
    | Attribute             | Description                                           |
    +=======================+=======================================================+
    | **Knowledge**         | Black-box (Token-level probabilities/logits)          |
    +-----------------------+-------------------------------------------------------+
    | **Signal**            | Causal Logits / Log-probabilities                     |
    +-----------------------+-------------------------------------------------------+
    | **Computation**       | Low (Single forward pass + sorting)                   |
    +-----------------------+-------------------------------------------------------+
    | **Data Requirements** | None (Reference-free)                                 |
    +-----------------------+-------------------------------------------------------+

    Parameters
    ----------
    model_wrapper : CausalProbsModelWrapper
        The model wrapper capable of extracting causal (next-token) probabilities.
    k : int, default=10
        The percentage of tokens with the lowest probabilities to consider
        (e.g., ``k=10`` for the Min-10% Prob attack).

    See Also
    --------
    :class:`paname.extraction_techniques.mia.loss_mia.LossMIA`
        A simpler baseline that averages the loss over all tokens.
    """

    requires_fitting: bool = False

    def __init__(
        self,
        model_wrapper: CausalProbsModelWrapper,
        k: int = 10,
        signal_extractor: TokenLogprobsExtractor | None = None,
    ):
        super().__init__(model_wrapper)
        self.k = k
        self._signal_extractor = signal_extractor or TokenLogprobsExtractor()

    def cacheable_signals(self) -> Iterable[SignalExtractor]:
        return (self._signal_extractor,)

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        """
        No-op for MinKProbMIA as it is reference-free and requires no calibration.
        """
        pass

    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        r"""
        Compute the Min-K% Prob score for a batch of sequences.

        For each sequence in the batch, the tokens are sorted by probability,
        and the mean of the $k\%$ least likely tokens is returned.

        Parameters
        ----------
        batch : BatchT
            The batch of data to evaluate.

        Returns
        -------
        min_k_probs : np.ndarray
            A 1D array of Min-K% scores for the batch.
            Shape: ``(n_samples,)``.
        """
        causal_probs = self._signal_extractor.extract(self._model_wrapper, batch)
        for probs in causal_probs:
            probs.sort()
        # Sort ascending: least likely tokens have the most negative log-likelihood
        min_k_probs = np.zeros(len(causal_probs))
        for i, probs in enumerate(causal_probs):
            n_kept = max(1, int(len(probs) * self.k / 100))
            min_k_probs[i] = probs[:n_kept].mean()
        return min_k_probs
