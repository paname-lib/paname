# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Base classes for reconstruction attacks."""

from abc import ABC, abstractmethod
from typing import Generic

from paname.extraction_techniques.configurable import Configurable
from paname.io.dataset import PanameDataset
from paname.typing import BatchT, ModelWrapperT, ReconstructionScore


# TODO: we use PanameDataset but in practice, the reconstructed dataset does not need a membership column
# (assumed at 0). We could use a simpler Dataset class.
class AbstractReconstruction(Configurable, ABC, Generic[ModelWrapperT, BatchT]):
    """Reconstruction attacks aim to reconstruct data samples from a model's outputs.

    An extraction technique generates candidate samples, then scores them. Its output is evaluated by
    :class:`paname.metrics.reconstruction.ReconstructionResult` (and reported by
    :func:`paname.reporting.report.generate_reconstruction_report`), which expects:

    - **Scores**: one score per candidate, in the order of the candidates dataset. A higher score means that the
      technique is more confident that the candidate is a reconstruction of a training sample. The scale does not
      matter (scores are min-max normalized by the evaluation). A score of ``-inf`` means that the technique filtered
      out the candidate (it is then ignored by all metrics); other scores must be finite (no ``nan`` nor ``+inf``).
    - **Auxiliary knowledge** ``k``: if the technique is conditioned on auxiliary knowledge (e.g. a text prefix or a
      prompt), each candidate should carry the auxiliary knowledge that produced it in a ``k`` column (e.g. the
      prefix itself, or its id; values are compared as strings). The evaluation is then targeted: a candidate is
      only compared to the target samples consistent with its ``k``, which the user provides in the target dataset
      with the same column. Without a ``k`` column, the technique is evaluated as untargeted.
    - **Membership**: the ``membership`` column of the candidates dataset is only required by ``PanameDataset``; it is
      set to 0 by convention and not used by the evaluation.

    Parameters
    ----------
    model_wrapper : ModelWrapperT
        The target model or model wrapper which conformity we want to assess.
    """

    def __init__(self, model_wrapper: ModelWrapperT):
        self._model_wrapper = model_wrapper

    def reconstruct(self, **kwargs) -> tuple[PanameDataset, ReconstructionScore]:
        """Reconstruct training samples and score them.

        This is the main entry point for extraction techniques based on reconstruction. It returns both the
        reconstructed dataset and the associated scores, which can be evaluated with
        :class:`paname.metrics.reconstruction.ReconstructionResult`.

        We posit that reconstruction techniques can be decomposed into two main steps, implemented by subclasses:

        1. Candidate generation (``_generate_candidate``): generating candidate samples that are likely to be
           close to the training data.
        2. Candidate scoring (``_score_candidates``): assigning a score to each candidate sample that reflects
           its likelihood of being a member of the training set.

        Parameters
        ----------
        **kwargs
            Implementation-specific arguments (e.g. known prior, number of generations).
            Refer to the subclass documentation for concrete parameters.

        Returns
        -------
        dataset : PanameDataset
            The reconstructed samples, membership set to 0 by convention, with a ``k`` column if the technique is
            conditioned on auxiliary knowledge.
        scores : ReconstructionScore
            The scores associated with each reconstructed sample (``-inf`` for filtered out candidates).
        """
        candidates = self._generate_candidate(**kwargs)
        scores = self._score_candidates(candidates)
        return candidates, scores

    @abstractmethod
    def _generate_candidate(self, **kwargs) -> PanameDataset:
        """Generate candidate reconstructed samples.

        Parameters
        ----------
        **kwargs
            Implementation-specific arguments.
            Refer to the subclass documentation for concrete parameters.

        Returns
        -------
        candidates : PanameDataset
            The generated candidate samples, membership set to 0 by convention. If the generation is
            conditioned on auxiliary knowledge, a ``k`` column holds the auxiliary knowledge that produced each
            candidate.
        """
        ...

    @abstractmethod
    def _score_candidates(self, dataset: PanameDataset) -> ReconstructionScore:
        """Score the reconstructed samples according to their likelihood of being a member of the training set.
        Practically, this is often implemented as an MIA on the candidate samples.

        Parameters
        ----------
        dataset : PanameDataset
            The candidate samples to score.

        Returns
        -------
        scores : ReconstructionScore
            One score per candidate sample, in the order of ``dataset``: a higher score means a higher confidence
            that the candidate is a reconstruction of a training sample, ``-inf`` means that the candidate is
            filtered out. Other scores must be finite.
        """
        ...
