# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

""" "Base classes for reconstruction attacks."""

from abc import ABC, abstractmethod
from typing import Any, Generic, TypeVar

import numpy as np

from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extraction.model_wrappers.base import AbstractModelWrapper


ReconstructionScore = np.ndarray
BatchT = TypeVar("BatchT")


class AbstractReconstruction(ABC, Generic[BatchT]):
    """Reconstruction attacks aim to reconstruct data samples from a model's outputs.



    # TODO: we use MIADataset but in practice, it does not need to contain a membership column,
    # and the reconstructed dataset does not need to contain a membership column (assumed at 0).
    # We could use a simpler Dataset class.

    Parameters
    ----------
    model_wrapper : AbstractModelWrapper
        The target model or model wrapper which conformity we want to assess.
    """

    def __init__(self, model_wrapper: AbstractModelWrapper):
        self._model_wrapper = model_wrapper

    def reconstruct(self, **kwargs) -> tuple[MIADataset, DataloaderBuilder, ReconstructionScore]:
        """Reconstruct training samples and score them.

        This is the main entry point for reconstruction attacks. Subclasses
        must implement this method to return both the reconstructed dataset
        and their associated scores.

        We posit that reconstruction attacks can be decomposed into two main steps:
            1. Candidate generation: generating candidate samples that are likely to be close to the training data.
            2. Candidate scoring: assigning a score to each candidate sample that reflects its likelihood of
           being a member of the training set.

        Parameters
        ----------
        **kwargs
            Implementation-specific arguments (e.g. known prior, number of generations).
            Refer to the subclass documentation for concrete parameters.

        Returns
        -------
        dataset : MIADataset
            The reconstructed samples, membership set to 0 by convention.
        loader : DataloaderBuilder
            The data loader for the reconstructed samples.
        scores : ReconstructionScore
            The scores associated with each reconstructed sample.
        """
        candidates, loader = self._generate_candidate(**kwargs)
        scores = self._score_candidates(candidates, loader)
        return candidates, loader, scores

    @abstractmethod
    def _generate_candidate(self, **kwargs: Any) -> tuple[MIADataset, DataloaderBuilder]:
        """Generate candidate reconstructed samples.

        Parameters:
        ----------
        **kwargs
            Implementation-specific arguments.
            Refer to the subclass documentation for concrete parameters.

        Returns
        -------
        candidates : MIADataset
            The generated candidate samples, membership set to 0 by convention.
        loader : DataloaderBuilder
            The data loader for the candidate samples.
        """
        ...

    @abstractmethod
    def _score_candidates(self, dataset: MIADataset, loader: DataloaderBuilder) -> ReconstructionScore:
        """Score the reconstructed samples according to their likelihood of being a member of the training set.
        Practically, this is often implemented as an MIA on the candidate samples.
        By default, this method returns a dummy score of 1 for all samples,
        which corresponds to a reconstruction attack that considers all reconstructed
        samples as equally likely to be members of the training set.

        Parameters
        ----------
        dataset : MIADataset
            The candidate samples to score.
        loader : DatasetLoader
            The data loader for the candidate samples.
        Returns
        -------
        scores : ReconstructionScore
            The scores associated with each candidate sample.
        """
        return np.ones(len(dataset))
