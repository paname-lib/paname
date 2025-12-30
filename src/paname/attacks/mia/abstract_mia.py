# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import itertools
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from typing import Any, Generic, TypeVar

from paname.io.dataset import DataloaderBuilder, MIADataset


MIAScore = Sequence[float]
BatchT = TypeVar("BatchT")


class AbstractMIA(ABC, Generic[BatchT]):
    """Base class for all Membership Inference Attacks.

    MIAs can optionally implement fit_mia() for training/calibration phases.
    The default signature compute_mia_score() accepts a dataloader (covers most cases).
    """

    def __init__(self, estimator: Any):
        self._estimator = estimator

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        """Optional training/fitting phase for the MIA.

        Override this method if your MIA requires training (e.g., RMIA).
        Default implementation is a no-op.

        Args:
            mia_dataset: Dataset to train on
            dataloader_builder: Function to build dataloaders from datasets
        """
        pass

    @abstractmethod
    def compute_mia_score(self, dataloader: Iterable[BatchT]) -> MIAScore:
        """Compute MIA scores from a dataloader.

        This is the default signature that covers most MIA use cases.

        Args:
            dataloader: Iterable of batches to compute scores for

        Returns:
            Sequence of MIA scores, one per sample
        """
        raise NotImplementedError

    def compute_mia_score_from_dataset(
        self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]
    ) -> MIAScore:
        """Compute MIA scores from a dataset and dataloader builder.

        This is a convenience method for perturbation-based MIAs that need
        dataset access. Default implementation builds a dataloader and delegates
        to compute_mia_score().

        Args:
            mia_dataset: Dataset to compute scores for
            dataloader_builder: Function to build dataloaders from datasets

        Returns:
            Sequence of MIA scores, one per sample
        """
        dataloader = dataloader_builder(mia_dataset)
        return self.compute_mia_score(dataloader)


class ScoreBasedMIA(AbstractMIA[BatchT]):
    """MIA that computes scores independently per batch.

    This is suitable for attacks that can process each batch independently
    without needing access to the full dataset or perturbations.

    Examples: LossMIA, RMIA (after fitting)
    """

    @abstractmethod
    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        """Compute MIA scores for a single batch.

        Args:
            batch: A single batch of data

        Returns:
            Sequence of MIA scores for samples in the batch
        """
        raise NotImplementedError

    def compute_mia_score(self, dataloader: Iterable[BatchT]) -> MIAScore:
        """Compute MIA scores by iterating over batches.

        Default implementation that processes each batch independently.

        Args:
            dataloader: Iterable of batches to compute scores for

        Returns:
            Sequence of MIA scores, one per sample
        """
        # Compute mia score for each batch separately
        all_batch_mia_score: list[MIAScore] = []
        for batch in dataloader:
            all_batch_mia_score.append(self.compute_batch_mia_score(batch))

        # Return concatenation
        return list(itertools.chain.from_iterable(all_batch_mia_score))


class PerturbationBasedMIA(AbstractMIA[BatchT]):
    """MIA that requires full dataset access for perturbations or comparisons.

    This is suitable for attacks that need to perturb samples, compare with
    neighbors, or perform dataset-level operations.

    Examples: NeighborhoodLossMIA
    """

    @abstractmethod
    def compute_mia_score_from_dataset(
        self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]
    ) -> MIAScore:
        """Compute MIA scores with full dataset access.

        Must be implemented to handle dataset-level operations like perturbations.

        Args:
            mia_dataset: Full dataset to compute scores for
            dataloader_builder: Function to build dataloaders from datasets

        Returns:
            Sequence of MIA scores, one per sample
        """
        raise NotImplementedError

    def compute_mia_score(self, dataloader: Iterable[BatchT]) -> MIAScore:
        """Compute MIA scores from a dataloader.

        For perturbation-based MIAs, this method cannot be used directly since
        we need dataset access. Users should call compute_mia_score_from_dataset() instead.

        Args:
            dataloader: Iterable of batches

        Raises:
            NotImplementedError: Always, since perturbation-based MIAs need dataset access
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} requires dataset access for perturbations. "
            "Use compute_mia_score_from_dataset() instead."
        )


class PairwiseComparisonMIA(PerturbationBasedMIA[BatchT]):
    """Base class for MIAs that compare original vs alternative samples.

    This class supports two common patterns:
    1. **Perturbation-based**: Generate neighbors/perturbations from original dataset
       (e.g., NeighborhoodLossMIA)
    2. **Reference-based**: Use reference model on same data
       (e.g., RMIA comparing target vs reference model)

    Both patterns follow the same pairwise comparison structure.
    """

    def __init__(
        self,
        signal_extractor: Any,
        alternative_signal_extractor: Any | None = None,
        alternative_dataset_fn: Any | None = None,
    ):
        """Initialize pairwise comparison MIA.

        Args:
            signal_extractor: Extractor for original samples
            alternative_signal_extractor: Extractor for alternative samples.
                If None, uses same extractor (perturbation case).
            alternative_dataset_fn: Function to generate alternative dataset.
                For perturbation: sample -> perturbed sample
                For reference: None (uses same dataset)
        """
        # Store estimator for base class (use first signal extractor's estimator)
        super().__init__(signal_extractor._estimator)
        self._signal_extractor = signal_extractor
        self._alternative_signal_extractor = alternative_signal_extractor or signal_extractor
        self._alternative_dataset_fn = alternative_dataset_fn

    @abstractmethod
    def compute_pairwise_score(self, original_signal: Any, alternative_signal: Any) -> float:
        """Compute MIA score from original and alternative signals.

        Args:
            original_signal: Signal from original sample
            alternative_signal: Signal from alternative sample (neighbor or reference)

        Returns:
            MIA score for this sample
        """
        raise NotImplementedError

    def compute_mia_score_from_dataset(
        self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]
    ) -> MIAScore:
        """Compute MIA scores by pairwise comparison.

        Generic implementation that works for both perturbation and reference-based attacks.

        Args:
            mia_dataset: Original dataset
            dataloader_builder: Function to build dataloaders

        Returns:
            MIA scores as pairwise comparisons
        """
        # Build original dataloader
        original_dataloader = dataloader_builder(mia_dataset)

        # Build alternative dataloader
        if self._alternative_dataset_fn is not None:
            # Perturbation case: apply function to generate neighbors
            alternative_dataset = MIADataset(
                mia_dataset.huggingface_dataset.map(self._alternative_dataset_fn, batched=False)
            )
        else:
            # Reference case: use same dataset
            alternative_dataset = mia_dataset

        # Validate datasets have same length
        assert len(mia_dataset) == len(alternative_dataset), (
            f"Original and alternative datasets must have same length. "
            f"Got {len(mia_dataset)} vs {len(alternative_dataset)}"
        )

        alternative_dataloader = dataloader_builder(alternative_dataset)

        # Compute pairwise scores
        mia_scores = []
        for original_batch, alternative_batch in zip(original_dataloader, alternative_dataloader):
            original_signals = self._signal_extractor.extract(original_batch)
            alternative_signals = self._alternative_signal_extractor.extract(alternative_batch)

            for orig_signal, alt_signal in zip(original_signals, alternative_signals):
                mia_scores.append(self.compute_pairwise_score(orig_signal, alt_signal))

        return mia_scores
