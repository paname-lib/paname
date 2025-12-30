# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from typing import Callable, Sequence, TypeVar

from paname.attacks.mia.abstract_mia import PairwiseComparisonMIA, ScoreBasedMIA
from paname.attacks.mia.signal_extractor import LossSignalExtractor
from paname.estimator.base import LossEstimator
from paname.io.dataset import DataloaderBuilder, MIADataset


BatchT = TypeVar("BatchT")
MIAScore = Sequence[float]


class LossMIA(ScoreBasedMIA[BatchT]):
    """Score-based MIA using loss values.

    Computes MIA scores independently for each batch using the model's loss.
    Higher loss typically indicates non-membership.
    """

    def __init__(self, estimator: LossEstimator):
        super().__init__(estimator)

    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        """Compute loss-based MIA scores for a batch."""
        return self._estimator.get_loss(batch)


class NeighborhoodLossMIA(PairwiseComparisonMIA[BatchT]):
    """Perturbation-based MIA using neighborhood loss comparison.

    Computes MIA scores by comparing loss on original samples with loss on
    perturbed/neighbor samples. Uses the pairwise comparison framework.
    """

    def __init__(self, estimator: LossEstimator, neighbor_fn: Callable[[dict], dict]):
        """Initialize NeighborhoodLossMIA.

        Args:
            estimator: Loss estimator for computing losses
            neighbor_fn: Function that maps a sample dict to its neighbor/perturbed version
        """
        signal_extractor = LossSignalExtractor(estimator)
        super().__init__(
            signal_extractor=signal_extractor,
            alternative_signal_extractor=None,  # Use same extractor
            alternative_dataset_fn=neighbor_fn,
        )

    def compute_pairwise_score(self, original_signal: float, alternative_signal: float) -> float:
        """Compute MIA score as difference between original and neighbor loss.

        Args:
            original_signal: Loss on original sample
            alternative_signal: Loss on neighbor sample

        Returns:
            MIA score (higher = more likely member)
        """
        return original_signal - alternative_signal


class ReferenceLossMIA(PairwiseComparisonMIA[BatchT]):
    """Reference-based MIA comparing target model vs reference model.

    Computes MIA scores by comparing loss on target model with loss on a
    reference model. This is the pattern used by RMIA and similar attacks.
    """

    def __init__(self, target_estimator: LossEstimator, reference_estimator: LossEstimator):
        """Initialize ReferenceLossMIA.

        Args:
            target_estimator: Loss estimator for target model
            reference_estimator: Loss estimator for reference model
        """
        target_extractor = LossSignalExtractor(target_estimator)
        reference_extractor = LossSignalExtractor(reference_estimator)
        super().__init__(
            signal_extractor=target_extractor,
            alternative_signal_extractor=reference_extractor,
            alternative_dataset_fn=None,  # Use same dataset
        )

    def compute_pairwise_score(self, original_signal: float, alternative_signal: float) -> float:
        """Compute MIA score as difference between target and reference loss.

        Args:
            original_signal: Loss on target model
            alternative_signal: Loss on reference model

        Returns:
            MIA score (higher = more likely member)
        """
        return alternative_signal - original_signal  # Reference - Target
