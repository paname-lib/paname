# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from typing import Any, Generic, TypeVar

import numpy as np

from paname.attacks.mia.abstract_mia import AbstractMIA, MIAScore
from paname.attacks.mia.shadow_training import ReferenceManager
from paname.estimator.base import BatchT
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signals import LossSignal, SignalExtractor


ReferenceModelT = TypeVar("ReferenceModelT")


class RMIA(AbstractMIA[BatchT, float], Generic[BatchT, ReferenceModelT]):
    """
    Reference Model Inference Attack (RMIA).

    Computes a score based on the likelihood ratio between the target model and reference models.
    Score(x) = P(x|Target) / P(x|References)

    Assuming the signal is Negative Log Likelihood (Loss):
    P(x) = exp(-Loss(x))
    Score(x) = exp(-Loss_target) / exp(-Loss_ref_mean)
             = exp(Loss_ref_mean - Loss_target)

    (Note: taking log of the score gives Loss_ref_mean - Loss_target, which is also a valid monotonic score)
    """

    def __init__(
        self,
        estimator: Any,
        reference_manager: ReferenceManager[ReferenceModelT],
        n_reference_models: int = 1,
        signal_extractor: SignalExtractor | None = None,
    ) -> None:
        super().__init__(estimator)
        self.reference_manager = reference_manager
        self.n_reference_models = n_reference_models
        self.signal_extractor = signal_extractor or LossSignal()

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        # RMIA is an inference-time attack, fitting might just prepare models if needed
        # But typically models are pre-trained or trained via shadow training logic
        # Here we just ensure we can get the models.
        # "Fitting" could interpret "learning the reference distribution" but we do that at compute time or cache it.
        # For efficiency, we could pre-compute reference signals here if the dataset was fixed,
        # but MIA scores are computed on specific datasets passed to `compute_mia_score`.
        pass

    def compute_mia_score(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> MIAScore:
        dataloader = dataloader_builder(mia_dataset)

        # 1. Compute Target Signals (Losses)
        target_signals = self.compute_signal(dataloader, self.signal_extractor, estimator=self.estimator)

        # 2. Compute Reference Signals
        # Get reference models
        # Note: We pass the dataset, but for StaticReferenceManager it's ignored.
        # For ShadowTraining, it would train new models on this dataset which might be wrong for RMIA
        # if this dataset is the *target* dataset (which includes the target sample).
        # RMIA usually assumes reference models trained on "population" data disjoint from target/test.
        # IF reference_manager is Static, it's fine.
        # IF reference_manager is ShadowTraining, we must be careful:
        # If we pass `mia_dataset` (which contains x we want to score), and we train on it,
        # then reference models will have x in training, so they will have low loss on x.
        # Then Ratio = Low / Low ~ 1. Distinguishability lost.
        # So RMIA with ShadowTraining requires a separate "population" dataset.
        # ALLOWING that: `fit_mia` could have taken a population dataset.
        # But here `compute_mia_score` takes `mia_dataset` which is the points to score.
        # We'll assume the `reference_manager` is configured to do the right thing
        # (e.g. it was initialized with a factory that loads pre-trained models,
        # or `run` ignores the dataset argument for static models).

        reference_results = self.reference_manager.run(mia_dataset, self.n_reference_models)

        if not reference_results:
            raise ValueError("No reference models available for RMIA.")

        # Compute signals for each reference model
        all_ref_signals = []
        for res in reference_results:
            signals = self.compute_signal(dataloader, self.signal_extractor, estimator=res.model)
            all_ref_signals.append(signals)

        # 3. Aggregate Reference Signals
        # Shape: (n_models, n_samples)
        all_ref_signals_np = np.array(all_ref_signals)

        # We want P(x|References). One way is arithmetic mean of likelihoods, or geometric mean (mean of log-likelihoods).
        # Usually: Likelihood ratio test uses geometric mean of probabilities (average log-likelihood) or similar.
        # Let's use average loss (equivalent to geometric mean of probabilities).
        # Mean Loss_ref
        mean_ref_loss = np.mean(all_ref_signals_np, axis=0)

        # 4. Compute Score
        # Log Ratio = Loss_ref - Loss_target
        # Higher is more likely member (Target loss < Ref loss)
        scores = mean_ref_loss - np.array(target_signals)

        return scores.tolist()
