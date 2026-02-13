# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import logging
from typing import TypeVar

import numpy as np

from paname.attacks.mia.abstract_mia import AbstractMIA, MIAScore
from paname.attacks.mia.utils.abstract_shadow_model_pool import AbstractShadowModelPool
from paname.attacks.mia.utils.local_model_shadow_model_pool import LocalModelShadowModelPool
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extractor.base import LabelExtractor, LogitsEstimator


logger = logging.getLogger(name="paname")

BatchT = TypeVar("BatchT")


def softmax(logits: np.ndarray) -> np.ndarray:
    """Stable softmax."""
    shift = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shift)
    return exps / np.sum(exps, axis=1, keepdims=True)


def get_confidences(logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """
    Convert logits to probabilities of the true class (Confidences).
    """
    probs = softmax(logits)
    n = probs.shape[0]
    return probs[np.arange(n), labels.astype(int)]


def compute_expected_prob(probs: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """Computes E[P(y|x)] over the shadow models."""
    if mask is None:
        return np.mean(probs, axis=0)

    count = np.sum(mask, axis=0)
    safe_count = np.maximum(count, 1)
    # Sum probabilities where mask is 1, divide by count
    return np.sum(probs * mask, axis=0) / safe_count


class RMIA(AbstractMIA[BatchT]):
    """ """

    def __init__(self, estimator: LogitsEstimator, shadow_model_pool: AbstractShadowModelPool, online: bool = False):

        super().__init__(estimator)
        self.shadow_model_pool = shadow_model_pool
        self.online = online

        # Assess Model signal access compatibility
        if not isinstance(estimator, LabelExtractor):
            raise TypeError("RMIA requires an estimator that implements LabelExtractor (.get_labels()).")

        # If a LocalShadowModelPool : already fitted by user (INTERMEDIATE use-case).
        # if isinstance(self.shadow_model_pool, LocalModelShadowModelPool):
        #    self.is_fitted = True
        self.is_fitted = False

        # Parameters
        self.gamma = 1
        self.alpha = 1

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        """Would fit be creating a ShadowModelPool to use Offline ?"""
        if self.is_fitted:
            return
        else:
            if isinstance(self.shadow_model_pool, LocalModelShadowModelPool):
                if not len(mia_dataset) == self.shadow_model_pool.population_dataset_size:
                    raise ValueError(
                        "ShadowModelPool is already fitted but number of samples of shadow pop dataset"
                        "do not correspond to length of proposed mia_dataset. They probably aren't the"
                        "same dataset. Expected"
                        f"{self.shadow_model_pool.population_dataset_size} got {len(mia_dataset)}"
                    )
                else:

                    # Get signals
                    n_shadow = self.shadow_model_pool.n_shadow
                    target_probs, shadow_probs = self.acquire_signals(mia_dataset, dataloader_builder, n_shadow)

                    # Save the ratio_z of the pop dataset TODO (cache it / save it if too big ?)
                    pr_z_target = target_probs
                    pr_z_shadow = compute_expected_prob(shadow_probs, None)
                    ratio_z = pr_z_target / pr_z_shadow
                    self.ratio_z = ratio_z

                    self.is_fitted = True
                    print(
                        "Length of shadow model pop dataset matches length of current mia_dataset. We may assume "
                        "this is the same dataset."
                    )

            else:

                raise ValueError(
                    "Only handles LocalModelShadowModelPool for now."
                    "Please implement TrainableShadowModelPool for in-MIA shadow model training"
                )

    def acquire_signals(self, mia_dataset, dataloader_builder, n_shadow):
        """Get both target & shadow signals (proba) on the dataset"""

        # Compute signals with shadow models
        shadow_logits = self.shadow_model_pool.get_signals(mia_dataset, dataloader_builder, "Logits")

        # Target Model Signals & True labels Aquisition
        dataloader = dataloader_builder(mia_dataset)
        target_logits_list = []
        labels = []
        for batch in dataloader:
            target_logits_list.append(self._estimator.get_logits(batch))  # Signals
            labels.append(np.asarray(self._estimator.get_labels(batch), dtype=int))  # True labels
        target_logits = np.concatenate(target_logits_list)
        labels = np.concatenate(labels)

        # Signal transform
        # Shape: (n_shadow, n_samples)
        shadow_probs = np.stack([get_confidences(shadow_logits[i], labels) for i in range(n_shadow)])
        # Shape: (n_samples,)
        target_probs = get_confidences(target_logits, labels)

        return target_probs, shadow_probs

    def compute_mia_score(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> MIAScore:

        # parameters
        n_shadow = self.shadow_model_pool.n_shadow
        n_samples = len(mia_dataset)
        # membership_mask = self.shadow_model_pool.resampling_details.membership_masks_array

        # Defensive check
        # TODO only checking size is too lightweight
        same_mia_dataset = self.shadow_model_pool.population_dataset_size == n_samples

        ## ------ Perform model signal aquisition -----

        target_probs, shadow_probs = self.acquire_signals(mia_dataset, dataloader_builder, n_shadow)

        ## ------ Calibrate the attack internal logic using shadow model signals -----

        if self.online and same_mia_dataset:

            # Z on whole dataset
            # pr_z_target = target_probs
            pr_z_shadow = compute_expected_prob(shadow_probs, None)
            ratio_z = target_probs / pr_z_shadow

            # Additional check it is the same dataset #TODO set it before ?
            if abs(ratio_z.mean() - self.ratio_z.mean() > 1e-4):
                raise NotImplementedError(
                    "Online mode only works with same inference dataset. But pre-computed ratio_z do not match."
                )

            # Now do as if each sample z of Z was the audit sample x (overlap here contrary to theory)
            # pr_x_target = pr_z_target
            # pr_x_shadow = pr_z_shadow
            # ratio_x = ratio_z
            score_mia = np.array([((ratio_x_sample / ratio_z) > self.gamma).mean() for ratio_x_sample in ratio_z])

        elif not self.online and not same_mia_dataset:

            # Offline case, we infer on another dataset
            pr_x_target = target_probs
            pr_x_shadow_out = compute_expected_prob(shadow_probs, None)
            pr_x_shadow = 0.5 * ((1 + self.alpha)) * pr_x_shadow_out + (1 - self.alpha)
            ratio_x = pr_x_target / pr_x_shadow

            score_mia = np.array([((ratio_x_sample / self.ratio_z) > self.gamma).mean() for ratio_x_sample in ratio_x])

        else:
            raise NotImplementedError(
                "Only handles online+samedataset (transductive case), offline+differencedataset for now."
            )

        return score_mia

    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        raise NotImplementedError("RMIA compute scores on whole dataset, not per batch.")
