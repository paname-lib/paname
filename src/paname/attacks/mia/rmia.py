# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import logging
from typing import TypeVar

import numpy as np

from paname.attacks.mia.abstract_likelihoodbased_mia import AbstractLikelihoodBasedMIA
from paname.attacks.mia.abstract_mia import MIAScore
from paname.attacks.mia.utils.abstract_shadow_model_pool import AbstractShadowModelPool
from paname.attacks.mia.utils.signal_utils import compute_expected_prob, get_confidences
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extractor.base import LogitsEstimator
from paname.utils import raise_if_shadow_pool_incompatible


logger = logging.getLogger(name="paname")

BatchT = TypeVar("BatchT")


class RMIA(AbstractLikelihoodBasedMIA[BatchT]):
    """
    See abstract_likelihoodbased_mia.py for details on LiRA / RMIA.

    Metadata :
    - Authors : Sajjad Zarifzadeh, Philippe Liu, Reza Shokri.
    - Year : 2023.
    - Title : Low-Cost High-Power Membership Inference Attacks
    - Acronym Attack Name : RMIA
    - Attack Name : Robust Membership Inference Attacks
    - attack internal logic : statistical test (quantile over likelihood ratio)

    Flags :
    - fit_mia : Required
    - fit_predict_mia : Supported (transductive for speedup)
    - Online mode : Supported (only with fit_predict for now)
    - Perturbations : Not Required (NOTE: see RAMIA in the future)
    - hyperparameter tuning : Not supported for now (TODO: see LeakPro as reference)

    Threat Model :
    - Computational cost : (+ user shadow model training)
        - Offline : (n_shadow + 1) inferences
        - Online : NA
    - signal : LABEL, LOGITS (=> classifiers only)
    - data : population data to calibrate on

    Miscellaneous :
        - Adapted from LeakPro
    """

    def __init__(
        self,
        estimator: LogitsEstimator,
        shadow_model_pool: AbstractShadowModelPool,
        online: bool = False,
        gamma: float = 2.0,
        offline_a: float = 0.33,
        temperature: float = 2.0,
        z_sample_fraction: float = 1.0,
        epsilon: float = 1e-6,
    ):

        super().__init__(estimator, shadow_model_pool, online)

        # Attack hyperparameters (defaults from the RMIA paper / LeakPro)
        self.gamma = gamma  # Threshold for likelihood ratio comparison
        self.offline_a = offline_a  # Linear in-approximation parameter: p_in ≈ a*p_out + (1-a)
        self.temperature = temperature  # Softmax temperature scaling
        self.z_sample_fraction = z_sample_fraction  # Fraction of z points to keep (memory vs precision)
        self.ratio_z: np.ndarray | None = None
        self.epsilon = epsilon

    def _subsample_ratio_z(self, ratio_z: np.ndarray) -> np.ndarray:
        """Subsample reference ratio_z to reduce memory of the pairwise matrix."""
        if self.z_sample_fraction >= 1.0:
            return ratio_z
        n_z = max(1, int(len(ratio_z) * self.z_sample_fraction))
        idx = np.random.choice(len(ratio_z), size=n_z, replace=False)
        return ratio_z[idx]

    def _compute_marginal(self, shadow_probs: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
        """Estimate the marginal p(x) from all shadow model /hat{/theta}_i probabilities.

        Paper : "In practice we compute Pr(x) as the empirical mean of Pr(x|/hat{θ}_i)"

        In online mode, uses all shadow models directly.
        In offline mode, estimates p(x) = 0.5 * ((1+a)*p_out + (1-a)) where
        p_out is estimated from OUT models only and a = offline_a (linear
        approximation from the RMIA paper: p_in ≈ a*p_out + (1-a)).

        NOTE: when running fit_mia, we train (or presently load pre-trained) n_shadow
        shadow models.
        In compute_mia_score (dataset pop Z =! dataset audit X):
        - offline mode : all shadow models considered as OUT since non-overlapping dataset case (mask=None)
        - online mode : leveraging membership_mask, half IN half OUT
        In fit_predict_mia (dataset pop Z = dataset audit X):
        - offline mode : half of shadow models considered as OUT since overlapping dataset case.
        - online mode : leveraging membership_mask, half IN half OUT

        handle the OUT part only.

        """
        if self.online:
            return compute_expected_prob(shadow_probs, mask)
        else:
            pr_out = compute_expected_prob(shadow_probs, mask)
            return 0.5 * ((1 + self.offline_a) * pr_out + (1 - self.offline_a))

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        """Calibrate ratio_z on the population dataset."""

        if self.is_fitted:
            return
        # No online for now as we don't handle it in compute_mia_score
        if self.online:
            raise ValueError(
                "fit_mia()/compute_mia_score() workflow is only used in offline mode for RMIA. "
                "For online mode use fit_predict_mia()"
            )

        # MIA Dataset has to be the one that was use for the ShadowModelPool if pre-fitted (intermediate)
        raise_if_shadow_pool_incompatible(self.shadow_model_pool, mia_dataset)

        # Acquire signals
        shadow_logits = self.shadow_model_pool.get_signals(mia_dataset, dataloader_builder, "Logits")
        target_logits = self._get_target_model_signals(mia_dataset, dataloader_builder, "Logits")
        labels = self._get_target_model_signals(mia_dataset, dataloader_builder, "Label")

        # Transform to confidences (probability of true class)
        shadow_probs = np.stack(
            [
                get_confidences(shadow_logits[i], labels, temperature=self.temperature)
                for i in range(self.shadow_model_pool.n_shadow)
            ]
        )
        target_probs = get_confidences(target_logits, labels, temperature=self.temperature)

        # Compute ratio_z calibration
        pr_z = self._compute_marginal(shadow_probs, mask=None)
        ratio_z = target_probs / (pr_z + self.epsilon)

        # Subsample the z if relevant (subsampled in paper)
        self.ratio_z = self._subsample_ratio_z(ratio_z)

        self.is_fitted = True

        logger.info(
            "RMIA fitted: ratio_z calibrated on population dataset "
            f"({self.shadow_model_pool.n_shadow} shadow models, {len(mia_dataset)} samples)."
        )

    def fit_predict_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> MIAScore:
        """Fit and score on the same (population) dataset (transductive case)."""

        # In fit/predict (transductive mode) we assume input mia_dataset is the one that was used to train shadow models
        raise_if_shadow_pool_incompatible(self.shadow_model_pool, mia_dataset)

        membership_mask = self.shadow_model_pool.resampling_details.membership_masks_array

        # Acquire signals
        shadow_logits = self.shadow_model_pool.get_signals(mia_dataset, dataloader_builder, "Logits")
        target_logits = self._get_target_model_signals(mia_dataset, dataloader_builder, "Logits")
        labels = self._get_target_model_signals(mia_dataset, dataloader_builder, "Label")

        # Transform to confidences (probability of true class)
        shadow_probs = np.stack(
            [
                get_confidences(shadow_logits[i], labels, temperature=self.temperature)
                for i in range(self.shadow_model_pool.n_shadow)
            ]
        )
        target_probs = get_confidences(target_logits, labels, temperature=self.temperature)

        # Use OUT-only mask for offline (we lose half of the models)
        out_mask = 1 - membership_mask if not self.online else None

        # Get pr_x, pr_x_theta, ratio_x
        pr_x = self._compute_marginal(shadow_probs, mask=out_mask)
        pr_x_theta = target_probs
        ratio_x = pr_x_theta / (pr_x + self.epsilon)

        # ratio_z, subsampled (assumption : population Z = audit X here)
        self.ratio_z = self._subsample_ratio_z(ratio_x)

        # Score all audit samples (full ratio_x) against the reference set ratio_z.
        # NOTE: the original paper requires z and x to be independent (no overlap).
        # Here, since population Z = audit X each sample compares against itself once,
        # introducing a small bias that does not affect member/non-member ranking.
        # We could remove the self-comparison if needed (not done yet).
        score_mia = np.array([(r / (self.ratio_z + self.epsilon) > self.gamma).mean() for r in ratio_x])

        self.is_fitted = True

        return score_mia

    def compute_mia_score(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> MIAScore:
        """Score an audit dataset different from the population dataset (non-transductive case).

        - Only offline mode is supported (not online).
            - All shadow models are treated as OUT (== none were trained on audit data).
        - Requires fit_mia() to have been called first.
        """

        self._raise_if_not_fitted()

        # Online case not handled for now (needs TrainableShadowModelPool)

        if self.ratio_z is None:
            raise ValueError("self.ratio_z should not be none for a fitted rmia.")

        if self.online:
            raise ValueError(
                "online=True is currently not supported in compute_mia_scores(). "
                "Please use fit_predict_mia() instead (transductive case)."
            )

        # Acquire signals
        shadow_logits = self.shadow_model_pool.get_signals(mia_dataset, dataloader_builder, "Logits")
        target_logits = self._get_target_model_signals(mia_dataset, dataloader_builder, "Logits")
        labels = self._get_target_model_signals(mia_dataset, dataloader_builder, "Label")

        # Transform to confidences (probability of true class)
        shadow_probs = np.stack(
            [
                get_confidences(shadow_logits[i], labels, temperature=self.temperature)
                for i in range(self.shadow_model_pool.n_shadow)
            ]
        )
        target_probs = get_confidences(target_logits, labels, temperature=self.temperature)

        # Compute ratio_x on audit data
        # (all shadow models assumed to be OUT in offline case => no membership mask filtering)
        pr_x = self._compute_marginal(shadow_probs, mask=None)
        ratio_x = target_probs / (pr_x + self.epsilon)

        # Score against fitted ratio_z
        score_mia = np.array([(r / (self.ratio_z + self.epsilon) > self.gamma).mean() for r in ratio_x])

        return score_mia
