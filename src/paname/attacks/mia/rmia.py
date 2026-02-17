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


logger = logging.getLogger(name="paname")

BatchT = TypeVar("BatchT")


class RMIA(AbstractLikelihoodBasedMIA[BatchT]):
    """ """

    def __init__(
        self,
        estimator: LogitsEstimator,
        shadow_model_pool: AbstractShadowModelPool,
        online: bool = False,
        gamma: float = 2.0,
        offline_a: float = 0.33,
        temperature: float = 2.0,
        z_sample_fraction: float = 1.0,
    ):

        super().__init__(estimator, shadow_model_pool, online)

        # Attack hyperparameters (defaults from the RMIA paper / LeakPro)
        self.gamma = gamma  # Threshold for likelihood ratio comparison
        self.offline_a = offline_a  # Linear approx parameter: p_in ≈ a*p_out + (1-a)
        self.temperature = temperature  # Softmax temperature scaling
        self.z_sample_fraction = z_sample_fraction  # Fraction of z points to keep (memory vs precision)
        self.ratio_z: np.ndarray | None = None

    def _subsample_ratio_z(self, ratio_z: np.ndarray) -> np.ndarray:
        """Subsample reference ratio_z to reduce memory of the pairwise matrix."""
        if self.z_sample_fraction >= 1.0:
            return ratio_z
        n_z = max(1, int(len(ratio_z) * self.z_sample_fraction))
        idx = np.random.choice(len(ratio_z), size=n_z, replace=False)
        return ratio_z[idx]

    def _compute_marginal(self, shadow_probs: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
        """Estimate the marginal p(x) from shadow model probabilities.

        In online mode, uses all shadow models directly.
        In offline mode, estimates p(x) = 0.5 * ((1+a)*p_out + (1-a)) where
        p_out is estimated from OUT models only and a = offline_a (linear
        approximation from the RMIA paper: p_in ≈ a*p_out + (1-a)).
        """
        if self.online:
            return compute_expected_prob(shadow_probs, mask)
        else:
            pr_out = compute_expected_prob(shadow_probs, mask)
            return 0.5 * ((1 + self.offline_a) * pr_out + (1 - self.offline_a))

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        """Calibrate ratio_z on the population dataset.

        For non-transductive scoring via compute_mia_score.
        For transductive scoring, use fit_predict_mia instead.
        """
        if self.is_fitted:
            return

        self._validate_shadow_pool(mia_dataset)

        shadow_probs, target_probs = self._acquire_signals(
            mia_dataset, dataloader_builder, get_confidences, temperature=self.temperature
        )

        # Compute ratio_z calibration
        # fit_mia is for the non-transductive (offline) workflow, so use offline marginal
        pr_z = self._compute_marginal(shadow_probs, mask=None)
        ratio_x = target_probs / pr_z
        self.ratio_z = self._subsample_ratio_z(ratio_x)

        self.is_fitted = True
        logger.info(
            "RMIA fitted: ratio_z calibrated on population dataset "
            f"({self.shadow_model_pool.n_shadow} shadow models, {len(mia_dataset)} samples)."
        )

    def fit_predict_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> MIAScore:
        """Transductive MIA: fit and score on the same (population) dataset.

        Single-pass signal acquisition. Each sample is treated as both
        calibration reference (z) and audit target (x).
        Supports both online and offline modes.
        """
        self._validate_shadow_pool(mia_dataset)

        membership_mask = self.shadow_model_pool.resampling_details.membership_masks_array
        shadow_probs, target_probs = self._acquire_signals(
            mia_dataset, dataloader_builder, get_confidences, temperature=self.temperature
        )

        # Compute ratio_z — use OUT-only mask for offline, all models for online
        out_mask = 1 - membership_mask if not self.online else None
        pr_z = self._compute_marginal(shadow_probs, mask=out_mask)
        ratio_x = target_probs / pr_z
        self.ratio_z = self._subsample_ratio_z(ratio_x)

        # Score all audit samples (full ratio_x) against the reference set ratio_z.
        # ratio_x[:, None] / ratio_z[None, :] → (n_samples, n_z) pairwise ratios
        # NOTE: the original paper (arXiv:2312.03262) requires z and x to be independent (no overlap).
        # Here each sample compares against itself (self-ratio = 1), introducing a symmetric bias of ~1/N
        # that does not affect member/non-member ranking. For strict compliance, exclude the diagonal:
        #   np.fill_diagonal(pairwise, 0); score = (pairwise > gamma).sum(axis=1) / (N - 1)
        score_mia = (ratio_x[:, None] / self.ratio_z[None, :] > self.gamma).mean(axis=1)

        self.is_fitted = True
        return score_mia

    def compute_mia_score(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> MIAScore:
        """Non-transductive MIA: score an audit dataset different from the population.

        All shadow models are treated as OUT. Uses ratio_z from fit_mia as
        calibration reference. Only offline mode is supported.
        For transductive scoring, use fit_predict_mia instead.
        """
        if self.online:
            raise ValueError("Online mode requires transductive settings. Use fit_predict_mia() instead.")
        if not self.is_fitted or self.ratio_z is None:
            raise ValueError(
                "RMIA must be fitted before compute_mia_score(). "
                "Call fit_mia() for non-transductive mode, or fit_predict_mia() for transductive mode."
            )

        shadow_probs, target_probs = self._acquire_signals(
            mia_dataset, dataloader_builder, get_confidences, temperature=self.temperature
        )

        # Compute ratio_x on audit data — all shadow models are OUT (non-transductive)
        pr_x = self._compute_marginal(shadow_probs, mask=None)
        ratio_x = target_probs / pr_x

        # Score against fitted ratio_z
        # ratio_x[:, None] / ratio_z[None, :] → (n_audit, n_z) pairwise ratios
        score_mia = (ratio_x[:, None] / self.ratio_z[None, :] > self.gamma).mean(axis=1)

        return score_mia

    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        raise NotImplementedError("RMIA compute scores on whole dataset, not per batch.")
