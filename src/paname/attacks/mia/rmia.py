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
        self.offline_a = offline_a  # Linear in-approximation parameter: p_in ≈ a*p_out + (1-a)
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
        """Calibrate ratio_z on the population dataset."""

        # Filter use-cases
        if self.online:
            raise ValueError(
                "fit_mia()/compute_mia_score() is only used in offline mode for RMIA. For online mode use fit_predict_mia()"
            )
        if self.is_fitted:
            raise ValueError("RMIA was already fitted.")

        # MIA Dataset has to be the one that was use for the ShadowModelPool if pre-fitted (intermediate)
        self._validate_shadow_pool(mia_dataset)

        # Get signals
        shadow_probs, target_probs = self._acquire_signals(
            mia_dataset, dataloader_builder, get_confidences, temperature=self.temperature
        )

        # Compute ratio_z calibration
        pr_z = self._compute_marginal(shadow_probs, mask=None)
        ratio_z = target_probs / pr_z

        # Subsample the z if relevant (subsampled in paper)
        self.ratio_z = self._subsample_ratio_z(ratio_z)

        self.is_fitted = True

        logger.info(
            "RMIA fitted: ratio_z calibrated on population dataset "
            f"({self.shadow_model_pool.n_shadow} shadow models, {len(mia_dataset)} samples)."
        )

    def fit_predict_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> MIAScore:
        """Fit and score on the same (population) dataset (transductive case)."""

        # In fit/predict (transductice mode) we assume input mia_dataset is the one that was used to train shadow models
        self._validate_shadow_pool(mia_dataset)

        # Signal acquisition (model probability on true class)
        membership_mask = self.shadow_model_pool.resampling_details.membership_masks_array
        shadow_probs, target_probs = self._acquire_signals(
            mia_dataset, dataloader_builder, get_confidences, temperature=self.temperature
        )

        # Use OUT-only mask for offline (we loose half of the models)
        out_mask = 1 - membership_mask if not self.online else None

        # Get pr_x, pr_x_theta, ratio_x
        pr_x = self._compute_marginal(shadow_probs, mask=out_mask)
        pr_x_theta = target_probs
        ratio_x = pr_x_theta / pr_x

        # ratio_z, subsampled (assumption : population Z = audit X here)
        self.ratio_z = self._subsample_ratio_z(ratio_x)

        # Score all audit samples (full ratio_x) against the reference set ratio_z.
        # NOTE: the original paper requires z and x to be independent (no overlap).
        # Here, since population Z = audit X each sample compares against itself once,
        # introducing a small bias that does not affect member/non-member ranking.
        # We could remove the self-comparison if needed (not done yet).
        score_mia = np.array([(r / self.ratio_z > self.gamma).mean() for r in ratio_x])

        self.is_fitted = True

        return score_mia

    def compute_mia_score(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> MIAScore:
        """Score an audit dataset different from the population dataset (non-transductive case).

        - Only offline mode is supported (not online).
            - All shadow models are treated as OUT (== none were trained on audit data).
        - Requires fit_mia() to have been called first.
        """

        if not self.is_fitted or self.ratio_z is None:
            raise ValueError(
                f"Trying to infer with RMIA. Expected is_fitted=True, got is_fitted={self.is_fitted}"
                f"and self.ratio_z={self.ratio_z}"
            )

        # Online case not handled for now (needs TrainableShadowModelPool)
        if self.online:
            raise ValueError(
                "online=True is currently not supported in compute_mia_scores(). "
                "Please use fit_predict_mia() instead (transductive case)."
            )

        # Get signals and transform (proba of true class)
        shadow_probs, target_probs = self._acquire_signals(
            mia_dataset, dataloader_builder, get_confidences, temperature=self.temperature
        )

        # Compute ratio_x on audit data — (all shadow models assumed to be OUT in offline case =>  no membership mask filtering)
        pr_x = self._compute_marginal(shadow_probs, mask=None)
        ratio_x = target_probs / pr_x

        # Score against fitted ratio_z
        score_mia = np.array([(r / self.ratio_z > self.gamma).mean() for r in ratio_x])

        return score_mia
