# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import logging
from typing import TypeVar

from scipy.stats import norm

from paname.attacks.mia.abstract_likelihoodbased_mia import AbstractLikelihoodBasedMIA
from paname.attacks.mia.abstract_mia import MIAScore
from paname.attacks.mia.utils.abstract_shadow_model_pool import AbstractShadowModelPool
from paname.attacks.mia.utils.local_model_shadow_model_pool import LocalModelShadowModelPool
from paname.attacks.mia.utils.signal_utils import estimate_gaussian_shadow_distribution, rescale_logits
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extractor.base import LogitsEstimator


logger = logging.getLogger(name="paname")

BatchT = TypeVar("BatchT")


class LiraMIA(AbstractLikelihoodBasedMIA[BatchT]):
    """
    See abstract_likelihoodbased_mia.py for details on LiRA / RMIA.

    Metadata :
    - Authors : Carlini et al.
    - Year : 2022.
    - Title : Membership Inference Attacks From First Principles
    - Acronym Attack Name : LiRA
    - Attack Name : Offline Likelihood Ratio Attack
    - attack internal logic : statistical test (likelihood ratio, Z-test)

    Flags :
    - fit_mia : Required
    - fit_predict_mia : Supported (transductive for speedup)
    - Online mode : Supported (only with fit_predict for now)
    - Perturbations : Not Required
    - hyperparameter tuning : Not required (for now)

    Threat Model :
    - Computational cost :
        - Offline : n_shadow + 1 inference / sample
        - Online : NA
    - signal : LABEL, LOGITS (=> classifiers only)
    - data : population data to calibrate on

    Miscellaneous :
        - Adapted from LeakPro
    """

    def __init__(self, estimator: LogitsEstimator, shadow_model_pool: AbstractShadowModelPool, online: bool = False):
        super().__init__(estimator, shadow_model_pool, online)

        # For now consider LiRA fitted provided ShadowModelPool is of type LocalModelShadowModelPool
        if isinstance(self.shadow_model_pool, LocalModelShadowModelPool):
            self.is_fitted = True

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        """Raises because LocalModelShadowModelPool is pre-fitted (Intermediate integration).
        In the future handle TrainableShadowModelPool (Full) for in-paname shadow model training."""

        if isinstance(self.shadow_model_pool, LocalModelShadowModelPool):
            raise ValueError(
                "Cannot fit in paname a user already trained ShadowModelPool. ShadowModelPool was fitted outside paname, and can be used as such."
            )
        else:
            raise ValueError(f"Fitting MIA is not handled yet for {LocalModelShadowModelPool.__class__}")

    def compute_mia_score(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> MIAScore:
        """Score an audit dataset different from the population dataset (non-transductive case).

        - Only offline mode is supported (not online).
            - All shadow models are treated as OUT (== none were trained on audit data).
        - Requires fit_mia() to have been called first.
        """

        if not self.is_fitted:
            raise ValueError(f"Trying to infer with LiRA. Expected is_fitted=True, got is_fitted={self.is_fitted}")

        # Online case not handled for now (needs TrainableShadowModelPool)
        if self.online:
            raise ValueError(
                "online=True is currently not supported in compute_mia_scores(). "
                "Please use fit_predict_mia() instead (transductive case)."
            )

        # Get signals and transform (rescaled logits)
        rescaled_shadow_logits, target_rescaled_logits = self._acquire_signals(
            mia_dataset, dataloader_builder, rescale_logits
        )

        # Estimate gaussian parameters (all models assumed to be OUT in offline case =>  no membership mask filtering)
        mean_out, std_out = estimate_gaussian_shadow_distribution(rescaled_shadow_logits, mask=None)

        # MIA score via 1-sided likelihood test
        mia_score = norm.logcdf(target_rescaled_logits, mean_out, std_out + 1e-30)

        return mia_score

    def fit_predict_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> MIAScore:
        """Fit and score on the same (population) dataset (transductive case).

        Note : In the LiRA & RMIA papers, dataset have no overlap. However, it is more computation efficient to build the
        ShadowModelPool at once, and not per inference sample/batch. See abstract_likelihoodbased_mia.py for details on LiRA / RMIA.

        - Supports both (uses ShadowModelPool membership masks to split)
            - offline
            - online
        """

        # In fit/predict (transductice mode) we assume input mia_dataset is the one that was used to train shadow models
        self._validate_shadow_pool(mia_dataset)

        # Get membership masks to be able to filter IN/OUT models for each population sample
        membership_mask = self.shadow_model_pool.resampling_details.membership_masks_array
        out_mask = 1 - membership_mask

        # Get signals and transform
        rescaled_shadow_logits, target_rescaled_logits = self._acquire_signals(
            mia_dataset, dataloader_builder, rescale_logits
        )

        # Compute MIA score from signals
        if not self.online:
            # Offline: 1-sided test, filter OUT models (via ShadowModelPool membership mask)
            mean_out, std_out = estimate_gaussian_shadow_distribution(rescaled_shadow_logits, mask=out_mask)
            pr_in = 0
            pr_out = norm.logcdf(target_rescaled_logits, mean_out, std_out + 1e-30)
        else:
            # Online: 2-sided test, IN vs OUT
            mean_in, std_in = estimate_gaussian_shadow_distribution(rescaled_shadow_logits, mask=membership_mask)
            mean_out, std_out = estimate_gaussian_shadow_distribution(rescaled_shadow_logits, mask=out_mask)
            pr_in = norm.logpdf(target_rescaled_logits, mean_in, std_in + 1e-30)
            pr_out = norm.logpdf(target_rescaled_logits, mean_out, std_out + 1e-30)

        # MIA Score = log( P(y|IN) / P(y|OUT) ) = logPDF(IN) - logPDF(OUT)
        mia_score = pr_in - pr_out

        return mia_score
