# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import logging
from typing import Tuple, TypeVar

import numpy as np
from scipy.stats import norm

from paname.attacks.mia.abstract_mia import AbstractMIA, MIAScore
from paname.attacks.mia.utils.abstract_shadow_model_pool import AbstractShadowModelPool
from paname.attacks.mia.utils.local_model_shadow_model_pool import LocalModelShadowModelPool
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extractor.base import LabelExtractor, LogitsEstimator


logger = logging.getLogger(name="paname")

BatchT = TypeVar("BatchT")

# Below this number of shadow models, variance is computed on all samples instead of per-sample.
_FIX_VAR_THRESHOLD = 64


def rescale_logits(logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Rescale logits to log(p_true) - log(p_wrong)."""
    labels = np.asarray(labels, dtype=int)

    if logits.shape[1] == 1:
        p_pos = 1 / (1 + np.exp(-logits.ravel()))
        predictions = np.stack([1 - p_pos, p_pos], axis=1)
    else:
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        predictions = np.exp(shifted)
        predictions = predictions / np.sum(predictions, axis=1, keepdims=True)

    n = predictions.shape[0]
    y_true = predictions[np.arange(n), labels]
    predictions[np.arange(n), labels] = 0
    y_wrong = np.sum(predictions, axis=1)

    return np.log(y_true + 1e-45) - np.log(y_wrong + 1e-45)


def estimate_gaussian_shadow_distribution(
    shadow_scores: np.ndarray, mask: np.ndarray | None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute Mean and Std of shadow scores, filtering for the IN models.
    If mask is None, assumes all samples are IN.
    """

    n_shadow, n_samples = shadow_scores.shape

    if mask is None:
        # All models are used as OUT models
        mean = np.mean(shadow_scores, axis=0)
        if n_shadow >= _FIX_VAR_THRESHOLD:
            std = np.std(shadow_scores, axis=0)
        else:
            std = np.full(n_samples, np.std(shadow_scores))
        return mean, std

    # Case with both IN and OUT models for samples
    count = np.sum(mask, axis=0)  # Should not be 0 following Resampling Details
    mean_score = np.sum(shadow_scores * mask, axis=0) / count

    if n_shadow >= _FIX_VAR_THRESHOLD:
        # Per-sample variance
        var_score = np.sum(((shadow_scores - mean_score) ** 2) * mask, axis=0) / count
        std_score = np.sqrt(var_score)
    else:
        # Variance estimated on all samples because not enough models
        residuals = (shadow_scores - mean_score) * mask
        var_score = np.sum(residuals**2) / np.sum(mask)
        std_score = np.full(n_samples, np.sqrt(var_score))

    return mean_score, std_score


class LiraMIA(AbstractMIA[BatchT]):
    """
    Authors : Carlini et al.
    Year : 2022.
    Title : Membership Inference Attacks From First Principles
    Acronym Attack Name : LiRA
    Attack Name : Offline Likelihood Ratio Attack

    In offline mode, all shadow models are treated as OUT-models (none trained on the audit data as in online mode).
    Scores via logcdf: how extreme is the target model's output compared to what OUT-models produce for the same sample,
    assuming gaussianity of rescaled shadow logits.

    To handle Online case, several options :
        - 1. Retrain IN shadw models for each sample/batch like in the paper
        --> Original paper proposition, no pop&audit overlap
        - 2. Retrain In shadow models for the audit_dataset at once
        --> Factorized paper proposition, no pop&audit overlap
        - 3. As Leakpro, assume inference/audit dataset is the same as the ShadowModelPool training dataset,
        thus in practice leading to a fallback on the OFFLINE CASE
        --> Fully factorized with a-priori of matching datasets : pop=audit

    For simplicity we use option 3 here.

    Requirements :
        - ShadowModelPool (for now query only on whole mia_dataset).
        Could be built natively in Paname at fit_mia time with a trainable ShadowModelPool object.
        - Classification only (labels must be integer class indices). #TODO check/type this ?

    Note :
        - Adapted from LeakPro

    Other information :
        - cost : n_shadow + 1 inference / sample
        - no raw data perturbation
        - attack internal logic : statistical test / likelihood
        - hyperparameter tuning : None
        - signal : LABEL, LOGITS (only the max or the one of the true class ?)
    """

    def __init__(self, estimator: LogitsEstimator, shadow_model_pool: AbstractShadowModelPool, online: bool = False):

        super().__init__(estimator)
        self.shadow_model_pool = shadow_model_pool
        self.online = online

        # Assess Model signal access compatibility
        if not isinstance(estimator, LabelExtractor):
            raise TypeError("LiraMIA requires an estimator that implements LabelExtractor (.get_labels()).")

        # If a LocalShadowModelPool : already fitted by user (INTERMEDIATE use-case).
        # if isinstance(self.shadow_model_pool, LocalModelShadowModelPool):
        #    self.is_fitted = True
        self.is_fitted = False

    def _validate_shadow_pool(self, mia_dataset: MIADataset) -> None:
        # TODO: support TrainableShadowModelPool — would train shadow models here
        # before validation, then proceed with the same signal acquisition flow.
        if not isinstance(self.shadow_model_pool, LocalModelShadowModelPool):
            raise ValueError(
                "Only handles LocalModelShadowModelPool for now. "
                "A TrainableShadowModelPool would allow training shadow models during fit_mia/fit_predict_mia."
            )
        if len(mia_dataset) != self.shadow_model_pool.population_dataset_size:
            raise ValueError(
                "ShadowModelPool population dataset size does not match mia_dataset length. "
                f"Expected {self.shadow_model_pool.population_dataset_size}, got {len(mia_dataset)}."
            )

    def _acquire_target_signals(
        self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Acquire target model logits and true labels on a dataset."""
        dataloader = dataloader_builder(mia_dataset)
        target_logits_list = []
        labels = []
        for batch in dataloader:
            target_logits_list.append(self._estimator.get_logits(batch))
            labels.append(np.asarray(self._estimator.get_labels(batch), dtype=int))
        return np.concatenate(target_logits_list), np.concatenate(labels)

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        """Validate shadow model pool against the population dataset.

        For non-transductive scoring via compute_mia_score.
        For transductive scoring, use fit_predict_mia instead.
        """
        if self.is_fitted:
            return
        self._validate_shadow_pool(mia_dataset)
        self.is_fitted = True
        logger.info("LiRA fitted: shadow model pool validated.")

    def fit_predict_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> MIAScore:
        """Transductive MIA: fit and score on the same (population) dataset.

        Single-pass signal acquisition. Uses membership masks to split
        IN/OUT shadow models per sample. Supports both online and offline modes.
        """
        self._validate_shadow_pool(mia_dataset)

        n_shadow = self.shadow_model_pool.n_shadow
        membership_mask = self.shadow_model_pool.resampling_details.membership_masks_array

        # Acquire all signals in one pass
        shadow_logits = self.shadow_model_pool.get_signals(mia_dataset, dataloader_builder, "Logits")
        target_logits, labels = self._acquire_target_signals(mia_dataset, dataloader_builder)

        # Rescale
        rescaled_shadow_logits = np.stack(
            [rescale_logits(shadow_logits[i], labels) for i in range(n_shadow)]
        )
        target_rescaled_logits = rescale_logits(target_logits, labels)

        # Score
        if not self.online:
            # Offline: 1-sided test, filter OUT models via mask
            out_mask = 1 - membership_mask
            mean_out, std_out = estimate_gaussian_shadow_distribution(rescaled_shadow_logits, mask=out_mask)
            mia_score = norm.logcdf(target_rescaled_logits, mean_out, std_out + 1e-30)
        else:
            # Online: 2-sided test, IN vs OUT
            # MIA Score = log( P(y|IN) / P(y|OUT) ) = logPDF(IN) - logPDF(OUT)
            mean_in, std_in = estimate_gaussian_shadow_distribution(rescaled_shadow_logits, mask=membership_mask)
            mean_out, std_out = estimate_gaussian_shadow_distribution(
                rescaled_shadow_logits, mask=(1 - membership_mask)
            )
            log_pdf_in = norm.logpdf(target_rescaled_logits, mean_in, std_in + 1e-30)
            log_pdf_out = norm.logpdf(target_rescaled_logits, mean_out, std_out + 1e-30)
            mia_score = log_pdf_in - log_pdf_out

        self.is_fitted = True
        return mia_score

    def compute_mia_score(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> MIAScore:
        """Non-transductive MIA: score an audit dataset different from the population.

        All shadow models are treated as OUT (none were trained on audit data).
        Only offline mode is supported. Requires fit_mia() to have been called first.
        For transductive scoring, use fit_predict_mia instead.
        """
        if self.online:
            raise ValueError(
                "Online mode requires transductive settings. Use fit_predict_mia() instead."
            )

        n_shadow = self.shadow_model_pool.n_shadow

        # Acquire all signals on the audit dataset
        shadow_logits = self.shadow_model_pool.get_signals(mia_dataset, dataloader_builder, "Logits")
        target_logits, labels = self._acquire_target_signals(mia_dataset, dataloader_builder)

        # Rescale
        rescaled_shadow_logits = np.stack(
            [rescale_logits(shadow_logits[i], labels) for i in range(n_shadow)]
        )
        target_rescaled_logits = rescale_logits(target_logits, labels)

        # All models are OUT — no membership mask filtering
        mean_out, std_out = estimate_gaussian_shadow_distribution(rescaled_shadow_logits, mask=None)
        mia_score = norm.logcdf(target_rescaled_logits, mean_out, std_out + 1e-30)

        return mia_score

    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        raise NotImplementedError("LiRA compute scores on whole dataset, not per batch.")
