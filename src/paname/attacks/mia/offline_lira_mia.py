# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import logging
from typing import TypeVar

import numpy as np
from scipy.stats import norm

from paname.attacks.mia.abstract_mia import AbstractMIA, MIAScore
from paname.attacks.mia.utils.abstract_shadow_model_pool import AbstractShadowModelPool
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extractor.base import LabelExtractor, LogitsEstimator


logger = logging.getLogger(name="paname")

BatchT = TypeVar("BatchT")

# Below this number of shadow models, use fixed (global) variance instead of per-sample.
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


class OfflineLiraMIA(AbstractMIA[BatchT]):
    """
    Authors : Carlini et al.
    Year : 2022.
    Title : Membership Inference Attacks From First Principles
    Acronym Attack Name : LiRA
    Attack Name : Offline Likelihood Ratio Attack

    In offline mode, all shadow models are treated as OUT-models (none trained on the audit data as in online mode).
    Scores via logcdf: how extreme is the target model's output compared to what OUT-models produce for the same sample,
    assuming gaussianity of rescaled shadow logits.

    Requirements :
        - ShadowModelPool (for now query only on whole mia_dataset).
        Could be built natively in Paname at fit_mia time with a trainable ShadowModelPool object.
        - Classification only (labels must be integer class indices). #TODO chech/type this ?

    Note :
        - Adapted from LeakPro
        - Misses Online alternative (need trainable shadowmodelpool !)

    Other information :
        - cost : n_shadow + 1 inference / sample
        - no raw data perturbation
        - attack internal logic : statistical test / likelihood
        - hyperparameter tuning : None
        - signal : LABEL, LOGITS (only the max or the one of the true class ?)
    """

    def __init__(
        self,
        estimator: LogitsEstimator,
        shadow_model_pool: AbstractShadowModelPool,
    ):
        if not isinstance(estimator, LabelExtractor):
            raise TypeError("OfflineLiraMIA requires an estimator that implements LabelExtractor (.get_labels()).")
        super().__init__(estimator)
        self.shadow_model_pool = shadow_model_pool

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        """Would fit be creating a ShadowModelPool to use Offline ?"""
        raise NotImplementedError

    def compute_mia_score(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> MIAScore:

        n_shadow = self.shadow_model_pool.n_shadow
        n_samples = len(mia_dataset)

        ## Perform model signal aquisition
        # Compute signals with shadow models
        shadow_logits = self.shadow_model_pool.get_signals(mia_dataset, dataloader_builder, "Logits")

        # TODO resort to batch_mia_score, or else factorize these
        # Compute signals with target model
        target_logits_list = []
        for batch in dataloader_builder(mia_dataset):
            target_logits_list.append(
                self._estimator.get_logits(batch)
            )  # TODO not consistent enough with ShadowModelPool access
        target_logits = np.concatenate(target_logits_list)
        # Get true labels
        labels = []
        for batch in dataloader_builder(mia_dataset):
            labels.append(np.asarray(self._estimator.get_labels(batch), dtype=int))
        labels = np.concatenate(labels)

        ## Signal transform
        rescaled_shadow_logits = np.stack([rescale_logits(shadow_logits[i], labels) for i in range(n_shadow)])
        target_rescaled_logits = rescale_logits(target_logits, labels)

        ## Calibrate the attack internal logic using shadow model signals -> Normal(mean_out, std_out)
        # (=LeakPro prepare_attack)

        # Offline LiRA : All shadow models are OUT — mean across shadow models per sample
        mean_out = np.mean(rescaled_shadow_logits, axis=0)  # (n_samples,)
        if n_shadow >= _FIX_VAR_THRESHOLD:
            std_out = np.std(rescaled_shadow_logits, axis=0)  # per-sample variance
        else:
            std_out = np.full(n_samples, np.std(rescaled_shadow_logits))  # fixed global variance

        # Offline: 1-side t-test : how extreme is target's output under the OUT distribution ?
        mia_score = norm.logcdf(target_rescaled_logits, mean_out, std_out + 1e-30)

        return mia_score

    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        """Not used to to the use of ShadowModelPool that performs inference on whole dataset at once.
        TODO We coud cache models, and automatically reuse cached model when iterating over a dataloader.
        without reloading model for each batch.
        #TODO Then in the case of pre-computed signals ShadowModelPool, do we need to hash samples ?
        """
        raise NotImplementedError
