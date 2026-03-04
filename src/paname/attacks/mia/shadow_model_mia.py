# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import logging
from typing import Any, TypeVar

import numpy as np
from sklearn.base import BaseEstimator as ScikitBaseEstimator
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.validation import check_is_fitted

from paname.attacks.mia.abstract_mia import AbstractMIA
from paname.attacks.mia.utils.abstract_shadow_model_pool import AbstractShadowModelPool
from paname.attacks.mia.utils.local_model_shadow_model_pool import LocalModelShadowModelPool
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extractor.base import LogitsEstimator, LossEstimator
from paname.signal_extractor.signal import LogitsSignal, LossSignal, SignalExtractor


logger = logging.getLogger(name="paname")

BatchT = TypeVar("BatchT")
MIAScore = np.ndarray

DEFAULT_ATTACK_MODEL = RandomForestClassifier(
    n_estimators=50, max_depth=3, class_weight="balanced", random_state=42  # Balance IN/OUT
)


class ShadowAttackModelMIA(AbstractMIA):
    """
    A learned MIA that trains a binary classifier to distinguish
    Members (IN) from Non-Members (OUT) based on model signals.
    """

    def __init__(
        self,
        estimator: Any,  # (LossEstimator, LogitsEstimator ...)
        shadow_model_pool: AbstractShadowModelPool,
        signal_extractor: SignalExtractor,  # NOTE: pass as object or as string ?
        attack_model: ScikitBaseEstimator | None = None,
    ):
        super().__init__(estimator)
        self.shadow_model_pool = shadow_model_pool
        self.signal_extractor = signal_extractor

        # Instantiate the unfitted scikit-learn attack model
        if attack_model is not None:
            self.attack_model = clone(attack_model)
        else:
            self.attack_model = clone(DEFAULT_ATTACK_MODEL)

        # Check it predicts probability
        if not hasattr(self.attack_model, "predict_proba"):
            raise ValueError("Sklearn attack_model must implement 'predict_proba' method.")

        # Assess consistency Signal Access - Model SignalExtractor
        if isinstance(signal_extractor, LossSignal) and not isinstance(estimator, LossEstimator):
            raise TypeError("signal_type='Loss' requires LossEstimator (.get_loss()).")
        if isinstance(signal_extractor, LogitsSignal) and not isinstance(estimator, LogitsEstimator):
            raise TypeError("signal_type='Logits' requires LogitsEstimator (.get_logits()).")

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder) -> None:
        """Compute ShadowModelPool signals for all shadow models on the dataset.
        Then train an attack model on the concatenated signals to predict shadow model pool membership.

        Note that ShadowModelPool training is done before, and fed at ShadowModelMIA initialization.
        """

        # In Shadow Model Attack, the dataset on which inference is made MUST correspond to the dataset on which
        # Shadow models were trained on. For now we check only the size.
        # TODO extend the range of defensive checks (iPoP ?). Needed here, also for RMIA.
        # - soft : distribution shift ...
        # - hard : sample/dataset hashes/IDs ...
        self.shadow_model_pool.assert_same_training_dataset_size(mia_dataset)

        if isinstance(self.shadow_model_pool, LocalModelShadowModelPool):
            logger.warning(
                "Used a ShadowModelPool instantiating (already trained) models locally. "
                "Please ensure that the dataset used in ShadowAttackModelMIA is EXACTLY the one (same samples, "
                "same order) to the one that was used to train the shadow models. "
                "In order to ensure consistency between masks and attack train/test split "
                "for the underlying attack model. "
            )

        # Compute shadow signals
        shadow_signals = self.shadow_model_pool.get_signals(mia_dataset, dataloader_builder, self.signal_extractor)

        # Prepare Training Data for the Attack Model
        X_train, y_train = self._prepare_attack_dataset(shadow_signals)

        # Train the Attack Model
        self.attack_model.fit(X_train, y_train)  # type: ignore

    def _prepare_attack_dataset(self, shadow_signals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Formats the shadow signals and creates corresponding labels (0/1)."""
        infos = self.shadow_model_pool.resampling_details
        labels_matrix = infos.membership_masks_array.astype(int)  # (n_models, n_samples)

        # Flatten on models
        X = self.signal_extractor.format_shadow_signals(shadow_signals)
        y = labels_matrix.flatten()

        return X, y

    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        """Computes mia scores for a single batch. Must return a 1D array of mia scores."""
        check_is_fitted(self.attack_model)

        # 1. Extract raw batch signals
        raw_signals = self.signal_extractor.extract(self._estimator, batch)

        # 2. Format them for scikit-learn
        X_target = self.signal_extractor.format_target_signals(raw_signals)

        # 3. Predict
        return self.attack_model.predict_proba(X_target)[:, 1]  # type: ignore
