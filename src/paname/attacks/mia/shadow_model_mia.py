# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from typing import Any, Callable

import numpy as np
from sklearn.base import BaseEstimator as ScikitBaseEstimator  # TODO conflicts with Paname ?
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.validation import check_is_fitted

from paname.attacks.mia.abstract_mia import AbstractMIA, UsesShadowModels
from paname.attacks.mia.shadow_model_pool import ShadowModelPool, _default_loss_signal
from paname.estimator.base import LossEstimator
from paname.io.dataset import DataloaderBuilder, MIADataset


DEFAULT_ATTACK_MODEL = RandomForestClassifier(
    n_estimators=50, max_depth=3, class_weight="balanced", random_state=42  # Balance IN/OUT
)


class ShadowAttackModelMIA(AbstractMIA, UsesShadowModels):
    """
    A learned MIA that trains a binary classifier to distinguish
    Members (IN) from Non-Members (OUT) based on model signals.
    # TODO could the shadow part be just a parameter ? (e.g. for the LossMIA)
    """

    def __init__(
        self,
        estimator: LossEstimator,
        shadow_model_pool: ShadowModelPool,
        attack_model: ScikitBaseEstimator | None = None,  # Defaults to Random Forest
        signal_fn: Callable[[Any, Any], np.ndarray] | None = None,  # (model, batch) -> signals, Defaults to loss
    ):
        super().__init__(estimator)
        self.shadow_model_pool = shadow_model_pool

        # Attack model
        if attack_model is None:
            self.attack_model = DEFAULT_ATTACK_MODEL
        else:
            # Unfitted scikit learn model
            self.attack_model = clone(attack_model)

        # Which signal to compute (named function for pickle compatibility)
        self.signal_fn = signal_fn if signal_fn is not None else _default_loss_signal

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder) -> None:
        """Proposition via huggingface's dataset._fingerprint to ensure consistency of
        # - mia_dataset on which we assume the shadow models were trained on (here in argument)
        # - mia_dataset the shadowmodelpool was indeed trained on
        # TODO is this even a fit ? Maybe more to put in __init__ ?

        Note: Dataset consistency is validated by ShadowModelPool.
        """
        # Compute shadow signals (validation happens in get_or_compute_signals)
        cache_key = getattr(self.signal_fn, "__name__", "default")
        signals = self.shadow_model_pool.get_or_compute_signals(
            mia_dataset, dataloader_builder, self.signal_fn, cache_key=cache_key
        )

        # Prepare Training Data for the Attack Model using stored resampling info from ShadowModelPool
        X_train, y_train = self._prepare_attack_dataset(signals)

        # Train the Attack Model
        self.attack_model.fit(X_train, y_train)  # type: ignore
        self._is_fitted = True

    def _prepare_attack_dataset(self, signals: np.ndarray):
        """Flattens the shadow signals and creates corresponding labels (0/1) based on the shadow pool information."""
        n_models, n_samples = signals.shape[:2]  # TODO ensures / check ?

        # Create Membership Matrix (0 = OUT, 1 = IN)
        labels_matrix = np.zeros((n_models, n_samples), dtype=int)
        infos = self.shadow_model_pool.shadow_model_pool_infos
        for model_idx, train_indices in enumerate(infos.membership_indices):
            labels_matrix[model_idx, train_indices] = 1

        # Flatten to get X, y
        if signals.ndim == 2:
            # (n_models, n_samples) -> (n_models * n_samples, 1)
            X = signals.reshape(-1, 1)
        elif signals.ndim > 2:
            # (n_models, n_samples, n_features) -> (n_models * n_samples, n_features)
            n_features = signals.shape[2]
            X = signals.reshape(-1, n_features)
        else:
            raise ValueError("Issue with raw signals dimensions")
        y = labels_matrix.flatten()

        return X, y

    def compute_mia_score(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder) -> np.ndarray:
        """
        Apply the trained attack model to the Target Model.

        Returns:
            Array of MIA scores (probability of being a member).
        """
        # TODO rather a MIA is_fitted property ? (To what extent can we merge into the scikit-learn framework ?
        # A fit/predict X,y using all the (pre)computed signals ?

        self.check_is_fitted()
        # Raises NotFittedError if attack_model hasn't been fit
        check_is_fitted(self.attack_model)

        dataloader = dataloader_builder(mia_dataset)

        # Get target signals
        target_signals_list = [self.signal_fn(self._estimator, batch) for batch in dataloader]  # type: ignore
        target_signals = np.concatenate(target_signals_list)

        if target_signals.ndim == 1:
            X_target = target_signals.reshape(-1, 1)
        else:
            X_target = target_signals  # Already (N, features) #TODO signals that are not tensors natively ? (grad, act)

        mia_scores = self.attack_model.predict_proba(X_target)[:, 1]  # type: ignore

        return mia_scores
