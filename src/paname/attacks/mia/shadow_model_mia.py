# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import logging
from typing import TypeVar

import numpy as np
from sklearn.base import BaseEstimator as ScikitBaseEstimator
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.validation import check_is_fitted

from paname.attacks.mia.abstract_mia import AbstractMIA, MIAScore
from paname.attacks.mia.utils.abstract_shadow_model_pool import AbstractShadowModelPool
from paname.attacks.mia.utils.local_model_shadow_model_pool import LocalModelShadowModelPool
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extractor.base import LabelEstimator, LogitsEstimator, LossEstimator
from paname.signal_extractor.signal import SignalType, signal_access_factory


logger = logging.getLogger(name="paname")

BatchT = TypeVar("BatchT")

DEFAULT_ATTACK_MODEL = RandomForestClassifier(
    n_estimators=50, max_depth=3, class_weight="balanced", random_state=42  # Balance IN/OUT
)


class ShadowAttackModelMIA(AbstractMIA):
    """
    A learned MIA that trains a binary classifier to distinguish
    Members (IN) from Non-Members (OUT) based on model signals.

    # TODO for factorization, could this class just be a "shadow_model" version of the classical
    # loss attack in loss_mia.py ?
    """

    def __init__(
        self,
        estimator: LossEstimator | LogitsEstimator,
        shadow_model_pool: AbstractShadowModelPool,
        signal_type: SignalType,
        attack_model: ScikitBaseEstimator | None = None,
    ):
        super().__init__(estimator)
        self.shadow_model_pool = shadow_model_pool
        self.signal_type: SignalType = signal_type

        # Instantiate the unfitted scikit-learn attack model
        if attack_model is not None:
            self.attack_model = clone(attack_model)
        else:
            self.attack_model = clone(DEFAULT_ATTACK_MODEL)

        # Check it predicts probability
        if not hasattr(self.attack_model, "predict_proba"):
            raise ValueError("Sklearn attack_model must implement 'predict_proba' method.")

        # Assess consistency Signal Access - Model SignalExtractor
        if signal_type == "Loss" and not isinstance(estimator, LossEstimator):
            raise TypeError("signal_type='Loss' requires LossEstimator (.get_loss()).")
        if signal_type == "Logits" and not isinstance(estimator, LogitsEstimator):
            raise TypeError("signal_type='Logits' requires LogitsEstimator (.get_logits()).")

        # Set signal access function
        self.signal_access_fn = signal_access_factory(self.signal_type)

    def _validate_shadow_pool(self, mia_dataset: MIADataset) -> None:
        """Check that the shadow model pool is compatible with the dataset.
        - Currently only supports LocalModelShadowModelPool.
        - Assert dataset consistency by checking size only

        TODO Duplicated code with LikelihoodBasedMIA
        """

        # In Shadow Model Attack, the dataset on which inference is made MUST correspond to the dataset on which
        # Shadow models were trained on. For now we check only the size.
        # TODO extend the range of defensive checks (iPoP ?). Needed here, also for RMIA.
        # - soft : distribution shift ...
        # - hard : sample/dataset hashes/IDs ...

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

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder) -> None:
        """Compute ShadowModelPool signals for all shadow models on the dataset.
        Then train an attack model on the concatenated signals to predict shadow model pool membership.

        Note that ShadowModelPool training is done before, and fed at ShadowModelMIA initialization.
        """

        self._validate_shadow_pool(mia_dataset)

        if isinstance(self.shadow_model_pool, LocalModelShadowModelPool):
            logger.warning(
                "Used a ShadowModelPool instantiating (already trained) models locally. "
                "Please ensure that the dataset used in ShadowAttackModelMIA is EXACTLY the one (same samples, "
                "same order) to the one that was used to train the shadow models. "
                "In order to ensure consistency between masks and attack train/test split "
                "for the underlying attack model. "
            )

        # Compute shadow signals
        shadow_signals = self.shadow_model_pool.get_signals(mia_dataset, dataloader_builder, self.signal_type)

        # Prepare Training Data for the Attack Model using stored resampling info from ShadowModelPool
        X_train, y_train = self._prepare_attack_dataset(shadow_signals)

        # Train the Attack Model
        self.attack_model.fit(X_train, y_train)  # type: ignore

    def _prepare_attack_dataset(self, shadow_signals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Flattens the shadow signals and creates corresponding labels (0/1) based on the shadow pool information."""
        # Get membership labels directly from masks
        infos = self.shadow_model_pool.resampling_details
        labels_matrix = infos.membership_masks_array.astype(int)  # (n_models, n_samples)

        # Flatten on models
        if shadow_signals.ndim == 2:
            # Signal is scalar (e.g. loss) : (n_models, n_samples) -> (n_models * n_samples, 1)
            X = shadow_signals.reshape(-1, 1)
        elif shadow_signals.ndim == 3:
            # Signal is 1D array (e.g. logits) : (n_models, n_samples, n_features) -> (n_models * n_samples, n_features)
            n_features = shadow_signals.shape[2]
            X = shadow_signals.reshape(-1, n_features)
        else:
            raise ValueError(
                "Issue with raw signals dimensions. For now we only handle scalar (e.g. loss) "
                "or 1D (e.g. logits) signals. We don't handle for now : activations & gradients. "
                "Maybe use dict or type the signals (probably cleaner)."
            )
        y = labels_matrix.flatten()

        return X, y

    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        """Computes mia scores for a single batch. Must return a 1D array of mia scores."""

        check_is_fitted(self.attack_model)

        signals = self.signal_access_fn(self._estimator, batch)

        if signals.ndim == 1:
            X_target = signals.reshape(-1, 1)
        else:
            X_target = signals

        return self.attack_model.predict_proba(X_target)[:, 1]  # type: ignore
