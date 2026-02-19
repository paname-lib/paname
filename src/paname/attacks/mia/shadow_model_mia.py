# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import logging
from typing import TypeVar

import numpy as np
from sklearn.base import BaseEstimator as ScikitBaseEstimator
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier

from paname.attacks.mia.abstract_mia import AbstractMIA, MIAScore
from paname.attacks.mia.utils.abstract_shadow_model_pool import AbstractShadowModelPool
from paname.attacks.mia.utils.local_model_shadow_model_pool import LocalModelShadowModelPool
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extractor.base import LogitsEstimator, LossEstimator
from paname.signal_extractor.signal import SignalType, signal_access_factory
from paname.utils.validation import check_is_mia_fitted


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
        self._attack_model = attack_model

        # Check Signal type #NOTE: redundant with the estimator typing ?
        if self.signal_type not in ["Loss", "Logits"]:
            raise ValueError("Shadow Model MIA only handled Loss & Logits signals.")

        # Assess consistency Signal Access - Model SignalExtractor
        if signal_type == "Loss":
            self._raise_if_estimator_type_is_not(estimator, LossEstimator)
        if signal_type == "Logits":
            self._raise_if_estimator_type_is_not(estimator, LogitsEstimator)

        # Check ShadowModelPool type
        if not isinstance(self.shadow_model_pool, LocalModelShadowModelPool):
            raise ValueError(
                "Only handles LocalModelShadowModelPool for now. "
                "A TrainableShadowModelPool would allow training shadow models during fit_mia/fit_compute_mia_score."
            )

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder) -> None:
        """Compute ShadowModelPool signals for all shadow models on the dataset.
        Then train an attack model on the concatenated signals to predict shadow model pool membership.

        Note that ShadowModelPool training is done before, and fed at ShadowModelMIA initialization.
        """

        ## Checks

        # Instantiate the unfitted scikit-learn attack model
        if self._attack_model is not None:
            attack_model_to_train = clone(self._attack_model)
        else:
            attack_model_to_train = clone(DEFAULT_ATTACK_MODEL)

        # Check it predicts probability
        if not hasattr(attack_model_to_train, "predict_proba"):
            raise ValueError("Sklearn attack_model must implement 'predict_proba' method.")

        # In Shadow Model Attack, the dataset on which inference is made MUST correspond to the dataset on which
        # Shadow models were trained on.
        self.shadow_model_pool.assert_same_training_dataset_size(mia_dataset)

        if isinstance(self.shadow_model_pool, LocalModelShadowModelPool):
            logger.warning(
                "Used a ShadowModelPool instantiating (already trained) models locally. "
                "Please ensure that the dataset used in ShadowAttackModelMIA is EXACTLY the one (same samples, "
                "same order) to the one that was used to train the shadow models. "
                "In order to ensure consistency between masks and attack train/test split "
                "for the underlying attack model. "
            )

        # Shadow_model_pool_ attribute has been validated and can now be accessed 
        # with the underscore suffix (scikit-learn style).
        self.shadow_model_pool_ = self.shadow_model_pool

        # Set signal access function
        signal_access_fn = signal_access_factory(self.signal_type)

        ## Signals

        # Compute shadow signals
        shadow_signals = self.shadow_model_pool.get_signals(mia_dataset, dataloader_builder, self.signal_type)

        # Prepare Training Data for the Attack Model using stored resampling info from ShadowModelPool
        X_train, y_train = self._prepare_attack_dataset(shadow_signals)

        # Train the Attack Model
        attack_model_to_train.fit(X_train, y_train)  # type: ignore

        # Store the result in attributes with trailing underscore (scikit-learn way of showing this has been fitted)
        self.attack_model_ = attack_model_to_train
        self.signal_access_fn_ = signal_access_fn

    def _prepare_attack_dataset(self, shadow_signals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Flattens the shadow signals and creates corresponding labels (0/1) based on the shadow pool information."""
        # Get membership labels directly from masks
        infos = self.shadow_model_pool_.resampling_details
        labels_matrix = infos.membership_masks_array.astype(int)  # (n_models, n_samples)

        # TODO use intermediate signal abstraction to factor out this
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

        check_is_mia_fitted(self)

        signals = self.signal_access_fn_(self._estimator, batch)

        if signals.ndim == 1:
            X_target = signals.reshape(-1, 1)
        else:
            X_target = signals

        return self.attack_model_.predict_proba(X_target)[:, 1]  # type: ignore

    def __paname_tags__(self):
        tags = super().__paname_tags__()
        tags.requires_shadow_models = True
        return tags

    def __paname_is_fitted__(self):
        return (
            hasattr(self, "attack_model_")
            and hasattr(self, "signal_access_fn_")
            and hasattr(self, "shadow_model_pool_")
        )
