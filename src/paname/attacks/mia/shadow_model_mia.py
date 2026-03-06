# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import logging
from dataclasses import dataclass
from typing import Any, TypeVar

import numpy as np
from sklearn.base import BaseEstimator as ScikitBaseEstimator
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import NotFittedError

from paname.attacks.mia.abstract_mia import AbstractMIA, MIACard, MIAScore
from paname.attacks.mia.utils.abstract_shadow_model_pool import AbstractShadowModelPool
from paname.attacks.mia.utils.local_model_shadow_model_pool import LocalModelShadowModelPool
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extractor.base import LogitsEstimator, LossEstimator
from paname.signal_extractor.signal import SignalType, signal_access_factory


logger = logging.getLogger(name="paname")

BatchT = TypeVar("BatchT")

DEFAULT_ATTACK_MODEL = RandomForestClassifier(
    n_estimators=50, max_depth=3, class_weight="balanced", random_state=42  # Balance IN/OUT
)


@dataclass
class ShadowAttackModelMIAState:
    """Container for all objects created and/or validated during fit_mia."""

    attack_model: Any
    shadow_model_pool: Any
    signal_access_fn: Any


class ShadowAttackModelMIA(AbstractMIA):
    """
    A learned MIA that trains a binary classifier to distinguish
    Members (IN) from Non-Members (OUT) based on model signals.
    """

    requires_fitting: bool = True
    attack_card = MIACard(
        name="Shadow Model MIA",
        paper_link="https://arxiv.org/abs/1610.05820",
        year=2017,
        description="Trains shadow model from data sampled from the same distribution as the target model training"
        " dataset. Then trains a binary classifier on signals extracted from shadow models.",
        required_model_access="Black-Box",
        requires_retraining=True,
        fit_data_requirement="distribution",
        data_modality="agnostic",
        threat_model_description="Requires knowledge of the training data distribution to train shadow models, "
        "and black-box access to target logits/probs, but could be other signals.",
    )

    def __init__(
        self,
        estimator: LossEstimator | LogitsEstimator,
        shadow_model_pool: AbstractShadowModelPool,
        signal_type: SignalType,
        attack_model_blueprint: ScikitBaseEstimator | None = None,
    ):
        super().__init__(estimator)
        self.shadow_model_pool = shadow_model_pool
        self.signal_type: SignalType = signal_type
        self._attack_model_blueprint = attack_model_blueprint

        # Possibly Fitted  Attributes
        self._state: ShadowAttackModelMIAState | None = None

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

    @property
    def state(self) -> ShadowAttackModelMIAState:
        if self._state is None:
            raise NotFittedError(
                f"Fitted state of class {ShadowAttackModelMIAState.__class__} is None."
                "MIA probably has not been fitted."
            )
        return self._state

    @property
    def is_fitted(self) -> bool:
        return self._state is not None

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder) -> None:
        """Compute ShadowModelPool signals for all shadow models on the dataset.
        Then train an attack model on the concatenated signals to predict shadow model pool membership.

        Note that ShadowModelPool training is done before, and fed at ShadowModelMIA initialization.
        """

        ## Checks

        # Instantiate the unfitted scikit-learn attack model
        if self._attack_model_blueprint is not None:
            attack_model_to_train = clone(self._attack_model_blueprint)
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

        # Set signal access function
        signal_access_fn = signal_access_factory(self.signal_type)

        ## Signals

        # Compute shadow signals
        shadow_signals = self.shadow_model_pool.get_signals(mia_dataset, dataloader_builder, self.signal_type)

        # Prepare Training Data for the Attack Model using stored resampling info from ShadowModelPool
        X_train, y_train = self._prepare_attack_dataset(shadow_signals)

        # Train the Attack Model
        attack_model_to_train.fit(X_train, y_train)  # type: ignore

        # Store the result in fitted state (_state not to None indicate MIA has been fitted)
        self._state = ShadowAttackModelMIAState(
            attack_model=attack_model_to_train,
            shadow_model_pool=self.shadow_model_pool,
            signal_access_fn=signal_access_fn,
        )

    def _prepare_attack_dataset(self, shadow_signals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Flattens the shadow signals and creates corresponding labels (0/1) based on the shadow pool information."""
        # Get membership labels directly from masks
        infos = self.shadow_model_pool.resampling_details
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

        # Run inference
        signals = self.state.signal_access_fn(self._estimator, batch)

        if signals.ndim == 1:
            X_target = signals.reshape(-1, 1)
        else:
            X_target = signals

        return self.state.attack_model.predict_proba(X_target)[:, 1]  # type: ignore
