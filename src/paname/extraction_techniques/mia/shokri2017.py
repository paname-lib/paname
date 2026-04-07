# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Shadow model-based membership inference attacks."""

import logging
from dataclasses import dataclass
from typing import Generic, TypeVar

import numpy as np
from sklearn.base import BaseEstimator as ScikitBaseEstimator
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from paname.extraction_techniques.mia.abstract_shadow_mia import AbstractShadowMIA
from paname.extraction_techniques.mia.base import AbstractMIA, MIAScore
from paname.extraction_techniques.mia.shadow_models.local_model import LocalModelShadowModelPool
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extraction.extractors import SignalExtractor
from paname.signal_extraction.model_wrappers.base import LogitsModelWrapper, LossModelWrapper
from paname.signal_extraction.model_wrappers.sklearn import SklearnClassifier
from paname.signal_extraction.signal_formatting import format_shadow_signals, format_target_signals


logger = logging.getLogger(name="paname")

BatchT = TypeVar("BatchT")

DEFAULT_BINARY_CLASSIFIER = RandomForestClassifier(
    n_estimators=50, max_depth=3, class_weight="balanced", random_state=42  # Balance IN/OUT
)


@dataclass
class LearnedMIAState:
    """Base container for objects created/validated during fit_mia for learned attacks."""

    binary_classifier: SklearnClassifier
    signal_extractor: SignalExtractor


@dataclass
class ShadowAttackModelMIAState(LearnedMIAState):
    """Specific state for Shadow Attacks that also tracks the shadow pool used."""

    shadow_model_pool: LocalModelShadowModelPool


StateT = TypeVar("StateT", bound="LearnedMIAState")


class AbstractAttackModelMIA(AbstractMIA, Generic[BatchT, StateT]):
    """A learned MIA that trains a binary classifier to distinguish Members from Non-Members.

    This MIA uses a pool of shadow models to generate training data (signals and
    membership labels) for a binary classifier (the "binary classifier" cf Shokri et al 2017).

    Parameters
    ----------

    model_wrapper:LossModelWrapper or LogitsModelWrapper
        The target model wrapper. Must match the capability required by `signal_extractor`.

    shadow_model_pool : LocalModelShadowModelPool
        The pool of shadow models used to generate training data for the binary classifier.

    signal_extractor : SignalExtractor
        The type of signal to extract (e.g., 'LossExtractor', 'LogitsExtractor').

    attack_model_blueprint : ScikitBaseEstimator or None, optional
        The sklearn classifier used as the attack model. If None, a default
        RandomForestClassifier is used.
    """

    def __init__(
        self,
        model_wrapper: LossModelWrapper | LogitsModelWrapper,
        signal_extractor: SignalExtractor,
        attack_model_blueprint: ScikitBaseEstimator | None = None,
    ):
        super().__init__(model_wrapper)
        self.signal_extractor = signal_extractor

        # Check it predicts probability
        if attack_model_blueprint is not None:
            if not hasattr(attack_model_blueprint, "predict_proba"):
                raise ValueError("Sklearn binary_classifier must implement 'predict_proba' method.")

        # Possibly Fitted  Attributes
        self._state: StateT | None = None
        self._attack_model_blueprint = attack_model_blueprint

    @property
    def state(self) -> StateT:
        if self._state is None:
            raise NotFittedError(
                f"Fitted state of class {StateT.__name__} is None." "MIA probably has not been fitted."
            )
        return self._state

    @property
    def is_fitted(self) -> bool:
        if self._state is None:
            return False
        try:
            check_is_fitted(self._state.binary_classifier)
            return True
        except NotFittedError:
            return False

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        raise NotImplementedError

    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        """Compute MIA scores for a single batch.

        Parameters
        ----------

        batch : BatchT
            The batch of data to analyze.

        Returns
        -------

        batch_scores : np.ndarray
            A 1D array of MIA scores for the batch.
            Shape: `(n_samples,)`.
        """

        # Run inference
        signals = self.state.signal_extractor.extract(self._model_wrapper, batch)

        # Format
        X_target = format_target_signals(signals)

        return self.state.binary_classifier.predict_proba(X_target)[:, 1]  # type: ignore


class ShadowAttackModelMIA(AbstractAttackModelMIA[BatchT, ShadowAttackModelMIAState], AbstractShadowMIA):
    """A learned MIA that trains a binary classifier to distinguish Members from Non-Members.

    This MIA uses a pool of shadow models to generate training data (signals and
    membership labels) for a binary classifier (the "binary classifier" cf Shokri et al 2017).

    Parameters
    ----------

    model_wrapper:LossModelWrapper or LogitsModelWrapper
        The target model wrapper. Must match the capability required by `signal_extractor`.

    shadow_model_pool : LocalModelShadowModelPool
        The pool of shadow models used to generate training data for the binary classifier.

    signal_extractor : SignalExtractor
        The type of signal to extract (e.g., 'LossExtractor', 'LogitsExtractor').

    attack_model_blueprint : ScikitBaseEstimator or None, optional
        The sklearn classifier used as the attack model. If None, a default
        RandomForestClassifier is used.
    """

    def __init__(
        self,
        model_wrapper: LossModelWrapper | LogitsModelWrapper,
        shadow_model_pool: LocalModelShadowModelPool,  # NOTE: for now
        signal_extractor: SignalExtractor,
        attack_model_blueprint: ScikitBaseEstimator | None = None,
    ):
        super().__init__(model_wrapper, signal_extractor, attack_model_blueprint)

        self.shadow_model_pool = shadow_model_pool

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        """Compute ShadowModelPool signals and train the binary classifier.

        This method computes signals for all shadow models on the provided dataset,
        prepares the training data (signals as features, membership as labels),
        and fits the binary classifier.

        Parameters
        ----------

        mia_dataset : MIADataset
            The dataset used to generate signals from the shadow models.

        dataloader_builder : DataloaderBuilder
            The factory to create dataloaders for the dataset.

        Notes
        -----
        ShadowModelPool training is assumed to be done before initialization.
        The `mia_dataset` provided here must correspond to the dataset used
        to train the shadow models (size, and strictly identical samples/ordering
        if using LocalModelShadowModelPool).
        """

        ## Checks

        # Instantiate the unfitted scikit-learn binary classifier
        if self._attack_model_blueprint is not None:
            attack_model_to_train: SklearnClassifier = clone(
                self._attack_model_blueprint
            )  # type: ignore[no-untyped-call]
        else:
            attack_model_to_train: SklearnClassifier = clone(DEFAULT_BINARY_CLASSIFIER)  # type: ignore[no-untyped-call]

        # Check ScikitBaseEstimator can be fitted
        if not hasattr(attack_model_to_train, "fit"):
            raise ValueError("Cloned binary classifier must have a 'fit' method")
        # Check it predicts probability
        if not hasattr(attack_model_to_train, "predict_proba"):
            raise ValueError("Sklearn binary_classifier must implement 'predict_proba' method.")

        # In Shadow Model Attack, the dataset on which inference is made MUST correspond to the dataset on which
        # Shadow models were trained on.
        self.shadow_model_pool.assert_same_training_dataset_size(mia_dataset)

        if isinstance(self.shadow_model_pool, LocalModelShadowModelPool):
            logger.warning(
                "Used a ShadowModelPool instantiating (already trained) models locally. "
                "Please ensure that the dataset used in ShadowAttackModelMIA is EXACTLY the one (same samples, "
                "same order) to the one that was used to train the shadow models. "
                "In order to ensure consistency between masks and attack train/test split "
                "for the underlying binary classifier. "
            )

        ## Signals

        # Compute shadow signals
        shadow_signals = self.shadow_model_pool.get_signals(mia_dataset, dataloader_builder, self.signal_extractor)

        # Prepare Training Data for the binary classifier
        X_train, y_train = self._prepare_shadow_binary_classification_dataset(shadow_signals)

        # Train the Binary classifier
        attack_model_to_train.fit(X_train, y_train)

        # Store the result in fitted state (_state not to None indicate MIA has been fitted)
        self._state = ShadowAttackModelMIAState(
            binary_classifier=attack_model_to_train,
            shadow_model_pool=self.shadow_model_pool,
            signal_extractor=self.signal_extractor,
        )

    def _prepare_shadow_binary_classification_dataset(
        self, shadow_signals: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Format shadow signals and create corresponding labels.

        Parameters
        ----------

        shadow_signals : np.ndarray
            The signals computed from the shadow models.

        Returns
        -------

        X : np.ndarray
            The feature matrix for the binary classifier, flattened to (n_samples * n_models, n_features).

        y : np.ndarray
            The target labels (0 for non-member, 1 for member), flattened to match X.

        Raises
        ------

        ValueError
            If the signal dimensions are not scalar (2D) or 1D (3D).
        """

        # Get membership labels directly from masks
        infos = self.shadow_model_pool.resampling_details
        labels_matrix = infos.membership_masks_array.astype(int)  # (n_models, n_samples)

        # TODO use intermediate signal abstraction to factor out this
        # Flatten on models
        X = format_shadow_signals(shadow_signals)
        y = labels_matrix.flatten()

        return X, y


class DirectAttackModelMIA(AbstractAttackModelMIA[BatchT, LearnedMIAState]):
    """A learned MIA that trains a binary classifier to distinguish Members from Non-Members.

    This MIA assumes both IN and OUT members are present in the dataset fed to the fit_mia. It computes
    model signal as features and trains a binary classifier on top (cf Shokri et al 2017).

    Parameters
    ----------

    model_wrapper:LossModelWrapper or LogitsModelWrapper
        The target model wrapper. Must match the capability required by `signal_extractor`.

    signal_extractor : SignalExtractor
        The type of signal to extract (e.g., 'LossExtractor', 'LogitsExtractor').

    attack_model_blueprint : ScikitBaseEstimator or None, optional
        The sklearn classifier used as the attack model. If None, a default
        RandomForestClassifier is used.
    """

    def __init__(
        self,
        model_wrapper: LossModelWrapper | LogitsModelWrapper,
        signal_extractor: SignalExtractor,
        attack_model_blueprint: ScikitBaseEstimator | None = None,
    ):
        super().__init__(model_wrapper, signal_extractor, attack_model_blueprint)
        self.signal_extractor = signal_extractor

        # Possibly Fitted  Attributes
        self._state: LearnedMIAState | None = None
        self._attack_model_blueprint = attack_model_blueprint

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        """Compute wrapped target model signals on mia_dataset and train the binary classifier.

        This method computes signals for the (wrapped) target model on the provided dataset,
        prepares the training data (signals as features, membership as labels),
        and fits the binary classifier.

        Parameters
        ----------

        mia_dataset : MIADataset
            The dataset used to generate signals from the shadow models.

        dataloader_builder : DataloaderBuilder
            The factory to create dataloaders for the dataset.

        Notes
        -----
        ShadowModelPool training is assumed to be done before initialization.
        The `mia_dataset` provided here must correspond to the dataset used
        to train the shadow models (size, and strictly identical samples/ordering
        if using LocalModelShadowModelPool).
        """

        ## Checks

        # Instantiate the unfitted scikit-learn binary classifier
        if self._attack_model_blueprint is not None:
            attack_model_to_train: SklearnClassifier = clone(
                self._attack_model_blueprint
            )  # type: ignore[no-untyped-call]
        else:
            attack_model_to_train: SklearnClassifier = clone(DEFAULT_BINARY_CLASSIFIER)  # type: ignore[no-untyped-call]

        # Check ScikitBaseEstimator can be fitted
        if not hasattr(attack_model_to_train, "fit"):
            raise ValueError("Cloned binary classifier must have a 'fit' method")
        # Check it predicts probability
        if not hasattr(attack_model_to_train, "predict_proba"):
            raise ValueError("Sklearn binary_classifier must implement 'predict_proba' method.")

        ## Signals

        # Compute target model signals
        target_model_signals = []
        for batch in dataloader_builder(mia_dataset):
            signals = self.signal_extractor.extract(self._model_wrapper, batch)
            target_model_signals.append(signals)
        target_model_signals = np.concatenate([format_target_signals(s) for s in target_model_signals], axis=0)

        # Prepare Training Data for the binary classifier
        X_train, y_train = target_model_signals, np.array(mia_dataset["membership"])

        # Train the Binary classifier
        attack_model_to_train.fit(X_train, y_train)

        # Store the result in fitted state (_state not to None indicate MIA has been fitted)
        self._state = LearnedMIAState(
            binary_classifier=attack_model_to_train,
            signal_extractor=self.signal_extractor,
        )
