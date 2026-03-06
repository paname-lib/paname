# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Shadow model-based membership inference attacks."""

import logging
from typing import TypeVar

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
from paname.signal_extractor.signal import LogitsExtractor, LossExtractor, SignalExtractor
from paname.signal_extractor.signal_utils import format_shadow_signals, format_target_signals


logger = logging.getLogger(name="paname")

BatchT = TypeVar("BatchT")
MIAScore = np.ndarray

DEFAULT_ATTACK_MODEL = RandomForestClassifier(
    n_estimators=50, max_depth=3, class_weight="balanced", random_state=42  # Balance IN/OUT
)


class ShadowAttackModelMIA(AbstractMIA):
    """A learned MIA that trains a binary classifier to distinguish Members from Non-Members.

    This attack uses a pool of shadow models to generate training data (signals and
    membership labels) for a meta-classifier (the attack model).

    Parameters
    ----------

    estimator : LossEstimator or LogitsEstimator
        The target model wrapper. Must match the capability required by `signal_type`.

    shadow_model_pool : AbstractShadowModelPool
        The pool of shadow models used to generate training data for the attack model.

    signal_type : SignalType
        The type of signal to extract (e.g., 'Loss', 'Logits').

    attack_model : sklearn.base.BaseEstimator, optional
        The binary classifier used as the attack model. If None, a default
        RandomForestClassifier is used.
    """

    """A learned MIA that trains a binary classifier to distinguish Members from Non-Members.

    This attack uses a pool of shadow models to generate training data (signals and
    membership labels) for a meta-classifier (the attack model).

    Parameters
    ----------

    estimator : LossEstimator or LogitsEstimator
        The target model wrapper. Must match the capability required by `signal_type`.

    shadow_model_pool : AbstractShadowModelPool
        The pool of shadow models used to generate training data for the attack model.

    signal_type : SignalType
        The type of signal to extract (e.g., 'Loss', 'Logits').

    attack_model : sklearn.base.BaseEstimator, optional
        The binary classifier used as the attack model. If None, a default
        RandomForestClassifier is used.
    """

    # TODO for factorization, could this class just be a "shadow_model" version of the classical
    # loss attack in loss_mia.py ?

    def __init__(
        self,
        estimator: LossEstimator | LogitsEstimator,
        shadow_model_pool: AbstractShadowModelPool,
        signal_extractor: SignalExtractor,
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

        # Assess possible signal_extractor
        if not isinstance(signal_extractor, LossExtractor) and not isinstance(signal_extractor, LogitsExtractor):
            raise TypeError("ShadowAttackModelMIA handles only LossExtractor & LogitsExtractor.")

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder) -> None:
        """Compute ShadowModelPool signals and train the attack model.

        This method computes signals for all shadow models on the provided dataset,
        prepares the training data (signals as features, membership as labels),
        and fits the attack model.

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
        """Formats shadow signals and create corresponding labels.

        Parameters
        ----------

        shadow_signals : np.ndarray
            The signals computed from the shadow models.

        Returns
        -------

        X : np.ndarray
            The feature matrix for the attack model, flattened to (n_samples * n_models, n_features).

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

        # Flatten on models
        X = format_shadow_signals(shadow_signals)
        y = labels_matrix.flatten()

        return X, y

    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        """Compute MIA scores for a single batch.

        Parameters
        ----------

        batch : BatchT
            The batch of data to analyze.

        Returns
        -------

        batch_scores : np.ndarray
            A 1D array of mia scores containing the concatenated results of all batches.
            Shape: `(n_samples,)`.
        """
        """Compute MIA scores for a single batch.

        Parameters
        ----------

        batch : BatchT
            The batch of data to analyze.

        Returns
        -------

        batch_scores : np.ndarray
            A 1D array of mia scores containing the concatenated results of all batches.
            Shape: `(n_samples,)`.
        """

        check_is_fitted(self.attack_model)

        # 1. Extract raw batch signals
        raw_signals = self.signal_extractor.extract(self._estimator, batch)

        # 2. Format them for scikit-learn
        X_target = format_target_signals(raw_signals)

        # 3. Predict
        return self.attack_model.predict_proba(X_target)[:, 1]  # type: ignore
