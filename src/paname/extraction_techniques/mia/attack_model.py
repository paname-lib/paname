# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Membership inference using attack models trained on target or shadow signals."""

import logging
from dataclasses import dataclass, field
from typing import Generic, NamedTuple, TypeVar, cast

import numpy as np
from sklearn.base import BaseEstimator as ScikitBaseEstimator
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from paname.extraction_techniques.mia.base import SignalBasedAbstractMIA
from paname.io.dataset import DataloaderBuilder, PanameDataset
from paname.signal_extraction.extractors import SignalExtractor
from paname.signal_extraction.model_wrappers.base import (
    EmbeddingsModelWrapper,
    LogitsModelWrapper,
    LossGradientModelWrapper,
    LossModelWrapper,
)
from paname.signal_extraction.model_wrappers.sklearn import SklearnClassifier
from paname.typing import ArraySignal, DataT, MIAScore, ModelWrapperT, ScalarSignal
from paname.utils.seeding import seed_sklearn_estimator


logger = logging.getLogger(__name__)

DEFAULT_BINARY_CLASSIFIER = RandomForestClassifier(
    n_estimators=50,
    max_depth=3,
    class_weight="balanced",
)


class AttackModelSignals(NamedTuple):
    """Signals extracted by the attack model-based MIAs (`AbstractAttackModelMIA`).

    Attributes
    ----------
    target_signals : ArraySignal | ScalarSignal
        Signals extracted from the target model over the whole dataset.
        Shape: ``(n_samples, *signal_shape)``.
    """

    target_signals: ArraySignal | ScalarSignal


@dataclass
class LearnedMIAState:
    """Base container for objects created/validated during fit_mia for learned attacks."""

    binary_classifier: SklearnClassifier
    signal_extractor: SignalExtractor
    fit_data_hash: int | None = field(default=None, kw_only=True)


StateT = TypeVar("StateT", bound="LearnedMIAState")


class AbstractAttackModelMIA(SignalBasedAbstractMIA[ModelWrapperT, DataT], Generic[ModelWrapperT, DataT, StateT]):
    """A learned MIA that trains a binary classifier to distinguish Members from Non-Members.

    Subclasses train the attack model on signals and known membership labels
    from either the target model or a pool of shadow models, following the
    attack-model framework of Shokri et al. (2017).

    Parameters
    ----------
    model_wrapper : LossModelWrapper or LogitsModelWrapper
        The target model wrapper. Its capabilities must match the
        requirements of the ``signal_extractor``.
    signal_extractor : SignalExtractor
        The strategy used to extract features from the models (e.g.,
        :class:`~paname.signal_extraction.extractors.LogitsExtractor`).
    attack_model_blueprint : ScikitBaseEstimator, optional
        An unfitted sklearn-compatible classifier (e.g., RandomForest, MLP).
        If ``None``, a default RandomForestClassifier is used.
    seed : int or None, default=None
        Seed propagated to every ``random_state`` parameter exposed by the
        cloned attack model.

    Attributes
    ----------
    state : LearnedMIAState
        Contains the fitted attack model and extraction metadata.
        Raises :class:`sklearn.exceptions.NotFittedError` if accessed before fitting.

    See Also
    --------
    :class:`paname.extraction_techniques.mia.shadow_models.attacks.lira.LiRA`
        A more advanced statistical shadow attack.
    """

    requires_fitting: bool = True

    def __init__(
        self,
        model_wrapper: LossModelWrapper | LogitsModelWrapper | EmbeddingsModelWrapper | LossGradientModelWrapper,
        signal_extractor: SignalExtractor,
        attack_model_blueprint: ScikitBaseEstimator | None = None,
        seed: int | None = None,
    ):
        SignalBasedAbstractMIA.__init__(self, model_wrapper)
        self._signal_extractor = signal_extractor

        # Check it predicts probability
        if attack_model_blueprint is not None and not hasattr(attack_model_blueprint, "predict_proba"):
            raise ValueError("Sklearn binary_classifier must implement 'predict_proba' method.")

        # Possibly Fitted  Attributes
        self._state: StateT | None = None
        self._attack_model_blueprint = attack_model_blueprint
        self.seed = seed

    @property
    def state(self) -> StateT:
        if self._state is None:
            raise NotFittedError(
                f"Fitted state of class {type(self).__name__} is None. MIA probably has not been fitted."
            )
        return self._state

    @property
    def is_fitted(self) -> bool:
        if self._state is None:
            return False
        try:
            check_is_fitted(self._state.binary_classifier)
        except NotFittedError:
            return False
        else:
            return True

    def _instantiate_attack_model(self) -> SklearnClassifier:
        """Clone the attack model blueprint and validate it has fit/predict_proba."""
        if self._attack_model_blueprint is not None:
            attack_model: SklearnClassifier = clone(self._attack_model_blueprint)  # type: ignore[no-untyped-call]
        else:
            attack_model: SklearnClassifier = clone(DEFAULT_BINARY_CLASSIFIER)  # type: ignore[no-untyped-call]

        seed_sklearn_estimator(cast(ScikitBaseEstimator, attack_model), self.seed)

        if not hasattr(attack_model, "fit"):
            raise ValueError("Cloned binary classifier must have a 'fit' method")
        if not hasattr(attack_model, "predict_proba"):
            raise ValueError("Sklearn binary_classifier must implement 'predict_proba' method.")
        return attack_model

    def fit_mia(self, mia_dataset: PanameDataset, dataloader_builder: DataloaderBuilder[DataT]) -> None:
        raise NotImplementedError

    def compute_mia_score(self, mia_dataset: PanameDataset, dataloader_builder: DataloaderBuilder[DataT]) -> MIAScore:
        """Compute MIA scores over the whole dataset using the fitted binary classifier.

        Acquires the target-model signals on ``mia_dataset`` via ``_acquire_signals``,
        then turns them into membership probabilities with the fitted attack model.

        Parameters
        ----------
        mia_dataset : PanameDataset
            The dataset to score.
        dataloader_builder : DataloaderBuilder[DataT]
            A callable that returns an iterable dataloader over the dataset.

        Returns
        -------
        mia_scores : np.ndarray
            A 1D array of MIA scores (membership probabilities). Shape: ``(n_samples,)``.

        Raises
        ------
        NotFittedError
            If the MIA has not been fitted yet.
        """
        if not self.is_fitted:
            raise NotFittedError(f"{self.__class__.__name__} must be fitted first.")

        signals = self._acquire_signals(mia_dataset, dataloader_builder)
        if self.state.fit_data_hash is not None and hash(signals.target_signals.tobytes()) == self.state.fit_data_hash:
            logger.warning(
                "%s is being evaluated on the same data used in fit_mia. "
                "This can cause the attack model to overfit and heavily bias the audit evaluation "
                "(for example, inflating AUC toward 1.0). Use a disjoint calibration dataset "
                "(e.g. via split_calibration_and_audit).",
                self.__class__.__name__,
            )
        return self.compute_mia_score_from_signals(
            target_signals=signals.target_signals,
            binary_classifier=self.state.binary_classifier,
        )

    def _acquire_signals(
        self, mia_dataset: PanameDataset, dataloader_builder: DataloaderBuilder[DataT]
    ) -> AttackModelSignals:
        """Acquire the raw target-model signals over the whole dataset.

        Parameters
        ----------
        mia_dataset : PanameDataset
            The dataset to compute the membership scores on.
        dataloader_builder : DataloaderBuilder[DataT]
            A callable that returns an iterable dataloader over the dataset.

        Returns
        -------
        signals : AttackModelSignals
            A NamedTuple holding the per-sample target-model signals, as produced by
            ``self._signal_extractor``. Shape of ``target_signals``: ``(n_samples, *signal_shape)``.
        """
        target_signals = [
            self._signal_extractor.extract(self._model_wrapper, batch) for batch in dataloader_builder(mia_dataset)
        ]
        # np.concatenate may yield an integer dtype when the extractor returns integer signals
        # (e.g. predicted labels), but AttackModelSignals.target_signals is typed as floating
        # (ArraySignal | ScalarSignal). Cast to float to satisfy the type contract.
        return AttackModelSignals(target_signals=np.concatenate(target_signals, axis=0).astype(np.float64))

    @staticmethod
    def compute_mia_score_from_signals(  # pylint: disable=arguments-differ
        target_signals: ArraySignal | ScalarSignal,
        binary_classifier: SklearnClassifier,
    ) -> MIAScore:
        """Compute MIA scores from precomputed target-model signals.

        Formats the target signals into a flat feature matrix and predicts the
        membership probability with the fitted binary classifier.

        Parameters
        ----------
        target_signals : np.ndarray
            Signals extracted from the target model. Shape: ``(n_samples, *signal_shape)``.
        binary_classifier : SklearnClassifier
            The fitted attack model used to score the signals.

        Returns
        -------
        mia_scores : np.ndarray
            A 1D array of MIA scores (membership probabilities). Shape: ``(n_samples,)``.
        """
        X_target = target_signals.reshape(target_signals.shape[0], -1)
        return binary_classifier.predict_proba(X_target)[:, 1]  # type: ignore


class DirectAttackModelMIA(AbstractAttackModelMIA[ModelWrapperT, DataT, LearnedMIAState]):
    r"""
    Direct Learned Membership Inference Attack.

    This attack trains a binary classifier (the attack model) directly on the
    signals produced by the target model. It requires a dataset where the
    membership status (IN or OUT) is already known for the target model.

    .. warning::
        The dataset passed to :meth:`fit_mia` must be disjoint from the audit
        evaluation dataset passed to :meth:`compute_mia_score` (e.g., via
        :func:`paname.io.dataset.split_calibration_and_audit`) to avoid
        overfitting and biased evaluation metrics (such as an AUC of 1).

    **Overview**

    While shadow attacks use shadow models to estimate how the target model
    behaves, the Direct Attack
    uses the target model itself as the source of training data for the attack
    classifier.

    It is often used in a "worst-case" auditing scenario to determine the
    maximum information leakage possible from a model's outputs (logits, loss,
    etc.) when an adversary has access to some labeled training data.

    .. note::
        **Reference:**
        This is a supervised variant of the framework introduced by:
        Shokri, R., Stronati, M., Song, C., & Shmatikov, V. (2017).
        *Membership Inference Attacks Against Machine Learning Models*.
        `IEEE S&P <https://ieeexplore.ieee.org/document/7958568>`_

    **Mathematical Principle**

    Let :math:`f` be the target model and :math:`\phi(f, x)` be the extracted
    signal. We assume access to a dataset :math:`\mathcal{D} = \{(x_i, m_i)\}`
    where :math:`m_i \in \{0, 1\}` is the true membership bit for model :math:`f`.

    The attack model :math:`A` is trained to solve:

    .. math::
       \arg\min_{A} \sum_{(x, m) \in \mathcal{D}} \text{BCE}(A(\phi(f, x)), m)

    The MIA score for a new sample :math:`x'` is the probability assigned by
    the trained classifier:

    .. math::
       S(x') = P(A(\phi(f, x')) = 1)

    **Threat Model**

    +-----------------------+-------------------------------------------------------+
    | Attribute             | Description                                           |
    +=======================+=======================================================+
    | **Knowledge**         | Semi-supervised (Requires labeled IN/OUT target data) |
    +-----------------------+-------------------------------------------------------+
    | **Signal**            | Multi-dimensional (Logits, Loss, etc.)                |
    +-----------------------+-------------------------------------------------------+
    | **Computation**       | Low (Only 1 target model; 1 attack model training)    |
    +-----------------------+-------------------------------------------------------+
    | **Data Requirements** | High (Requires ground-truth membership for fitting)   |
    +-----------------------+-------------------------------------------------------+

    Parameters
    ----------
    model_wrapper : LossModelWrapper or LogitsModelWrapper
        The target model wrapper. Capabilities must match the ``signal_extractor``.
    signal_extractor : SignalExtractor
        The strategy used to extract features (e.g.,
        :class:`~paname.signal_extraction.extractors.LogitsExtractor`).
    attack_model_blueprint : ScikitBaseEstimator, optional
        An unfitted sklearn-compatible classifier. If ``None``, a default
        RandomForestClassifier is used.
    seed : int or None, default=None
        Seed propagated to the cloned attack model.

    See Also
    --------
    :class:`paname.extraction_techniques.mia.shadow_models.attacks.attack_model.AttackModelWithShadowModelsMIA`
        The shadow-model version of this attack which does not require labeled
        target data for training.
    """

    def fit_mia(self, mia_dataset: PanameDataset, dataloader_builder: DataloaderBuilder[DataT]) -> None:
        """Compute wrapped target model signals on mia_dataset and train the binary classifier.

        This method computes signals for the (wrapped) target model on the provided dataset,
        prepares the training data (signals as features, membership as labels),
        and fits the binary classifier.

        Parameters
        ----------

        mia_dataset : PanameDataset
            Target-model samples with known membership labels for attack-model training.

        dataloader_builder : DataloaderBuilder
            The factory to create dataloaders for the dataset.

        Notes
        -----
        Membership labels must refer to the target model. The fitted attack
        model should be evaluated on a disjoint dataset (not the same samples used here).
        """

        ## Checks
        attack_model_to_train = self._instantiate_attack_model()

        ## Signals

        # Get membership and perform some assertion on balance
        membership = mia_dataset.membership
        member_ratio = np.mean(membership)
        logger.info(
            "Fitting DirectAttackModelMIA with member ratio %.2f for %d samples.",
            member_ratio,
            len(membership),
        )
        if member_ratio < 0.1 or member_ratio > 0.9:
            raise ValueError(
                f"Member ratio to fit DirectAttackModelMIA is too unbalanced. {member_ratio:.2f} below 0.1 or above 0.9"
            )

        # Compute target model signals
        target_model_signals = self._acquire_signals(mia_dataset, dataloader_builder).target_signals
        target_model_signals = target_model_signals.reshape(target_model_signals.shape[0], -1)

        # Prepare Training Data for the binary classifier
        X_train, y_train = target_model_signals, membership

        # Train the Binary classifier
        attack_model_to_train.fit(X_train, y_train)

        # Store the result in fitted state (_state not to None indicate MIA has been fitted)
        self._state = LearnedMIAState(
            binary_classifier=attack_model_to_train,
            signal_extractor=self._signal_extractor,
            fit_data_hash=hash(X_train.tobytes()),
        )
