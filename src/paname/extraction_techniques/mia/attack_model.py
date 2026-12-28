# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Membership inference using attack models trained on target or shadow signals."""

import logging
from dataclasses import dataclass, field
from typing import Generic, NamedTuple, TypeVar, cast

import numpy as np
from sklearn.base import BaseEstimator as SklearnBaseEstimator
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from paname.extraction_techniques.mia.base import AbstractShadowMIA, SignalBasedAbstractMIA
from paname.extraction_techniques.mia.shadow_model_pool.local_model import LocalModelShadowModelPool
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

    The container holds:

    - ``target_signals``: signals extracted from the target model over the whole dataset.
      Shape: ``(n_samples, *signal_shape)``.
    """

    target_signals: ArraySignal | ScalarSignal


@dataclass
class LearnedMIAState:
    """Base container for objects created/validated during fit_mia for learned extraction techniques."""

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
    attack_model_blueprint : SklearnBaseEstimator, optional
        An unfitted sklearn-compatible classifier (e.g., RandomForest, MLP).
        If ``None``, a default RandomForestClassifier is used.
    seed : int or None, default=None
        Seed propagated to every ``random_state`` parameter exposed by the
        cloned attack model.

    See Also
    --------
    :class:`paname.extraction_techniques.mia.lira.LiRA`
        A more advanced statistical shadow-model extraction technique.
    """

    requires_fitting: bool = True

    def __init__(
        self,
        model_wrapper: LossModelWrapper | LogitsModelWrapper | EmbeddingsModelWrapper | LossGradientModelWrapper,
        signal_extractor: SignalExtractor,
        attack_model_blueprint: SklearnBaseEstimator | None = None,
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
        """The fitted state, containing the attack model and extraction metadata.

        Raises
        ------
        sklearn.exceptions.NotFittedError
            If accessed before fitting.
        """
        if self._state is None:
            raise NotFittedError(
                f"Fitted state of class {type(self).__name__} is None. MIA probably has not been fitted."
            )
        return self._state

    @property
    def is_fitted(self) -> bool:
        """Whether the attack model has been trained.

        Returns ``True`` only if a fitted state exists *and* the stored binary
        classifier has actually been fitted; ``False`` otherwise.
        """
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

        seed_sklearn_estimator(cast(SklearnBaseEstimator, attack_model), self.seed)

        if not hasattr(attack_model, "fit"):
            raise ValueError("Cloned binary classifier must have a 'fit' method")
        if not hasattr(attack_model, "predict_proba"):
            raise ValueError("Sklearn binary_classifier must implement 'predict_proba' method.")
        return attack_model

    def fit_mia(self, mia_dataset: PanameDataset, dataloader_builder: DataloaderBuilder[DataT]) -> None:
        """Train the attack model on signals and membership labels.

        Subclasses (direct or shadow-model based) implement the concrete training
        procedure: extract the target- or shadow-model signals, build the binary
        classification dataset, and fit the attack classifier.

        Parameters
        ----------
        mia_dataset : PanameDataset
            The dataset used to fit the attack model.
        dataloader_builder : DataloaderBuilder[DataT]
            A callable that returns an iterable dataloader over the dataset.
        """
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
        with self._model_wrapper.eval() as model:
            target_signals = [self._signal_extractor.extract(model, batch) for batch in dataloader_builder(mia_dataset)]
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

    This extraction technique trains a binary classifier (the attack model) directly on the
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

    It is often used to determine the maximum information leakage possible
    from a model's outputs (logits, loss, etc.) when an adversary has access
    to some labeled training data.

    The default attack classifier used is a `RandomForestClassifier
    <https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html>`_.

    .. note::
        **Reference:**
        This is a supervised variant of the framework introduced by:
        Shokri, R., Stronati, M., Song, C., & Shmatikov, V. (2017).
        *Membership Inference Attacks Against Machine Learning Models*.
        `IEEE S&P <https://ieeexplore.ieee.org/document/7958568>`_

    **Mathematical Principle**

    Let :math:`f` be the target model and :math:`\phi(f, x)` be the extracted
    signal. We assume access to a dataset :math:`\mathcal{D} = \{(x_i, m_i)\}_{i=1}^{n}`
    where :math:`m_i \in \{0, 1\}` is the true membership bit for model :math:`f`.
    The attack dataset consists of these signals and membership labels:

    .. math::

       \mathcal{D}_{\mathrm{attack}} = \bigl(\phi(f, x_i), m_i\bigr)_{i=1}^{n}

    The attack classifier is trained on this dataset:

    .. math::

       A = \operatorname{Train}(\mathcal{D}_{\mathrm{attack}})

    The training method depends on the chosen classifier. Let :math:`A` denote
    its estimated probability of membership. The MIA score for a new sample
    :math:`x'` is:

    .. math::

       S(x') = A(\phi(f, x'))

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
    attack_model_blueprint : SklearnBaseEstimator, optional
        An unfitted sklearn-compatible classifier. If ``None``, a default
        RandomForestClassifier is used.
    seed : int or None, default=None
        Seed propagated to the cloned attack model.

    See Also
    --------
    :class:`paname.extraction_techniques.mia.attack_model.AttackModelWithShadowModelsMIA`
        The shadow-model version of this technique which does not require labeled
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


@dataclass
class AttackModelWithShadowModelsMIAState(LearnedMIAState):
    """Specific state for Shadow Attacks that also tracks the shadow pool used."""

    shadow_model_pool: LocalModelShadowModelPool


class AttackModelWithShadowModelsMIA(
    AbstractShadowMIA, AbstractAttackModelMIA[ModelWrapperT, DataT, AttackModelWithShadowModelsMIAState]
):
    r"""
    Learned Shadow-Model Membership Inference Attack.

    This method treats membership inference as a binary classification problem.
    It uses "shadow models" to simulate the target model's behavior on known
    members and non-members, creating a synthetic dataset used to train a
    meta-classifier (the attack model).

    **Overview**

    The extraction technique follows a three-stage pipeline:

    1.  **Shadow Training**: Multiple models (:math:`f'_1, f'_2, \dots`) are trained on
        subsets of a population dataset.
    2.  **Signal Extraction**: For each shadow model, we extract signals
        (e.g., logits or loss) for points used in its training (**IN**) and
        points omitted (**OUT**).
    3.  **Attack Model Training**: A binary classifier (e.g., Random Forest) is
        trained to distinguish between **IN** and **OUT** signals. At inference
        time, the target model's signal is fed into this classifier to predict
        membership probability.

    The default attack classifier used is a `RandomForestClassifier
    <https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html>`_.

    .. note::
        **Reference:**
        Shokri, R., Stronati, M., Song, C., & Shmatikov, V. (2017).
        *Membership Inference Attacks Against Machine Learning Models*.
        `IEEE S&P <https://ieeexplore.ieee.org/document/7958568>`_

    **Mathematical Principle**

    Let :math:`f` be the target model and :math:`\phi(f, x)` be the signal
    extracted from model :math:`f` on input :math:`x`. For shadow models
    :math:`f'_1, \dots, f'_N` and population samples :math:`x_1, \dots, x_n`,
    let :math:`m_{i,j}` be 1 if :math:`x_j` was in the training set of
    :math:`f'_i`, and 0 otherwise. The attack dataset consists of these
    signals and membership labels:

    .. math::

       \mathcal{D}_{\mathrm{attack}} = \bigl(\phi(f'_i, x_j), m_{i,j}\bigr)_{i=1,\ldots,N;\,j=1,\ldots,n}

    The attack classifier is trained on this dataset:

    .. math::

       A = \operatorname{Train}(\mathcal{D}_{\mathrm{attack}})

    The training method depends on the chosen classifier. Let :math:`A` denote
    its estimated probability of membership. The MIA score for a target sample
    :math:`x` is:

    .. math::

       S(x) = A(\phi(f, x))

    **Threat Model**

    +-----------------------+-------------------------------------------------------+
    | Attribute             | Description                                           |
    +=======================+=======================================================+
    | **Knowledge**         | Black-box (Logits or Loss)                            |
    +-----------------------+-------------------------------------------------------+
    | **Signal**            | Multi-dimensional (Full Logits, Top-K, or Loss)       |
    +-----------------------+-------------------------------------------------------+
    | **Computation**       | High (Requires training :math:`N` shadow models)      |
    +-----------------------+-------------------------------------------------------+
    | **Data Requirements** | High (Requires population data for shadow training)   |
    +-----------------------+-------------------------------------------------------+

    Parameters
    ----------

    model_wrapper:LossModelWrapper or LogitsModelWrapper
        The target model wrapper. Must match the capability required by `signal_extractor`.

    shadow_model_pool : LocalModelShadowModelPool
        The pool of shadow models used to generate training data for the binary classifier.

    signal_extractor : SignalExtractor
        The type of signal to extract (e.g., 'LossExtractor', 'LogitsExtractor').

    attack_model_blueprint : SklearnBaseEstimator or None, optional
        The sklearn classifier used as the attack model. If None, a default
        RandomForestClassifier is used.
    seed : int or None, default=None
        Seed propagated to the cloned attack model.
    """

    def __init__(
        self,
        model_wrapper: LossModelWrapper | LogitsModelWrapper | EmbeddingsModelWrapper | LossGradientModelWrapper,
        shadow_model_pool: LocalModelShadowModelPool,  # NOTE: for now
        signal_extractor: SignalExtractor,
        attack_model_blueprint: SklearnBaseEstimator | None = None,
        seed: int | None = None,
    ):
        AbstractAttackModelMIA.__init__(self, model_wrapper, signal_extractor, attack_model_blueprint, seed=seed)
        AbstractShadowMIA.__init__(self, model_wrapper, shadow_model_pool)

    def fit_mia(self, mia_dataset: PanameDataset, dataloader_builder: DataloaderBuilder[DataT]) -> None:
        """Compute ShadowModelPool signals and train the binary classifier.

        This method computes signals for all shadow models on the provided dataset,
        prepares the training data (signals as features, membership as labels),
        and fits the binary classifier.

        Parameters
        ----------

        mia_dataset : PanameDataset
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
        attack_model_to_train = self._instantiate_attack_model()

        # In Shadow Model Attack, the dataset on which inference is made MUST correspond to the dataset on which
        # Shadow models were trained on.
        self.shadow_model_pool.assert_same_training_dataset_size(mia_dataset)

        if isinstance(self.shadow_model_pool, LocalModelShadowModelPool):
            logger.warning(
                "Used a ShadowModelPool instantiating (already trained) models locally. "
                "Please ensure that the dataset used in AttackModelWithShadowModelsMIA is EXACTLY the one "
                "(same samples, "
                "same order) to the one that was used to train the shadow models. "
                "In order to ensure consistency between masks and attack train/test split "
                "for the underlying binary classifier. "
            )

        ## Signals

        # Compute shadow signals
        # get_signals returns a tuple of per-model signals; stack them into a
        # (n_models, n_samples, *features) array expected by
        # _prepare_shadow_binary_classification_dataset / format_shadow_signals.
        shadow_signals_per_model = self.shadow_model_pool.get_signals(
            mia_dataset, dataloader_builder, self._signal_extractor
        )
        shadow_signals = np.stack(shadow_signals_per_model, axis=0)

        # Prepare Training Data for the binary classifier
        X_train, y_train = self._prepare_shadow_binary_classification_dataset(shadow_signals)

        # Train the Binary classifier
        attack_model_to_train.fit(X_train, y_train)

        # Store the result in fitted state (_state not to None indicate MIA has been fitted)
        self._state = AttackModelWithShadowModelsMIAState(
            binary_classifier=attack_model_to_train,
            shadow_model_pool=self.shadow_model_pool,
            signal_extractor=self._signal_extractor,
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

        # Flatten on models
        X = shadow_signals.reshape(shadow_signals.shape[0] * shadow_signals.shape[1], -1)
        y = labels_matrix.flatten()

        return X, y
