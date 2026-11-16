# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Membership inference using an attack model trained on shadow model signals."""

import logging
from dataclasses import dataclass

import numpy as np
from sklearn.base import BaseEstimator as ScikitBaseEstimator

from paname.extraction_techniques.mia.attack_model import AbstractAttackModelMIA, LearnedMIAState
from paname.extraction_techniques.mia.shadow_models.attacks.base import AbstractShadowMIA
from paname.extraction_techniques.mia.shadow_models.pools.local_model import LocalModelShadowModelPool
from paname.io.dataset import DataloaderBuilder, PanameDataset
from paname.signal_extraction.extractors import SignalExtractor
from paname.signal_extraction.model_wrappers.base import (
    EmbeddingsModelWrapper,
    LogitsModelWrapper,
    LossGradientModelWrapper,
    LossModelWrapper,
)
from paname.typing import DataT, ModelWrapperT


logger = logging.getLogger(__name__)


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

    The attack follows a three-stage pipeline:
    1.  **Shadow Training**: Multiple models ($f'_1, f'_2, \dots$) are trained on
        subsets of a population dataset.
    2.  **Signal Extraction**: For each shadow model, we extract signals
        (e.g., logits or loss) for points used in its training (**IN**) and
        points omitted (**OUT**).
    3.  **Attack Model Training**: A binary classifier (e.g., Random Forest) is
        trained to distinguish between **IN** and **OUT** signals. At inference
        time, the target model's signal is fed into this classifier to predict
        membership probability.

    .. note::
        **Reference:**
        Shokri, R., Stronati, M., Song, C., & Shmatikov, V. (2017).
        *Membership Inference Attacks Against Machine Learning Models*.
        `IEEE S&P <https://ieeexplore.ieee.org/document/7958568>`_

    **Mathematical Principle**

    Let $\phi(f, x)$ be the signal (e.g., logits) produced by model $f$ on input $x$.
    The attack model $A$ is trained to minimize:

    .. math::
       \mathcal{L}_A = \sum_{i, j} \text{BCE}(A(\phi(f'_i, x_j)), m_{i, j})

    where $m_{i, j} = 1$ if $x_j$ was in the training set of $f'_i$, and $0$ otherwise.
    The final membership score for a target point $x$ and target model $f$ is:

    .. math::
       S(x) = P(A(\phi(f, x)) = 1)

    **Threat Model**

    +-----------------------+-------------------------------------------------------+
    | Attribute             | Description                                           |
    +=======================+=======================================================+
    | **Knowledge**         | Black-box (Logits or Loss)                            |
    +-----------------------+-------------------------------------------------------+
    | **Signal**            | Multi-dimensional (Full Logits, Top-K, or Loss)       |
    +-----------------------+-------------------------------------------------------+
    | **Computation**       | Very High (Requires training $N$ shadow models)       |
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

    attack_model_blueprint : ScikitBaseEstimator or None, optional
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
        attack_model_blueprint: ScikitBaseEstimator | None = None,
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
