# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense


"""Base classes for two families of membership inference attacks using shadow models.

- Attack models, implemented in
  :class:`~paname.extraction_techniques.mia.shadow_models.attacks.attack_model.AttackModelWithShadowModelsMIA`,
  train a binary classifier on shadow-model signals with known membership labels,
  then apply it to target-model signals to predict membership.
- Likelihood-ratio attacks (LiRA, RMIA), based on :class:`AbstractLikelihoodRatioMIA`,
  use shadow models to estimate reference signal distributions or probabilities
  and compare them with the target model's signals to compute membership scores.

For likelihood-ratio attacks, **online** mode uses shadow models trained with each
sample being audited (IN) and others trained without it (OUT). **Offline** mode
uses only OUT shadow models for that sample.
Online mode currently requires :meth:`AbstractLikelihoodRatioMIA.fit_compute_mia_score`:
the audit dataset must match the shadow pool's population dataset, in the same order.
"""

import logging
from abc import abstractmethod
from typing import NamedTuple, cast

import numpy as np

from paname.extraction_techniques.mia.base import SignalBasedAbstractMIA
from paname.extraction_techniques.mia.shadow_models.pools.local_model import LocalModelShadowModelPool
from paname.io.dataset import DataloaderBuilder, PanameDataset, raise_if_non_deterministic_dataloader
from paname.signal_extraction.extractors import LogitsExtractor, TrueLabelExtractor
from paname.signal_extraction.model_wrappers.base import LogitsAndTrueLabelModelWrapper
from paname.typing import ArraySignal, DataT, LabelSignal, MIAScore, ModelWrapperT, SignalsT


logger = logging.getLogger(__name__)


class AbstractShadowMIA(SignalBasedAbstractMIA[ModelWrapperT, DataT, SignalsT]):
    """Abstract MIA that requires Shadow Model Pool.

    Parameters
    ----------
    model_wrapper : ModelWrapperT
        The target model or model wrapper which conformity we want to assess.
    shadow_model_pool : LocalModelShadowModelPool
        The pool of shadow models.
    """

    def __init__(
        self,
        model_wrapper: ModelWrapperT,
        shadow_model_pool: LocalModelShadowModelPool,
    ):
        SignalBasedAbstractMIA.__init__(self, model_wrapper)
        self.shadow_model_pool = shadow_model_pool


class LikelihoodRatioAttackSignals(NamedTuple):
    target_logits: ArraySignal
    shadow_logits: tuple[ArraySignal, ...]
    labels: LabelSignal


class AbstractLikelihoodRatioMIA(
    AbstractShadowMIA[LogitsAndTrueLabelModelWrapper[DataT], DataT, LikelihoodRatioAttackSignals]
):
    """Base class for likelihood-ratio MIAs using shadow models (LiRA, RMIA, ...).

    This class factors common signal extraction for attacks that compute likelihood-ratio
    scores using shadow models.

    Parameters
    ----------
    model_wrapper : LogitsAndTrueLabelModelWrapper
        ModelWrapper providing logits and true labels.
    shadow_model_pool : LocalModelShadowModelPool
        Pool of shadow models for the MIA.
    online : bool, default=False
        If True, enables online mode (only supported for fit_compute_mia_score).

    Attributes
    ----------
    shadow_model_pool : LocalModelShadowModelPool
        The pool of shadow models.
    online : bool
        Whether the MIA is in online mode.

    Notes
    -----
    - Only handles LocalModelShadowModelPool for now.
    - A TrainableShadowModelPool would allow training shadow models during fit_mia/fit_compute_mia_score.
    - In fit_mia:
        - ShadowModelPool: validate if pre-trained, train if not (not supported yet).
        - Optionally computes statistics and stores them in attributes (RMIA)
    """

    def __init__(
        self,
        model_wrapper: LogitsAndTrueLabelModelWrapper[DataT],
        shadow_model_pool: LocalModelShadowModelPool,  # NOTE: only local models handled for now
        online: bool = False,
    ):
        super().__init__(model_wrapper, shadow_model_pool)
        self.online = online
        self._state = None
        self._logits_extractor = LogitsExtractor()
        self._true_labels_extractor = TrueLabelExtractor()

    @property
    def is_fitted(self) -> bool:
        """Check if the MIA has been fitted.

        Returns
        -------
        bool
            True if fitted, False otherwise.
        """
        return self._state is not None

    def _get_labels(
        self,
        mia_dataset: PanameDataset,
        dataloader_builder: DataloaderBuilder[DataT],
        signal_extractor: TrueLabelExtractor,
    ) -> LabelSignal:
        """Extract true labels from the target model for the given dataset.

        Parameters
        ----------
        mia_dataset : MIADataset
            Dataset for membership inference.
        dataloader_builder : DataloaderBuilder[DataT]
            Builder for data loaders.
        signal_extractor : TrueLabelExtractor
            Extractor for true labels.

        Returns
        -------
        LabelSignal
            Concatenated labels in dataloader order, with one label per sample.

        Notes
        -----
        - Ensures deterministic dataloader for consistency.
        """
        dataloader = dataloader_builder(mia_dataset)
        raise_if_non_deterministic_dataloader(dataloader)
        batch_scores = [signal_extractor.extract(self._model_wrapper, batch) for batch in dataloader]
        return np.concatenate(batch_scores)

    def _get_target_model_signals(
        self,
        mia_dataset: PanameDataset,
        dataloader_builder: DataloaderBuilder[DataT],
        signal_extractor: LogitsExtractor,
    ) -> ArraySignal:
        """Extract signals from the target model for the given dataset.

        Parameters
        ----------
        mia_dataset : PanameDataset
            Dataset for membership inference.
        dataloader_builder : DataloaderBuilder[DataT]
            Builder for data loaders.
        signal_extractor : LogitsExtractor
            Extractor for logits.

        Returns
        -------
        ModelSignal
            Extracted signal as a numpy array.

        Notes
        -----
        - Ensures deterministic dataloader for consistency.
        """
        dataloader = dataloader_builder(mia_dataset)
        raise_if_non_deterministic_dataloader(dataloader)
        batch_scores = [signal_extractor.extract(self._model_wrapper, batch) for batch in dataloader]
        return np.concatenate(batch_scores)

    def _acquire_signals(
        self,
        mia_dataset: PanameDataset,
        dataloader_builder: DataloaderBuilder[DataT],
    ) -> LikelihoodRatioAttackSignals:
        """Extract raw (cacheable) signals from target and shadow models.

        Attack-specific transforms (LiRA logit rescaling, RMIA confidences) are applied
        downstream.

        Parameters
        ----------
        mia_dataset : PanameDataset
            Dataset for membership inference.
        dataloader_builder : DataloaderBuilder[DataT]
            Builder for data loaders.

        Returns
        -------
        target_logits : np.ndarray
            logits from the target model. Shape: ``(n_samples, n_classes)``.
        shadow_logits : tuple[np.ndarray]
            logits from shadow models, one array per shadow model.
            Each element shape: ``(n_samples, n_classes)``.
        labels : np.ndarray
            True class labels. Shape: ``(n_samples,)``.

        Notes
        -----
        - We use self.shadow_model_pool (not self._state.shadow_model_pool)
        """
        labels = self._get_labels(mia_dataset, dataloader_builder, self._true_labels_extractor)
        target_logits = self._get_target_model_signals(mia_dataset, dataloader_builder, self._logits_extractor)
        shadow_logits = self.shadow_model_pool.get_signals(mia_dataset, dataloader_builder, self._logits_extractor)
        return LikelihoodRatioAttackSignals(target_logits, cast(tuple[ArraySignal, ...], shadow_logits), labels)

    @abstractmethod
    def fit_compute_mia_score(
        self,
        mia_dataset: PanameDataset,
        dataloader_builder: DataloaderBuilder[DataT],
    ) -> MIAScore:
        """Fit and score on the same (population) dataset (transductive case).

        Each sample is treated as both calibration reference (z) and audit target (x).

        Parameters
        ----------
        mia_dataset : PanameDataset
            Dataset for membership inference.
        dataloader_builder : DataloaderBuilder[BatchT]
            Builder for data loaders.

        Returns
        -------
        MIAScore
            Membership inference score.

        Notes
        -----
        - uses ShadowModelPool membership masks to split.
        - In the LiRA & RMIA papers, datasets have no overlap. However, it is more computationally efficient
          to build the ShadowModelPool at once, and not per inference sample/batch.
        - In the offline case, it is a bit unusual: the population dataset Z = audit dataset X, which the
          ShadowModelPool was trained on. There is no extra data to audit on. Maybe it should be online only.
        """
        raise NotImplementedError

    def _warn_if_local_shadow_pool(self):
        if isinstance(self.shadow_model_pool, LocalModelShadowModelPool):
            logger.warning(
                "Used a ShadowModelPool instantiating (already trained) models locally. "
                "Please ensure that the dataset used in LiRA/RMIA (here %s) "
                "is EXACTLY the one (same samples, "
                "same order) as the one used to train the shadow models. "
                "This ensures consistency between masks and MIA train/test split.",
                self.__class__.__name__,
            )
