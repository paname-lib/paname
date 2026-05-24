# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

r"""Calibrated-likelihood MIA: a shadow-model attack parameterised by a strategy.

The strategy owns:
- how raw logits become a per-sample scalar signal (``signal_transform``),
- what is precomputed once on the calibration dataset (``fit``),
- how a target sample is scored against the calibration (``score``).

Concrete strategies live next door:
:mod:`paname.extraction_techniques.mia.gaussian_calibration` (LiRA-style) and
:mod:`paname.extraction_techniques.mia.ratio_calibration` (RMIA-style).

Strategy contract
-----------------
Methods consume already-acquired signals — no model wrapper, no dataset.
That makes them pure functions of numpy arrays and trivially unit-testable.

Notes on online/offline
-----------------------
- **Online**: shadow models cover both IN and OUT splits of the audit data.
- **Offline**: shadow models are all OUT of the audit data.

The ``online`` flag is owned by the strategy: scoring math differs (LiRA uses
a 2-sided likelihood ratio online, 1-sided log-CDF offline; RMIA uses all
shadows online vs. an OUT-only marginal offline).
"""

from __future__ import annotations

import logging
from abc import abstractmethod
from typing import Generic, Protocol, TypeVar, runtime_checkable

import numpy as np
from sklearn.exceptions import NotFittedError

from paname.extraction_techniques.mia.abstract_shadow_mia import AbstractShadowMIA
from paname.extraction_techniques.mia.base import MIAScore
from paname.extraction_techniques.mia.shadow_models.local_model import LocalModelShadowModelPool
from paname.io.dataset import DataloaderBuilder, MIADataset, raise_if_non_deterministic_dataloader
from paname.signal_extraction.extractors import LogitsExtractor, SignalExtractor, TrueLabelExtractor
from paname.signal_extraction.model_wrappers.base import LogitsAndTrueLabelModelWrapper


logger = logging.getLogger(name="paname")

BatchT = TypeVar("BatchT")


class CalibrationState:
    """Marker base class for strategy-specific fitted state.

    Concrete strategies subclass this with a dataclass carrying the
    information they need at score time (e.g. ``ratio_z`` for RMIA).
    LiRA has no precomputed state and uses :class:`CalibrationState` directly.
    """


@runtime_checkable
class CalibrationStrategy(Protocol):
    """Strategy interface for :class:`CalibratedLikelihoodMIA`.

    A strategy is a pure-numpy recipe: given target & shadow signals it
    produces a calibration state and a per-sample membership score.

    Attributes
    ----------
    requires_calibration_signals : bool
        If False (LiRA), :meth:`CalibratedLikelihoodMIA.fit_mia` skips signal
        acquisition on the calibration dataset and calls :meth:`fit` with
        ``None`` arguments. If True (RMIA), signals are acquired and passed in.
    online : bool
        Whether shadow models cover IN/OUT splits of the audit data.
    """

    requires_calibration_signals: bool
    online: bool

    @abstractmethod
    def signal_transform(self, logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """Map raw ``(logits, labels)`` to a 1D per-sample signal."""

    @abstractmethod
    def fit(
        self,
        target_signal: np.ndarray | None,
        shadow_signals: np.ndarray | None,
        out_mask: np.ndarray | None,
    ) -> CalibrationState:
        """Compute reusable calibration state. Args may be None when
        ``requires_calibration_signals`` is False."""

    @abstractmethod
    def score(
        self,
        target_signal: np.ndarray,
        shadow_signals: np.ndarray,
        out_mask: np.ndarray | None,
        state: CalibrationState,
    ) -> MIAScore:
        """Score audit samples against fitted calibration state."""

    def fit_and_score(
        self,
        target_signal: np.ndarray,
        shadow_signals: np.ndarray,
        out_mask: np.ndarray | None,
    ) -> tuple[CalibrationState, MIAScore]:
        """Combined fit+score for transductive runs (Z = X). Strategies may
        override to share intermediate computation; the default chains
        :meth:`fit` then :meth:`score`."""
        state = self.fit(target_signal, shadow_signals, out_mask)
        return state, self.score(target_signal, shadow_signals, out_mask, state)


class CalibratedLikelihoodMIA(
    AbstractShadowMIA[LogitsAndTrueLabelModelWrapper, BatchT],
    Generic[BatchT],
):
    """Shadow-model MIA that scores samples against a strategy-defined calibration.

    Concrete attacks (LiRA, RMIA, future variants) are produced by passing the
    matching :class:`CalibrationStrategy`. The orchestrator owns:

    1. shadow-pool validation,
    2. signal acquisition (target + shadow + labels) via deterministic
       dataloaders,
    3. dispatch to ``strategy.fit`` / ``strategy.score``.

    Parameters
    ----------
    model_wrapper : LogitsAndTrueLabelModelWrapper
        Provides logits and true labels.
    shadow_model_pool : LocalModelShadowModelPool
        Pre-trained shadow models. Only local pools are supported for now.
    calibration_strategy : CalibrationStrategy
        The recipe (Gaussian / Ratio / …) used to calibrate and score.
    name : str | None
        Human-readable label used as the result key in reports.
        Defaults to the strategy's class name.
    """

    def __init__(
        self,
        model_wrapper: LogitsAndTrueLabelModelWrapper,
        shadow_model_pool: LocalModelShadowModelPool,
        calibration_strategy: CalibrationStrategy,
        name: str | None = None,
    ):
        super().__init__(model_wrapper, shadow_model_pool)
        self._strategy = calibration_strategy
        self._state: CalibrationState | None = None
        self._name = name

    @property
    def name(self) -> str:
        return self._name or type(self._strategy).__name__

    @property
    def online(self) -> bool:
        return self._strategy.online

    @property
    def is_fitted(self) -> bool:
        return self._state is not None

    @property
    def state(self) -> CalibrationState:
        if self._state is None:
            raise NotFittedError(f"{self.name} has not been fitted.")
        return self._state

    def _get_target_signals(
        self,
        mia_dataset: MIADataset,
        dataloader_builder: DataloaderBuilder[BatchT],
        signal_extractor: SignalExtractor,
    ) -> np.ndarray:
        dataloader = dataloader_builder(mia_dataset)
        raise_if_non_deterministic_dataloader(dataloader)
        batch_scores = [signal_extractor.extract(self._model_wrapper, batch) for batch in dataloader]
        return np.concatenate(batch_scores)

    def _acquire_signals(
        self,
        mia_dataset: MIADataset,
        dataloader_builder: DataloaderBuilder[BatchT],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Acquire ``(target_signal, shadow_signals, labels)`` for one dataset.

        Returns
        -------
        target_signal : np.ndarray
            Shape ``(n_samples,)``.
        shadow_signals : np.ndarray
            Shape ``(n_shadow, n_samples)``.
        labels : np.ndarray
            Shape ``(n_samples,)``.
        """
        logits_extractor = LogitsExtractor()
        true_labels_extractor = TrueLabelExtractor()
        labels = self._get_target_signals(mia_dataset, dataloader_builder, true_labels_extractor)
        target_logits = self._get_target_signals(mia_dataset, dataloader_builder, logits_extractor)
        shadow_logits = self.shadow_model_pool.get_signals(mia_dataset, dataloader_builder, logits_extractor)

        target_signal = self._strategy.signal_transform(target_logits, labels)
        shadow_signals = np.stack(
            [self._strategy.signal_transform(shadow_logits[i], labels) for i in range(self.shadow_model_pool.n_shadow)]
        )
        return target_signal, shadow_signals, labels

    def _warn_if_local_shadow_pool(self) -> None:
        if isinstance(self.shadow_model_pool, LocalModelShadowModelPool):
            logger.warning(
                "Used a ShadowModelPool instantiating (already trained) models locally. "
                "Please ensure that the dataset used by %s (here %s) is EXACTLY the one "
                "(same samples, same order) as the one used to train the shadow models.",
                self.name,
                self.shadow_model_pool.__class__.__name__,
            )

    def fit_mia(
        self,
        mia_dataset: MIADataset,
        dataloader_builder: DataloaderBuilder[BatchT],
    ) -> None:
        """Validate the pool and (if the strategy needs it) compute calibration state."""
        self.shadow_model_pool.assert_same_training_dataset_size(mia_dataset)
        self._warn_if_local_shadow_pool()

        if self._strategy.requires_calibration_signals:
            target_signal, shadow_signals, _ = self._acquire_signals(mia_dataset, dataloader_builder)
            # In the fit_mia / compute_mia_score split, the calibration dataset is
            # treated as fully OUT of the target model.
            self._state = self._strategy.fit(target_signal, shadow_signals, out_mask=None)
        else:
            self._state = self._strategy.fit(None, None, None)

    def compute_mia_score(
        self,
        mia_dataset: MIADataset,
        dataloader_builder: DataloaderBuilder[BatchT],
    ) -> MIAScore:
        """Score an audit dataset disjoint from the population dataset (non-transductive)."""
        if not self.is_fitted:
            raise NotFittedError(f"{self.name} must be fitted first.")
        if self._strategy.online:
            raise ValueError(
                f"online=True is currently not supported in {type(self).__name__}.compute_mia_score(). "
                "Use fit_compute_mia_score() for the transductive case."
            )

        target_signal, shadow_signals, _ = self._acquire_signals(mia_dataset, dataloader_builder)
        return self._strategy.score(target_signal, shadow_signals, out_mask=None, state=self.state)

    def fit_compute_mia_score(
        self,
        mia_dataset: MIADataset,
        dataloader_builder: DataloaderBuilder[BatchT],
    ) -> MIAScore:
        """Fit and score on the same population dataset (transductive case).

        Uses the shadow pool's membership masks to derive the OUT mask, so each
        sample is calibrated against shadows that did *not* train on it.
        """
        self.shadow_model_pool.assert_same_training_dataset_size(mia_dataset)
        self._warn_if_local_shadow_pool()

        out_mask = ~self.shadow_model_pool.resampling_details.membership_masks_array
        target_signal, shadow_signals, _ = self._acquire_signals(mia_dataset, dataloader_builder)
        self._state, scores = self._strategy.fit_and_score(target_signal, shadow_signals, out_mask=out_mask)
        return scores

    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        raise NotImplementedError(f"{type(self).__name__} computes scores on whole datasets, not per batch.")
