# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Likelihood Ratio Attack (LiRA) for Membership Inference.

This module provides :class:`LiRA`, a state-of-the-art parametric MIA that runs
a statistical test on the target model's rescaled logits, calibrated against a
pool of shadow models, to decide whether a sample was part of the training set.
"""

import logging
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm
from sklearn.exceptions import NotFittedError

from paname.config import EPSILON
from paname.extraction_techniques.mia.likelihood_ratio import AbstractLikelihoodRatioMIA
from paname.extraction_techniques.mia.shadow_model_pool.local_model import LocalModelShadowModelPool
from paname.io.dataset import DataloaderBuilder, PanameDataset
from paname.signal_extraction.model_wrappers.base import LogitsAndTrueLabelModelWrapper
from paname.typing import ArraySignal, DataT, LabelSignal, MIAScore


logger = logging.getLogger(__name__)


@dataclass
class LiRAState:
    """State container for LiRA after fitting.

    The container holds:

    - ``shadow_model_pool``: the pool of shadow models used for the MIA.
    """

    shadow_model_pool: LocalModelShadowModelPool


class LiRA(AbstractLikelihoodRatioMIA[DataT]):
    r"""
    Likelihood Ratio Attack (LiRA) for Membership Inference.

    LiRA is a state-of-the-art Membership Inference Attack (MIA) that performs a
    parametric statistical test to determine if a specific data point was used
    during a model's training.

    **Overview**

    Unlike standard shadow attacks that train a global classifier, LiRA calibrates
    the model's output for each specific sample. It assumes that for any sample
    :math:`x`, the model's confidence (logits) follows a Gaussian distribution.
    By training multiple shadow models, LiRA estimates the distribution of logits
    when the sample is **OUT** of the training set (and optionally when it is **IN**).

    .. note::
        **Reference:**
        Carlini, N., Chien, S., Naseri, M., Song, S., Terzis, A., & Tramer, F. (2022).
        *Membership Inference Attacks From First Principles*.
        `arXiv:2112.03570 <https://arxiv.org/abs/2112.03570>`_

    **Mathematical Principle**

    1. **Logit Rescaling**: To handle high-confidence predictions, logits :math:`z` are
       rescaled to a more Gaussian-like distribution:

       .. math::
          \phi(z, y) = \log\left(\frac{e^{z_y}}{\sum_{i \neq y} e^{z_i}}\right)

    2. **Score Computation (Offline)**:
       Estimates :math:`\mathcal{N}(\mu_{out}, \sigma_{out}^2)` from shadow models that
       did not see the target sample. The score is the negative log-survival function:

       .. math::
          \text{score} = -\log(1 - \text{CDF}_{\mu_{out}, \sigma_{out}}(\phi_{target}))

    3. **Score Computation (Online)**:
       Estimates both :math:`\mathcal{N}_{in}` and :math:`\mathcal{N}_{out}`. The score is
       the log-likelihood ratio:

       .. math::
          \text{score} = \log P(\phi | \mathcal{N}_{in}) - \log P(\phi | \mathcal{N}_{out})


    **Threat Model**

    +-----------------------+-------------------------------------------------------+
    | Attribute             | Description                                           |
    +=======================+=======================================================+
    | **Knowledge**         | Black-box (Logits required)                           |
    +-----------------------+-------------------------------------------------------+
    | **Signal**            | Rescaled Logits                                       |
    +-----------------------+-------------------------------------------------------+
    | **Computation**       | High (:math:`N` shadow models training)               |
    +-----------------------+-------------------------------------------------------+
    | **Data Requirements** | Population data similar to target training data       |
    +-----------------------+-------------------------------------------------------+

    Parameters
    ----------
    model_wrapper : LogitsAndTrueLabelModelWrapper
        ModelWrapper providing logits and true labels.
    shadow_model_pool : LocalModelShadowModelPool
        Pool of shadow models for the MIA.
    online : bool, default=False
        If True, enables online mode (only supported for fit_compute_mia_score).

    See Also
    --------
    :class:`paname.extraction_techniques.mia.likelihood_ratio.AbstractLikelihoodRatioMIA`
        The base class for shadow-model based extraction techniques.
    """

    def __init__(
        self,
        model_wrapper: LogitsAndTrueLabelModelWrapper,
        shadow_model_pool: LocalModelShadowModelPool,
        online: bool = False,
    ):
        super().__init__(model_wrapper, shadow_model_pool, online)
        self._state: LiRAState | None = None

    @property
    def state(self) -> LiRAState:
        """Get the fitted state of the MIA. Raise at runtime if None.

        Returns
        -------
        LiRAState
            The fitted state.

        Raises
        ------
        NotFittedError
            If the MIA has not been fitted.
        """
        if self._state is None:
            raise NotFittedError(
                f"Fitted state of class {LiRAState.__name__} is None. MIA probably has not been fitted."
            )
        return self._state

    def fit_mia(
        self,
        mia_dataset: PanameDataset,
        dataloader_builder: DataloaderBuilder[DataT],
    ) -> None:
        """Fit the MIA using the provided dataset.

        For now with LocalModelShadowModelPool it only
        - validates the shadow model pool against the population dataset.
        - Stores the validated shadow model pool in the fitted state.

        Parameters
        ----------
        mia_dataset : PanameDataset
            Dataset for membership inference.
        dataloader_builder : DataloaderBuilder[DataT]
            Builder for data loaders.

        Notes
        -----
        It is very important to ensure consistency between user trained ShadowModelPool (LocalModelShadowModelPool
        at __init__ or eventually fit with TrainableShadowModelPool) and the shadow training dataset
        (PanameDataset argument).

        For example we could save here statistics on the rescaled logits (e.g. intra/inter variance ...) that
        we could leverage to assess the ShadowModelPool relevance (distribution shift) at inference.
        """
        # Shadow Model Pool consistency checks & warnings
        self.shadow_model_pool.assert_same_training_dataset_size(mia_dataset)
        self._warn_if_local_shadow_pool()

        self._state = LiRAState(shadow_model_pool=self.shadow_model_pool)

    @staticmethod
    def _rescale_logits(logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """Rescale logits to ``log(p_true) - log(p_wrong)``.

        Converts raw logits into a scalar signal per sample that measures how much
        the model favours the true class over all other classes.

        Parameters
        ----------
        logits : np.ndarray
            Raw model logits. Shape: ``(n_samples, n_classes)`` or
            ``(n_samples, 1)`` for binary classification.
        labels : np.ndarray
            True class indices. Shape: ``(n_samples,)``.

        Returns
        -------
        np.ndarray
            Rescaled logits. Shape: ``(n_samples,)``.
        """
        labels = np.asarray(labels, dtype=int)

        if logits.ndim == 1 or logits.shape[1] == 1:
            p_pos = 1 / (1 + np.exp(-logits.ravel()))
            predictions = np.stack([1 - p_pos, p_pos], axis=1)
        else:
            shifted = logits - np.max(logits, axis=1, keepdims=True)
            predictions = np.exp(shifted)
            predictions = predictions / np.sum(predictions, axis=1, keepdims=True)

        n = predictions.shape[0]
        predictions = predictions.copy()
        y_true = predictions[np.arange(n), labels]
        predictions[np.arange(n), labels] = 0
        y_wrong = np.sum(predictions, axis=1)

        return np.log(y_true + EPSILON) - np.log(y_wrong + EPSILON)

    @staticmethod
    def _estimate_gaussian_shadow_distribution(
        shadow_scores: np.ndarray, mask: np.ndarray | None, lira_fix_var_threshold: int = 64
    ) -> tuple[np.ndarray, np.ndarray]:
        """Estimate per-sample Gaussian parameters from shadow model scores.

        Parameters
        ----------
        shadow_scores : np.ndarray
            Rescaled logits from shadow models. Shape: ``(n_shadow, n_samples)``.
        mask : np.ndarray or None
            Boolean mask selecting which shadow models contribute per sample.
            Shape: ``(n_shadow, n_samples)``. If None, all models are used
            (OUT-only / non-transductive case).
        lira_fix_var_threshold : int, default=64
            Below this number of shadow models, variance is computed globally
            (pooled across all samples) instead of per-sample, because low shadow
            count makes per-sample variance unreliable. See LiRA paper for details.

        Returns
        -------
        mean : np.ndarray
            Per-sample mean. Shape: ``(n_samples,)``.
        std : np.ndarray
            Per-sample standard deviation. Shape: ``(n_samples,)``.

        Raises
        ------
        ValueError
            If any sample has zero contributing shadow models for the requested
            split (IN/OUT).
        """
        n_shadow, n_samples = shadow_scores.shape

        if mask is None:
            mean = np.mean(shadow_scores, axis=0)
            if n_shadow >= lira_fix_var_threshold:
                std = np.std(shadow_scores, axis=0)
            else:
                std = np.full(n_samples, np.std(shadow_scores))
            return mean, std

        count = np.sum(mask, axis=0)
        if np.any(count == 0):
            raise ValueError(
                "Invalid shadow membership mask: at least one sample has zero contributing shadow models "
                "for the requested split (IN/OUT), cannot estimate gaussian distribution."
            )
        mean_score = np.sum(shadow_scores * mask, axis=0) / count

        if n_shadow >= lira_fix_var_threshold:
            var_score = np.sum(((shadow_scores - mean_score) ** 2) * mask, axis=0) / count
            std_score = np.sqrt(var_score)
        else:
            residuals = (shadow_scores - mean_score) * mask
            var_score = np.sum(residuals**2) / np.sum(mask)
            std_score = np.full(n_samples, np.sqrt(var_score))

        return mean_score, std_score

    @staticmethod
    def compute_mia_score_from_signals(  # pylint: disable=arguments-differ
        target_logits: ArraySignal,
        shadow_logits: tuple[ArraySignal, ...],
        labels: LabelSignal,
        online: bool,
        out_mask: np.ndarray | None = None,
    ) -> MIAScore:
        """Compute LiRA score from pre-computed signals.

        Parameters
        ----------
        target_logits : ArraySignal
            logits from the target model. Shape: ``(n_samples, n_classes)``.
        shadow_logits : tuple[ArraySignal, ...]
            logits from shadow models. Shape: ``(n_shadow, n_samples, n_classes)``.
        labels : LabelSignal
            True class labels. Shape: ``(n_samples,)``.
        online : bool, default=False
            Whether to compute the online version of the score (using IN and OUT distributions).
            If False, only the OUT distribution is used.
        out_mask : np.ndarray or None, optional
            Boolean mask selecting OUT shadow models per sample.
            Shape: ``(n_shadow, n_samples)``. If None (default, offline case), all models
            are treated as OUT. Required when ``online=True``. This is shadow-pool
            metadata rather than a model signal; it can also select OUT models in
            the transductive offline case.

        Returns
        -------
        MIAScore
            Membership inference score.

        Raises
        ------
        ValueError
            If ``online=True`` and ``out_mask`` is not provided.

        Notes
        -----
        - Online mode uses a 2-sided test: log(P(y|IN) / P(y|OUT)) = logPDF(IN) - logPDF(OUT).
        - Offline mode uses a 1-sided test: -logCDF(y|OUT), with pr_in = 0.
        """
        if online and out_mask is None:
            raise ValueError("out_mask is required when online=True.")

        target_rescaled_logits = LiRA._rescale_logits(target_logits, labels)
        shadow_rescaled_logits = np.stack(
            [LiRA._rescale_logits(shadow_logits[i], labels) for i in range(len(shadow_logits))]
        )

        if online and out_mask is not None:
            # Online: 2-sided test, IN vs OUT
            mean_in, std_in = LiRA._estimate_gaussian_shadow_distribution(shadow_rescaled_logits, mask=~out_mask)
            mean_out, std_out = LiRA._estimate_gaussian_shadow_distribution(shadow_rescaled_logits, mask=out_mask)
            pr_in = norm.logpdf(target_rescaled_logits, mean_in, std_in + EPSILON)
            pr_out = norm.logpdf(target_rescaled_logits, mean_out, std_out + EPSILON)
        else:
            # Offline: 1-sided test (logCDF), all models treated as OUT
            mean_out, std_out = LiRA._estimate_gaussian_shadow_distribution(shadow_rescaled_logits, mask=out_mask)
            pr_in = 0.0
            pr_out = -norm.logcdf(target_rescaled_logits, mean_out, std_out + EPSILON)

        return pr_in - pr_out

    def compute_mia_score(
        self,
        mia_dataset: PanameDataset,
        dataloader_builder: DataloaderBuilder[DataT],
    ) -> MIAScore:
        """Compute membership inference score for a non-transductive dataset.
        Requires fitting the model before.

        Parameters
        ----------
        mia_dataset : PanameDataset
            Dataset for membership inference.
        dataloader_builder : DataloaderBuilder[DataT]
            Builder for data loaders.

        Returns
        -------
        MIAScore
            Membership inference score.

        Raises
        ------
        ValueError
            If online mode is enabled.
        NotFittedError
            If the MIA has not been fitted.

        Notes
        -----
        - Only offline mode is supported.
        - All shadow models are treated as OUT (not trained on audit data).
        - Uses a one-sided likelihood test.
        """

        # In the classical "predict" case, LiRA needs to have been fitted first
        if not self.is_fitted:
            raise NotFittedError(f"{self.__class__.__name__} must be fitted first.")

        # Online case not handled for now (needs TrainableShadowModelPool not yet implemented)
        if self.online:
            raise ValueError(
                "online=True is currently not supported in compute_mia_score(). "
                "Use fit_compute_mia_score() for the transductive case."
            )

        # Acquire raw signals
        target_logits, shadow_logits, labels = self._acquire_signals(mia_dataset, dataloader_builder)

        # All shadow models assumed to be OUT in offline case => no membership mask filtering
        return self.compute_mia_score_from_signals(
            target_logits, shadow_logits, labels, online=self.online, out_mask=None
        )

    def fit_compute_mia_score(
        self,
        mia_dataset: PanameDataset,
        dataloader_builder: DataloaderBuilder[DataT],
    ) -> MIAScore:
        """Fit and compute membership inference score on the same dataset (transductive).

        Parameters
        ----------
        mia_dataset : PanameDataset
            Dataset for membership inference.
        dataloader_builder : DataloaderBuilder[DataT]
            Builder for data loaders.

        Returns
        -------
        MIAScore
            Membership inference score.

        Notes
        -----
        - In offline mode, uses a one-sided test (OUT models only).
        - In online mode, uses a two-sided test (IN vs OUT).
        """

        # In fit/predict (transductive mode) we assume input mia_dataset is the one that was used to train shadow models
        self.fit_mia(mia_dataset, dataloader_builder)

        out_mask = ~self.shadow_model_pool.resampling_details.membership_masks_array

        # Acquire raw signals (rescaling happens inside compute_mia_score_from_signals)
        target_logits, shadow_logits, labels = self._acquire_signals(mia_dataset, dataloader_builder)

        return self.compute_mia_score_from_signals(
            target_logits, shadow_logits, labels, out_mask=out_mask, online=self.online
        )
