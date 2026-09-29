# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import logging
from dataclasses import dataclass
from typing import Generic, TypeVar

import numpy as np
from scipy.stats import norm
from sklearn.exceptions import NotFittedError

from paname.config import EPSILON
from paname.extraction_techniques.mia.abstract_onoff_shadow_mia import (
    AbstractONOFFShadowMIA,
)
from paname.extraction_techniques.mia.base import MIAScore
from paname.extraction_techniques.mia.shadow_models.local_model import (
    LocalModelShadowModelPool,
)
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extraction.extractors import LogitsExtractor, TrueLabelExtractor
from paname.signal_extraction.model_wrappers.base import LogitsAndTrueLabelModelWrapper
from paname.signal_extraction.signal_formatting import (
    estimate_gaussian_shadow_distribution,
    rescale_logits,
)
from paname.signal_extraction.signal_spec import SignalSpec

logger = logging.getLogger(name="paname")

BatchT = TypeVar("BatchT")


@dataclass
class LiRAState:
    """State container for LiRA after fitting.

    Attributes
    ----------
    shadow_model_pool : LocalModelShadowModelPool
        The pool of shadow models used for the MIA.
    """

    shadow_model_pool: LocalModelShadowModelPool


class LiRA(AbstractONOFFShadowMIA[BatchT], Generic[BatchT]):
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

    Attributes
    ----------
    state : LiRAState or None
        The fitted state of LiRA. None if not fitted.



    See Also
    --------
    :class:`paname.extraction_techniques.mia.abstract_onoff_shadow_mia.AbstractONOFFShadowMIA`
        The base class for shadow-model based attacks.
    """

    # Raw (cacheable) signals only: rescaling is a cheap transform applied inside
    # compute_mia_score_from_signals. target_logits and shadow_logits share the same
    # extractor applied to different models (target model vs each model of the shadow
    # pool, stacked on axis 0).
    signal_requirements = {
        "target_logits": SignalSpec(LogitsExtractor()),
        "shadow_logits": SignalSpec(LogitsExtractor(), source="shadow_pool", stack_axis=0),
        "labels": SignalSpec(TrueLabelExtractor()),
    }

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
                f"Fitted state of class {LiRAState.__name__} is None. " "MIA probably has not been fitted."
            )
        return self._state

    def fit_mia(
        self,
        mia_dataset: MIADataset,
        dataloader_builder: DataloaderBuilder[BatchT],
    ) -> None:
        """Fit the MIA using the provided dataset.

        For now with LocalModelShadowModelPool it only
        - validates the shadow model pool against the population dataset.
        - Stores the validated shadow model pool in the fitted state.

        Parameters
        ----------
        mia_dataset : MIADataset
            Dataset for membership inference.
        dataloader_builder : DataloaderBuilder[BatchT]
            Builder for data loaders.

        Notes
        -----
        It is very important to ensure consistency between user trained ShadowModelPool (LocalModelShadowModelPool
        at __init__ or eventually fit with TrainableShadowModelPool) and the shadow training dataset
        (MIADataset argument).

        For example we could save here statistics on the rescaled logits (e.g. intra/inter variance ...) that
        we could leverage to assess the ShadowModelPool relevance (distribution shift) at inference.
        """
        # Shadow Model Pool consistency checks & warnings
        self.shadow_model_pool.assert_same_training_dataset_size(mia_dataset)
        self._warn_if_local_shadow_pool()

        self._state = LiRAState(shadow_model_pool=self.shadow_model_pool)

    def compute_mia_score_from_signals(
        self,
        target_logits: np.ndarray,
        shadow_logits: np.ndarray,
        labels: np.ndarray,
        out_mask: np.ndarray | None = None,
    ) -> MIAScore:
        """Compute LiRA score from pre-computed raw signals.

        Logits are first rescaled to ``log(p_true) - log(p_wrong)``, then scored
        via Gaussian estimation of the shadow distribution.

        Parameters
        ----------
        target_logits : np.ndarray
            Raw logits from the target model. Shape: ``(n_samples, n_classes)``.
        shadow_logits : np.ndarray
            Raw logits from shadow models. Shape: ``(n_shadow, n_samples, n_classes)``.
        labels : np.ndarray
            True class labels. Shape: ``(n_samples,)``.
        out_mask : np.ndarray or None, optional
            Boolean mask selecting OUT shadow models per sample.
            Shape: ``(n_shadow, n_samples)``. If None (default, offline case),
            all models are treated as OUT. Not a signal: this is shadow pool
            metadata, only needed in the transductive online case.

        Returns
        -------
        MIAScore
            Membership inference score.

        Notes
        -----
        - Online mode uses a 2-sided test: log(P(y|IN) / P(y|OUT)) = logPDF(IN) - logPDF(OUT).
        - Offline mode uses a 1-sided test: -logCDF(y|OUT), with pr_in = 0.
        """
        if self.online and out_mask is None:
            raise ValueError(
                "Online LiRA requires out_mask (shadow-pool membership metadata). "
                "Pass out_mask=~pool.resampling_details.membership_masks_array, "
                "or instantiate with online=False."
            )
        if not self.online and out_mask is not None:
            logger.warning("out_mask provided to an offline LiRA; ignoring it.")

        if shadow_logits.ndim != 3:
            raise ValueError(f"shadow_logits must be (n_shadow, n_samples, n_classes), got {shadow_logits.shape}")
        if target_logits.shape[0] != labels.shape[0] or shadow_logits.shape[1] != labels.shape[0]:
            raise ValueError("target_logits, shadow_logits and labels disagree on n_samples")
        if out_mask is not None and out_mask.shape != shadow_logits.shape[:2]:
            raise ValueError("out_mask must have shape (n_shadow, n_samples)")

        target_rescaled_logits = rescale_logits(target_logits, labels)
        shadow_rescaled_logits = np.stack(
            [rescale_logits(shadow_logits[i], labels) for i in range(shadow_logits.shape[0])]
        )

        if self.online and out_mask is not None:
            # Online: 2-sided test, IN vs OUT
            mean_in, std_in = estimate_gaussian_shadow_distribution(shadow_rescaled_logits, mask=~out_mask)
            mean_out, std_out = estimate_gaussian_shadow_distribution(shadow_rescaled_logits, mask=out_mask)
            pr_in = norm.logpdf(target_rescaled_logits, mean_in, std_in + EPSILON)
            pr_out = norm.logpdf(target_rescaled_logits, mean_out, std_out + EPSILON)
        else:
            # Offline: 1-sided test (logCDF), all models treated as OUT
            mean_out, std_out = estimate_gaussian_shadow_distribution(shadow_rescaled_logits, mask=out_mask)
            pr_in = 0.0
            pr_out = -norm.logcdf(target_rescaled_logits, mean_out, std_out + EPSILON)

        return pr_in - pr_out

    def compute_mia_score(
        self,
        mia_dataset: MIADataset,
        dataloader_builder: DataloaderBuilder[BatchT],
    ) -> MIAScore:
        """Compute membership inference score for a non-transductive dataset.
        Requires fitting the model before.

        Parameters
        ----------
        mia_dataset : MIADataset
            Dataset for membership inference.
        dataloader_builder : DataloaderBuilder[BatchT]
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

        # Acquire raw signals (rescaling happens in compute_mia_score_from_signals)
        target_logits, shadow_logits, labels = self._acquire_raw_signals(mia_dataset, dataloader_builder)

        # All shadow models assumed to be OUT in offline case => no membership mask filtering
        return self.compute_mia_score_from_signals(target_logits, shadow_logits, labels, out_mask=None)

    def fit_compute_mia_score(
        self,
        mia_dataset: MIADataset,
        dataloader_builder: DataloaderBuilder[BatchT],
    ) -> MIAScore:
        """Fit and compute membership inference score on the same dataset (transductive).

        Parameters
        ----------
        mia_dataset : MIADataset
            Dataset for membership inference.
        dataloader_builder : DataloaderBuilder[BatchT]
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

        # Acquire raw signals (rescaling happens in compute_mia_score_from_signals)
        target_logits, shadow_logits, labels = self._acquire_raw_signals(mia_dataset, dataloader_builder)

        return self.compute_mia_score_from_signals(target_logits, shadow_logits, labels, out_mask=out_mask)
