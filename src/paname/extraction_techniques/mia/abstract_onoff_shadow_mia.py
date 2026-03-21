# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT
"""
Membership Inference Attack Theory: Notes on LiRA & RMIA
-------------------------------------------------------

Offline & Online Modes
~~~~~~~~~~~~~~~~~~~~~
- **Online mode**: All inference/audit samples are used in exactly half of the Shadow Model's training sets.
- **Offline mode**: No inference/audit samples were seen in any of the Shadow Model's training sets.

LiRA (Likelihood Ratio Attack)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
- **Offline**: Z-test (CDF) of sample signal value vs OUT signal distribution.
  How extreme is this sample vs the OUT distribution?
- **Online**: Likelihood ratio (logPDF) of sample signal value vs both IN and OUT distributions.
  Relative distance between the IN & OUT distributions.

RMIA
~~~~~
- TODO

Warning
~~~~~~~
- Online mode is currently only handled in the transductive case.
  In non-transductive case, it would require TrainableShadowModelPool to train shadow models in Paname.

Notes on Online Case Handling
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Several options were considered for handling the online case with RMIA/LiRA:
1. Retrain IN shadow models for each sample/batch (as in the paper).
   - No pop&audit overlap, cleaner but very computationally intensive (N_Shadow * N_retraining).
2. Retrain IN shadow models for the audit_dataset at once.
   - Factorized paper proposition, no pop&audit overlap, cleaner but more computationally intensive (1 retraining).
3. As in Leakpro, assume inference/audit dataset is the same as the ShadowModelPool training dataset.
   - Fully factorized with a-priori of matching datasets: pop=audit.
   Fallback to Scikit-learn's transductive fit_predict case.

Choice: For simplicity and ease of use, option 3 is used.
"""

import logging
from abc import ABC, abstractmethod
from typing import Generic, TypeVar

import numpy as np

from paname.extraction_techniques.mia.base import AbstractMIA, MIAScore
from paname.extraction_techniques.mia.shadow_models.base import Signal
from paname.extraction_techniques.mia.shadow_models.local_model import LocalModelShadowModelPool
from paname.io.dataset import DataloaderBuilder, MIADataset, raise_if_non_deterministic_dataloader
from paname.signal_extraction.model_wrappers.base import LogitsAndTrueLabelEstimator
from paname.signal_extraction.extractors import SignalExtractor


logger = logging.getLogger(name="paname")

BatchT = TypeVar("BatchT")


class AbstractONOFFShadowMIA(AbstractMIA[BatchT], ABC, Generic[BatchT]):
    """Base class for shadow-model & likelihood-based MIAs (LiRA, RMIA, ...).

    This class factors common logic for MIA that use shadow models and likelihood-based scoring.

    Parameters
    ----------
    estimator : LogitsAndTrueLabelEstimator
        Estimator providing logits and true labels.
    shadow_model_pool : LocalModelShadowModelPool
        Pool of shadow models for the MIA.
    online : bool, default=False
        If True, enables online mode (only supported for fit_predict).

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
        estimator: LogitsAndTrueLabelEstimator,
        shadow_model_pool: LocalModelShadowModelPool,  # NOTE: only local models handled for now
        online: bool = False,
    ):
        super().__init__(estimator)
        self.shadow_model_pool = shadow_model_pool
        self.online = online

    def _get_target_model_signals(
        self,
        mia_dataset: MIADataset,
        dataloader_builder: DataloaderBuilder[BatchT],
        signal_extractor: SignalExtractor,
    ) -> Signal:
        """Extract signals from the target model for the given dataset.

        Parameters
        ----------
        mia_dataset : MIADataset
            Dataset for membership inference.
        dataloader_builder : DataloaderBuilder[BatchT]
            Builder for data loaders.
        signal_extractor : SignalExtractor
            Extractor for the desired signal (e.g., logits, labels).

        Returns
        -------
        Signal
            Extracted signal as a numpy array.

        Notes
        -----
        - Ensures deterministic dataloader for consistency.
        - TODO Could be moved to the signal abstraction if relevant.
        """
        dataloader = dataloader_builder(mia_dataset)
        raise_if_non_deterministic_dataloader(dataloader)
        batch_scores = [signal_extractor.extract(self._estimator, batch) for batch in dataloader]
        return np.concatenate(batch_scores)

    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        """Compute membership inference score for a single batch.

        Raises
        ------
        NotImplementedError
            This method is not implemented for this class.
        """
        raise NotImplementedError(f"{type(self).__name__} computes scores on whole datasets, not per batch.")

    @abstractmethod
    def fit_compute_mia_score(
        self,
        mia_dataset: MIADataset,
        dataloader_builder: DataloaderBuilder[BatchT],
    ) -> MIAScore:
        """Fit and score on the same (population) dataset (transductive case).

        Each sample is treated as both calibration reference (z) and audit target (x).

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
        - Supports only online mode for now
        - uses ShadowModelPool membership masks to split.
        - In the LiRA & RMIA papers, datasets have no overlap. However, it is more computationally efficient
          to build the ShadowModelPool at once, and not per inference sample/batch.
        - In the offline case, it is a bit unusual: the population dataset Z = audit dataset X, which the
          ShadowModelPool was trained on. There is no extra data to audit on. Maybe it should be online only.
        """
        raise NotImplementedError
