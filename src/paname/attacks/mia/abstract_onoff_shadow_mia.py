# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""
MIA Theory : Notes on LiRA & RMIA

Note 1 : Offline & Online

In online mode, all inference/audit samples are used in exactly half of the Shadow Model's training sets.
In offline mode, no inference/audit samples were seen in any of the Shadow Model's training sets.

LiRA : Assuming gaussianity of shadow model signal distribution :
    - offline : Z-test (cdf) of sample signal value vs OUT signal distribution : how extreme is this sample vs
        the OUT distribution
    - online : likelihood ratio (logpdf) of sample signal value vs both IN distribution and OUT distribution. :
        relative distance between the IN & OUT distributions

RMIA : TODO

WARNING For now the online mode is handled only in the transductive case. In non-transductive case,
it would require TrainableShadowModelPool, to train shadow model in paname.

NOTE 2 : regarding how to handle the Online case with RMIA/LiRA. several options considered :
    - 1. Retrain IN shadow models for each sample/batch like in the paper
    --> Original paper proposition, no pop&audit overlap, cleaner but very computationally intensive
    (N_Shadow * N_retraining (=N_batch or N_pop))
    - 2. Retrain In shadow models for the audit_dataset at once
    --> Factorized paper proposition, no pop&audit overlap, cleaner but more computationally intensive (1 retraining)
    - 3. As Leakpro, assume inference/audit dataset is the same as the ShadowModelPool training dataset,
        thus in practice leading to a fallback on the OFFLINE CASE
    --> Fully factorized with a-priori of matching datasets : pop=audit. Fallback to Scikit-learn's transductive
        fit_predict case ?
Choice : For simplicity and ease of use we use option 3.
"""

import logging
from abc import ABC, abstractmethod
from typing import TypeVar

import numpy as np

from paname.attacks.mia.base import AbstractMIA, MIAScore
from paname.attacks.mia.shadow_models.base import Signal
from paname.attacks.mia.shadow_models.local_model import LocalModelShadowModelPool
from paname.io.dataset import DataloaderBuilder, MIADataset, raise_if_non_deterministic_dataloader
from paname.signal_extraction.estimators.base import LogitsAndTrueLabelEstimator
from paname.signal_extraction.extractors import SignalExtractor


logger = logging.getLogger(name="paname")

BatchT = TypeVar("BatchT")


class AbstractONOFFShadowMIA(AbstractMIA[BatchT], ABC):
    """Base class for shadow-model & likelihood based MIAs (LiRA, RMIA, ...).


    Factors for LiRA and RMIA :
    - Tags : supports_fit_predict
    - Online/offline mode flag
    - Target model signal acquisition (logits + labels for both)
    - compute_batch_mia_score rejection (score whole datasets only for now)

    NOTE: In fit_mia :
    - ShadowModelPool :
        - validate if pre-trained
        - trains if not pre-trained (not supported yet)
    - Optionally computes statistics and store them in attributes ?

        "Only handles LocalModelShadowModelPool for now. "
        "A TrainableShadowModelPool would allow training shadow models during fit_mia/fit_compute_mia_score."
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
        self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT], signal_extractor: SignalExtractor
    ) -> Signal:
        """Factorize signal extraction from the target models.
        NOTE: could be moved to the signal abstraction if relevant."""
        dataloader = dataloader_builder(mia_dataset)

        # NOTE: for consistency, but unsure this is enough (hash/index samples instead ?)
        raise_if_non_deterministic_dataloader(dataloader)

        batch_scores = [signal_extractor.extract(self._estimator, batch) for batch in dataloader]

        return np.concatenate(batch_scores)

    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        raise NotImplementedError(f"{type(self).__name__} computes scores on whole datasets, not per batch.")

    @abstractmethod
    def fit_compute_mia_score(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> MIAScore:
        """Fit and score on the same (population) dataset (transductive case).

        Each sample is treated as both calibration reference (z) and audit target (x).

        - Supports both (uses ShadowModelPool membership masks to split)
            - offline
            - online

        NOTE MIA Theory: In the LiRA & RMIA papers, dataset have no overlap. However, it is more computation efficient
        to build the ShadowModelPool at once, and not per inference sample/batch. See abstract_likelihoodbased_mia.py
        for details on LiRA / RMIA.

        TODO: Should we allow the offline case ? It is a bit weird. It means we have population dataset Z = audit
        dataset X which ShadowModelPool was trained on. But we don't have extra data to audit on.
        """
        raise NotImplementedError
