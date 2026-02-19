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

from paname.attacks.mia.abstract_mia import AbstractMIA, MIAScore
from paname.attacks.mia.utils.abstract_shadow_model_pool import AbstractShadowModelPool, Signal
from paname.attacks.mia.utils.local_model_shadow_model_pool import LocalModelShadowModelPool
from paname.io.dataset import DataloaderBuilder, MIADataset, raise_if_non_deterministic_dataloader
from paname.signal_extractor.base import LabelEstimator, LogitsEstimator
from paname.signal_extractor.signal import SignalType, signal_access_factory
from paname.utils.tags import MIATags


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
    - Optionnaly computes statistics and store them in attributes ?
    """

    def __init__(
        self,
        estimator: LogitsEstimator,  # NOTE: Both Logits & Labels, use protocol instead ? Or build class ?
        shadow_model_pool: AbstractShadowModelPool,
        online: bool = False,
    ):
        super().__init__(estimator)
        self.shadow_model_pool = shadow_model_pool
        self.online = online

        # Dynamic typing check of estimator
        self._raise_if_estimator_type_is_not(estimator, LogitsEstimator)
        self._raise_if_estimator_type_is_not(estimator, LabelEstimator)

        # Check ShadowModelPool type
        if not isinstance(self.shadow_model_pool, LocalModelShadowModelPool):
            raise ValueError(
                "Only handles LocalModelShadowModelPool for now. "
                "A TrainableShadowModelPool would allow training shadow models during fit_mia/fit_compute_mia_score."
            )

    def _get_target_model_signals(
        self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT], signal_type: SignalType
    ) -> Signal:
        """Factorize signal extraction from the target models.
        NOTE: could be moved to the signal abstraction if relevant."""
        dataloader = dataloader_builder(mia_dataset)

        #NOTE: for consistency, but unsure this is enough (hash/index samples instead ?)
        raise_if_non_deterministic_dataloader(dataloader)

        signal_access_fn = signal_access_factory(signal_type)
        batch_scores = [signal_access_fn(self._estimator, batch) for batch in dataloader]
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

    def __paname_tags__(self) -> MIATags:
        tags = super().__paname_tags__()
        tags.requires_shadow_models = True
        tags.supports_fit_predict = True
        tags.supports_compute_mia_score_per_batch = False
        return tags

    def __paname_is_fitted__(self):
        return hasattr(self, "shadow_model_pool_")
