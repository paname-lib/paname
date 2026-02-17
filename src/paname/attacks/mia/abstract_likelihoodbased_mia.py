import logging
from abc import ABC, abstractmethod
from typing import TypeVar

import numpy as np

from paname.attacks.mia.abstract_mia import AbstractMIA, MIAScore
from paname.attacks.mia.utils.abstract_shadow_model_pool import AbstractShadowModelPool, Signal
from paname.attacks.mia.utils.local_model_shadow_model_pool import LocalModelShadowModelPool
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extractor.base import LabelEstimator, LogitsEstimator
from paname.signal_extractor.signal import SignalType, signal_access_factory


logger = logging.getLogger(name="paname")

BatchT = TypeVar("BatchT")

"""

MIA Theory : Notes on LiRA & RMIA

Note 1 : Offline & Online

In online mode, all inference/audit samples are used in excatly half of the Shadow Model's training sets. 
In offline mode, no inference/audit samples were seen in any of the Shadow Model's training sets. 
    
LiRA : Assuming gaussianity of shadow model signal distribution : 
    - offline : Z-test (cdf) of sample signal value vs OUT signal distribution : how extreme is this sample vs the OUT distribution
    - onfline : likelihood ratio (logpdf) of sample signal value vs both IN distribution and OUT distribution. : relative distance between the IN & OUT distributions

RMIA : TODO

/!\ For now the online mode is handled only in the transductive case. In non-transductive case, it would require TrainableShadowModelPool, to train shadow model in paname.

Note 2 : regarding how to handle the Online case with RMIA/LiRA. several options considered :
    - 1. Retrain IN shadw models for each sample/batch like in the paper
    --> Original paper proposition, no pop&audit overlap, cleaner but very computationally intensive (N_Shadow * N_retraining (=N_batch or N_pop))
    - 2. Retrain In shadow models for the audit_dataset at once
    --> Factorized paper proposition, no pop&audit overlap, cleaner but more computationnally intensive (1 retraining)
    - 3. As Leakpro, assume inference/audit dataset is the same as the ShadowModelPool training dataset,
    thus in practice leading to a fallback on the OFFLINE CASE
    --> Fully factorized with a-priori of matching datasets : pop=audit. Fallback to Scikit-learn's transductive fit_predict case ?
Choice : For simplicity and ease of use we use option 3.
"""


class AbstractLikelihoodBasedMIA(AbstractMIA[BatchT], ABC):
    """Base class for shadow-model & likelihood based MIAs (LiRA, RMIA, ...).

    Factors for LiRA and RMIA :
    - Shadow model pool storage and validation
    - Online/offline mode flag
    - Target model signal acquisition (logits + labels for both)
    - fit/score guard clauses (is_fitted, online-only rejection for now)
    - compute_batch_mia_score rejection (score whole datasets only for now)
    """

    def __init__(
        self,
        estimator: LogitsEstimator,  # TODO Both Logits & Labels
        shadow_model_pool: AbstractShadowModelPool,
        online: bool = False,
    ):
        super().__init__(estimator)
        self.shadow_model_pool = shadow_model_pool
        self.online = online

        # Dynamic typing check of estimator
        self._raise_if_estimator_type_is_not(estimator, LogitsEstimator)
        self._raise_if_estimator_type_is_not(estimator, LabelEstimator)

        # Not fitted a-priori
        self.is_fitted = False
        # If a LocalShadowModelPool : already fitted by user (INTERMEDIATE use-case).
        # if isinstance(self.shadow_model_pool, LocalModelShadowModelPool):
        #    self.is_fitted = True

    def _raise_if_estimator_type_is_not(self, estimator, estimator_type):
        if not isinstance(estimator, estimator_type):
            raise TypeError(
                f"{type(self).__name__} requires an estimator that implements {estimator_type} specific method."
            )

    def _validate_shadow_pool(self, mia_dataset: MIADataset) -> None:
        """Check that the shadow model pool is compatible with the dataset.
        - Currently only supports LocalModelShadowModelPool.
        - Assert dataset consistency by checking size only

        TODO LATER: support TrainableShadowModelPool — would train shadow models here
        before validation, then proceed with the same signal acquisition flow.
        """
        if not isinstance(self.shadow_model_pool, LocalModelShadowModelPool):
            raise ValueError(
                "Only handles LocalModelShadowModelPool for now. "
                "A TrainableShadowModelPool would allow training shadow models during fit_mia/fit_predict_mia."
            )
        if len(mia_dataset) != self.shadow_model_pool.population_dataset_size:
            raise ValueError(
                "ShadowModelPool population dataset size does not match mia_dataset length. "
                f"Expected {self.shadow_model_pool.population_dataset_size}, got {len(mia_dataset)}."
            )

    def _get_target_model_signals(
        self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT], signal_type: SignalType
    ) -> Signal:
        """Extract a signal from the target model."""
        dataloader = dataloader_builder(mia_dataset)
        signal_access_fn = signal_access_factory(signal_type)
        batch_scores = [signal_access_fn(self._estimator, batch) for batch in dataloader]
        return np.concatenate(batch_scores)

    def _acquire_signals(
        self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT], transform, **transform_kwargs
    ) -> list[np.ndarray]:
        """Access all necessary signals"""

        # Acquire all signals
        shadow_logits = self.shadow_model_pool.get_signals(mia_dataset, dataloader_builder, "Logits")

        # TODO LATER : For the target model this could be done in one pass only
        target_logits = self._get_target_model_signals(mia_dataset, dataloader_builder, "Logits")
        labels = self._get_target_model_signals(mia_dataset, dataloader_builder, "Label")

        # Rescale
        rescaled_shadow_logits = np.stack(
            [transform(shadow_logits[i], labels, **transform_kwargs) for i in range(self.shadow_model_pool.n_shadow)]
        )
        target_rescaled_logits = transform(target_logits, labels, **transform_kwargs)

        return rescaled_shadow_logits, target_rescaled_logits  # type: ignore #TODO typing of shadow not clear yet

    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        raise NotImplementedError(f"{type(self).__name__} computes scores on whole datasets, not per batch.")

    @abstractmethod
    def fit_predict_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> MIAScore:
        """Fit and score on the same (population) dataset (transductive case).

        Each sample is treated as both calibration reference (z) and audit target (x).

        - Supports both (uses ShadowModelPool membership masks to split)
            - offline
            - online

        Note MIA Theory: In the LiRA & RMIA papers, dataset have no overlap. However, it is more computation efficient to build the
        ShadowModelPool at once, and not per inference sample/batch. See abstract_likelihoodbased_mia.py for details on LiRA / RMIA.
        """
        raise NotImplementedError
