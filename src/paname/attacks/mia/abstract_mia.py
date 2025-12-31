# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import itertools
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, Generic, TypeVar

from torch.utils.data import DataLoader

from paname.io.dataset import DataloaderBuilder, MIADataset


MIAScore = Sequence[float]
BatchT = TypeVar("BatchT")


class AbstractMIA(ABC, Generic[BatchT]):
    """

    Different flavors of MIAs :
    - Reference-free vs Reference-based attacks
      - If reference-based (e.g.  LLM Reference loss MIA, SPV-MIA) : requires target model "Trainer"
        - Shadow model typically mean training several models (e.g. Shadow, RMIA, Reference)
    Solution : Trainer object, to be passed in __init__ (or possibly fit_mia but might also be needed in compute_mia_score).

    - Perturbation-free vs Perturbation-based
      - If perturbation-based (e.g. Neighbor, RAMIA) : requires access to original data before preprocessing/batching
    Solutions :
      - differente signature for fit : fit_mia(dataloader) & fit_mia_from_dataset(datasset, dataloader_builder)
      - rich batch that include raw data + perturbation function (neighbor generation) + original preprocessing function
          /!\ Might need sub-batching if e.g. 10 neighbor per sample

    - Model Signal Access (e.g. label-only, logits, gradients)
    Solution : handled by paname.estimator inheritance (ex : LossEstimator, LogitsEstimator), typing of model in __init__
    #TODO is this enough for the threat model ?

    - Output types : likelihood ratio (RMIA), probability (attack model MIA), score (loss)
    Solution : for now we output a scalar score in all cases. Separate typing might not be needed.

    - Offline and/or Online
      - Offline : model fitting happens during fit_mia (or possibly __init__)
      - Online : model fitting happens during compute_mia_score
    Solution : Trainer in __init__ ("Trainer" can be needed in both fit/compute_mia_score, )

    - Requires a fit (Stateful) or not (Stateless)

    - Budget
      - Query budget


    Utils
    - Resampling utils (e.g. for RMIA)

    # TODO Add indices to batches ?
    """

    def __init__(self, estimator: Any):
        self._estimator = estimator

    @property
    def requires_fitting(self) -> bool:
        """
        Override this in subclass if the attack needs to be fitted.
        Exemple : RMIA, LIRA, SPV-MIA, Reference-Based Model.
        """
        return False

    def fit_mia_2(self, dataloader: DataLoader):
        """
        Default no-op fit. Overridden by stateful attacks (Shadow, LiRA, RMIA).
        """
        if not self.requires_fitting:
            # Optionally log: "Attack is stateless, skipping fit."
            self._is_fitted = True
            return

    def fit_mia(self, dataloader: DataLoader) -> None:
        """
        Fit MIA directly from dataloader in the cases where original data is not required at training time.
        Example : RMIA, LIRA.

        # TODO neighborhood case is not handled for now. It requires access to raw/original data. Either via
        - fit_mia_from_dataset(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        - rich batch (preprocessed + raw)
        """
        raise NotImplementedError("Stateful attacks must implement fit_mia.")

    ## Compute MIA scores methods

    @abstractmethod
    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        """
        Default behaviour is to compute directly a mia score per batch.
        """
        raise NotImplementedError

    def compute_mia_score(self, dataloader: DataLoader):
        """
        By default, MIAs compute mia score for each batch separately.
        Example : Loss-MIA.

        # TODO neighborhood case is not handled for now. It requires access to raw/original data. Either via
        - compute_mia_score_from_dataset(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        - rich batch (preprocessed + raw)
        """
        all_batch_mia_score: list[MIAScore] = []
        for batch in dataloader:
            all_batch_mia_score.append(self.compute_batch_mia_score(batch))

        # Return concatenation
        return list(itertools.chain.from_iterable(all_batch_mia_score))
