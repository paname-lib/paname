# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Reference-based Membership Inference Attack using Loss."""

from typing import TypeVar

import numpy as np

from paname.extraction_techniques.mia.base import AbstractMIA
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extraction.model_wrappers.base import LossModelWrapper


BatchT = TypeVar("BatchT")
MIAScore = np.ndarray


class ReferenceLossMIA(AbstractMIA[BatchT]):
    """Reference-based Membership Inference Attack using Loss.

    This attack calculates the loss gap between a reference model and the target model. 
    It calibrates the MIA score by accounting for the intrinsic difficulty of a sample.
    
    In practice Reference based loss mia is used for LLMs, where training shadow models would be too 
    computationaly expensive.

    Parameters
    ----------
    model_wrapper : LossModelWrapper
        The target model wrapper.
    reference_model_wrapper : LossModelWrapper
        The reference model wrapper, trained on a disjoint distribution.
    """

    requires_fitting: bool = False
    _model_wrapper: LossModelWrapper

    def __init__(
        self, 
        model_wrapper: LossModelWrapper, 
        reference_model_wrapper: LossModelWrapper
    ):
        super().__init__(model_wrapper)
        self.reference_model_wrapper = reference_model_wrapper

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        # NOTE: No fitting of the reference_model for now. Could be an extension (see SPV-MIA).
        pass

    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        """Compute the reference-based MIA score using Loss.
        
        The MIA score per sample is the difference:
            MIA_score = Loss(Reference) - Loss(Target)

        Members are expected to have a lower loss on the target model than on 
        the reference model, yielding a high positive MIA score.

        Parameters
        ----------
        batch : BatchT
            The batch of data to evaluate.

        Returns
        -------
        batch_scores : np.ndarray
            A 1D array of MIA scores per input in the batch.
        """
        
        target_losses = self._model_wrapper.get_loss(batch)
        reference_losses = self.reference_model_wrapper.get_loss(batch)
        
        # Loss difference
        return reference_losses - target_losses
