# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Base classes for AIAAttribute inference attacks."""

from abc import ABC, abstractmethod
from typing import Generic

import numpy as np
from sklearn.exceptions import NotFittedError

from paname.io.dataset import AIADataset, DataloaderBuilder
from paname.typing import AIAAttribute, BatchT, ModelWrapperT


class AbstractAIA(ABC, Generic[ModelWrapperT, BatchT]):
    """TODO

    Parameters
    ----------

    model_wrapper : ModelWrapperT
        The target model or model wrapper which conformity we want to assess.
    """

    requires_fitting: bool = True  # Whether fit_mia is required before running compute_mia_score

    def __init__(self, model_wrapper: ModelWrapperT):
        self._model_wrapper = model_wrapper

    @property
    def is_fitted(self) -> bool:
        return False

    @abstractmethod
    def fit_aia(self, aia_dataset: AIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        """Fit the AIA.

        TODO

        Parameters
        ----------

        aia_dataset : AIADataset
            The dataset used to fit the AIA.

        dataloader_builder : DataloaderBuilder[BatchT]
            A callable that returns an iterable dataloader over the dataset.
        """
        ...

    @abstractmethod
    def compute_batch_aia_attribute(self, batch: BatchT) -> AIAAttribute:
        """TODO

        Parameters
        ----------

        batch : BatchT
            A batch of data from the dataloader.

        Returns
        -------

        batch_scores : AIAAttribute
            A 1D array of MIA scores.
        """
        raise NotImplementedError

    def compute_aia_attribute(
        self, aia_dataset: AIADataset, dataloader_builder: DataloaderBuilder[BatchT]
    ) -> AIAAttribute:
        """TODO

        Parameters
        ----------

        aia_dataset : AIADataset
            The dataset to score.

        dataloader_builder : DataloaderBuilder[BatchT]
            A callable that returns an iterable dataloader over the dataset.

        Returns
        -------

        TODO
        """

        self.sensitive_attributes = aia_dataset.sensitive_attributes #TODO best way to get the information ?

        self.sensitive_attributes_values = aia_dataset.sensitive_attributes_values #TODO best way to get the information ?
        self.y_attribute_values = aia_dataset.y_attribute_values #TODO maybe we do not need this information, might need optimisation to delete it

        # AIA must be already fitted if it requires fitting
        if self.requires_fitting and not self.is_fitted:
            raise NotFittedError(f"{self.__class__.__name__} must be fitted first.")

        # User provided dataloader builder for arrow table dataset
        dataloader = dataloader_builder(aia_dataset)

        # compute mia score for each batch separately
        batch_scores = [self.compute_batch_aia_attribute(batch) for batch in dataloader]

        # Concatenate batches
        return np.concatenate(batch_scores)
