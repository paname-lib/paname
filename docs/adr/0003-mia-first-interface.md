<!--
# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT
-->


# ADR-003: A first MIA interface (without shadow model handling)

**Status:**  Proposed
**Date:** 2026-01-13

## Context

Which interface of MIA to expose to the user, in a scikit-learn inspired fashion.

## Decision

- `fit_mia` and `compute_mia_score` take as input both a `MIADataset` and a `dataloader_builder` (preprocessing+collate logic).
- `compute_mia_score` default to iterating over `compute_batch_mia_score` (e.g. for Loss ...)


```python
class AbstractMIA(ABC, Generic[BatchT]):
    
    def __init__(self, estimator: Any):
        self._estimator = estimator

    @abstractmethod
    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        """ Fit the MIA (when relevant). """

    def compute_mia_score(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> MIAScore:
        """Computes the continuous mia score on dataset. The higher the score the higher the chance to be a member."""
        ...

    @abstractmethod
    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        """Computes mia scores for a single batch. Must return a 1D array of mia scores."""
        raise NotImplementedError
```


## Alternatives Considered
- **Option A:** Take as input only as dataset → rejected because preprocessing/collate logic should then be stored in the attack or model wrapper.
- **Option B:** Take as input only a dataloader (with rich batch) → rejected because `MIADataset` option was prefered in ADR-0002-mia-dataset.md

## Consequences
- Pros : 
  - more latitude for the attack
- Tradeoff we accept
  - fit/predict equivalent has 2 arguments instead of 1
  - requires the `MIADataset` data abstraction


