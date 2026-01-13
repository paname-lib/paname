<!--
# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT
-->


# ADR-002: MIA Datasets : how to access raw data for attacks and type membership ?

**Status:** Accepted 
**Date:** 2025-12-15

## Context

Access to raw data is needed in perturbation based MIAs (Neighborhood attack). Also, how to encode/type membership ?

## Decision

`MIADataset` wraps a huggingface dataset (arrow dataset), with a necessary "membership" column. Huggingface dataset 
should be generic enough, and has conversions to other formats (torch, numpy ...).

## Alternatives Considered
- **Option A:** No dataset typing, just batches of preprocessed data → rejected because then we need to invert the preprocessing
to access the raw data.
- **Option B:** Rich batches, with both raw and preprocessed data in batches in cases we need the raw data. Then add as well the requirement for membership at the batch level → rejected because we anticipated that control of dataset type might be useful 
in future cases & complicated batch abstraction.

## Consequences
- Pros : 
  - more latitude for attacks, that can access 
    - raw data before preprocessing
    - preprocessing / collate logics via `dataloader_builder`
- Tradeoff we accept
  - user must provide `MIADataset`
  - user must provide `dataloader_builder` that instanciate the dataloader from the `MIADataset`
  - in the threat model, can we make the assumtion we know `dataloader_builder` ?

