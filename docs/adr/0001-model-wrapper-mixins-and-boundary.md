<!--
# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT
-->


# ADR-001: Model Wrapper Mixins

**Status:** Accepted
**Date:** 2025-12-15

## Context

Decouple attack logic from model signal extraction. Attack need to access signals (Logits, Loss, Gradients ...)
being agnostic of the target model, backend, ml-task...

## Decision

- Paname provides (ART-like) Mixins for typing & compatibility checks (`LossEstimator`, `LogitsEstimator` ...)
  - Attack rely on Mixin typing : e.g. LossMIA requires a LossEstimator
- A wrapper derive from Mixins, holds the model (self.model) and exposes signal methods (`get_loss`, `get_logits`)
  - signal methods take as input already-preprocessed batches (preprocessing/collate logic is in the `dataloader_builder`)
  - Coverage : Paname will provide native wrappers for common cases. User may need to build its own if not natively covered.

## Alternatives Considered
- **Option A:** Protocols instead of Mixins for typing → rejected because it breaks later at runtime, while mixins ensure clearer 
contract with user that it has to implement the method for the wrapper (`get_loss`, `get_logits` ...).
- **Option B:** Preprocessing in wrapper → rejected because we want the signal computation to be on batches.

## Consequences
- Pros : 
  - wrapper is lightweight : signal computation only (no the preprocessing)
- Tradeoff we accept
  - preprocessing/collate logic in a `dataloader_builder` object

