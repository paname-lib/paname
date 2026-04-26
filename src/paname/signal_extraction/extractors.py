# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""SignalExtractor — extract, cache, and read back model signals.

Each extractor encapsulates a single signal type:
- ``_compute_live(wrapper, batch)``: pull the signal from a wrapper.
- ``_to_columns(signals)``: lay it out as HF Dataset columns for on-disk caching.
- ``_read_cached(batch)``: parse it back from a (collated) cached batch.

``extract`` short-circuits the live computation when the cached column is
already present in the batch. ``precompute`` runs ``Dataset.map`` once with
a stable cache key built from a caller-provided ``fingerprint_seed`` and the
extractor's ``name``.

Extractors with ``name = None`` are non-cacheable (live forward pass every
call) — that's the legacy behavior preserved for label/logits/gradient
extractors used by shadow models.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from typing import Any, Generic, TypeVar

import numpy as np
import torch
from datasets import Dataset

from paname.signal_extraction.model_wrappers.base import (
    CausalProbsModelWrapper,
    LogitsAndTrueLabelModelWrapper,
    LogitsModelWrapper,
    LossGradientModelWrapper,
    LossModelWrapper,
    PredictedLabelModelWrapper,
    TextGenerationWrapper,
    TrueLabelModelWrapper,
)


BatchT = TypeVar("BatchT")
ModelWrapperT = TypeVar("ModelWrapperT")


class SignalExtractor(ABC, Generic[BatchT, ModelWrapperT]):
    """Encapsulates how to extract, cache, and read a single signal."""

    name: str | None = None  # column name in the cached dataset; None = not cacheable

    def extract(self, model_wrapper: ModelWrapperT, batch: BatchT) -> Any:
        """Return the signal — from the cached column if present, else live."""
        if self.name is not None and isinstance(batch, dict) and self.name in batch:
            return self._read_cached(batch)
        return self._compute_live(model_wrapper, batch)

    @abstractmethod
    def _compute_live(self, model_wrapper: ModelWrapperT, batch: BatchT) -> Any: ...

    def _to_columns(self, signals: Any) -> dict[str, list]:
        """Lay a batch's signals out as HF Dataset column updates. Override to enable caching."""
        raise NotImplementedError(f"{type(self).__name__} does not support caching (no _to_columns).")

    def _read_cached(self, batch: Any) -> Any:
        """Parse the signal back from a cached (collated) batch. Override to enable caching."""
        raise NotImplementedError(f"{type(self).__name__} does not support caching (no _read_cached).")

    def precompute(
        self,
        dataset: Dataset,
        model_wrapper: ModelWrapperT,
        *,
        fingerprint_seed: str,
        batch_size: int = 8,
    ) -> Dataset:
        """Attach the cached column to ``dataset``. Idempotent across runs."""
        if self.name is None:
            return dataset
        if self.name in dataset.column_names:
            return dataset

        fp = hashlib.sha256(f"{fingerprint_seed}|{self.name}".encode()).hexdigest()[:16]

        def _map_fn(batch):
            return self._to_columns(self._compute_live(model_wrapper, batch))

        inner_model = getattr(model_wrapper, "model", None)
        was_training = getattr(inner_model, "training", False)
        if inner_model is not None:
            inner_model.eval()
        try:
            with torch.no_grad():
                return dataset.map(
                    _map_fn,
                    batched=True,
                    batch_size=batch_size,
                    new_fingerprint=fp,
                    desc=f"precompute[{self.name}]",
                )
        finally:
            if was_training and inner_model is not None:
                inner_model.train()


## ---------------------------------------------------------
## Batch Data (not cacheable — pure data accessors)
## ---------------------------------------------------------


class TrueLabelExtractor(SignalExtractor[BatchT, TrueLabelModelWrapper]):
    def _compute_live(self, model_wrapper: TrueLabelModelWrapper, batch: BatchT) -> np.ndarray:
        return model_wrapper.get_true_labels(batch)


class PredictedLabelExtractor(SignalExtractor[BatchT, PredictedLabelModelWrapper]):
    def _compute_live(self, model_wrapper: PredictedLabelModelWrapper, batch: BatchT) -> np.ndarray:
        return model_wrapper.get_predicted_labels(batch)


## ---------------------------------------------------------
## Raw Signals
## ---------------------------------------------------------


class LossExtractor(SignalExtractor[BatchT, LossModelWrapper]):
    name = "loss"

    def _compute_live(self, model_wrapper: LossModelWrapper, batch: BatchT) -> np.ndarray:
        return np.asarray(model_wrapper.get_loss(batch), dtype=np.float32)

    def _to_columns(self, signals: np.ndarray) -> dict[str, list]:
        out: dict[str, list] = {}
        out["loss"] = np.asarray(signals, dtype=np.float32).tolist()
        return out

    def _read_cached(self, batch: dict) -> np.ndarray:
        v = batch["loss"]
        if isinstance(v, torch.Tensor):
            return v.detach().cpu().float().numpy()
        return np.asarray(v, dtype=np.float32)


class LogitsExtractor(SignalExtractor[BatchT, LogitsModelWrapper]):
    # Caching opt-out: full logits are typically TB-scale for LLMs.
    def _compute_live(self, model_wrapper: LogitsModelWrapper, batch: BatchT) -> np.ndarray:
        return model_wrapper.get_logits(batch)


class LastLayerGradientExtractor(SignalExtractor[BatchT, LossGradientModelWrapper]):
    def _compute_live(self, model_wrapper: LossGradientModelWrapper, batch: BatchT) -> np.ndarray:
        # Raw last layer gradient shape: (batch_size, out_classes, in_features_last_layer)
        return model_wrapper.get_loss_gradient_wrt_last_layer(batch)


class TokenLogprobsExtractor(SignalExtractor[BatchT, CausalProbsModelWrapper]):
    """Per-token realised log-probs for causal LMs. Stored as ragged float32 lists."""

    name = "token_logprobs"

    def _compute_live(self, model_wrapper: CausalProbsModelWrapper, batch: BatchT) -> list[np.ndarray]:
        return model_wrapper.get_causal_probs(batch)

    def _to_columns(self, signals: list[np.ndarray]) -> dict[str, list]:
        out: dict[str, list] = {}
        out["token_logprobs"] = [np.asarray(r, dtype=np.float32).tolist() for r in signals]
        return out

    def _read_cached(self, batch: dict) -> list[np.ndarray]:
        v = batch["token_logprobs"]
        # Collated either as list[np.ndarray] (signal_aware_collate) or list[list]
        # (HF Dataset native batched access).
        return [np.asarray(row, dtype=np.float32) for row in v]


class TextGenerationExtractor(SignalExtractor[BatchT, TextGenerationWrapper]):
    def extract(  # type: ignore
        self,
        model_wrapper: TextGenerationWrapper,
        num_samples: int,
        max_new_tokens: int,
        initial_temp: float,
        top_k: int,
        batch: BatchT | None = None,
        final_temp: float | None = None,
    ) -> list[str]:
        return model_wrapper.generate_text(batch, num_samples, max_new_tokens, initial_temp, final_temp, top_k)

    def _compute_live(self, model_wrapper: TextGenerationWrapper, batch: BatchT) -> list[str]:  # pragma: no cover
        raise NotImplementedError("Use extract() with generation kwargs.")


## ---------------------------------------------------------
## Combined Signals
## ---------------------------------------------------------


class TrueClassLogitExtractor(SignalExtractor[BatchT, LogitsAndTrueLabelModelWrapper]):
    """Extracts the logits corresponding to the true labels.
    Used for both RMIA & LiRA."""

    def _compute_live(self, model_wrapper: LogitsAndTrueLabelModelWrapper, batch: BatchT) -> np.ndarray:
        logits = model_wrapper.get_logits(batch)  # (batch_size, n_classes)
        labels = model_wrapper.get_true_labels(batch)  # (batch_size,)
        batch_indices = np.arange(len(logits))
        return logits[batch_indices, labels]
