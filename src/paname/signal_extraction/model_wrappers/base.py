# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Protocols for signal extraction capabilities from wrapped models."""
# pylint: disable=redundant-returns-doc
# pylint doesn't handle well protocols so mandatory to disable ellipsis checks and redudants docs

from typing import Any, Protocol, TypeAlias, TypeVar

import numpy as np
import numpy.typing as npt
from datasets import Dataset


BatchT = TypeVar("BatchT", contravariant=True)
TextBatch = Dataset | dict[str, Any]

LabelSignalBatch: TypeAlias = npt.NDArray[np.integer]
# shape: (batch,); one label (as int) per batch element

ScalarSignalBatch: TypeAlias = npt.NDArray[np.floating]
# shape: (batch,); one value per batch element

ArraySignalBatch: TypeAlias = npt.NDArray[np.floating]
# shape: (batch, *signal_shape); each element is a fixed-shape ndarray of arbitrary dimensionality

RaggedArraySignalBatch: TypeAlias = list[npt.NDArray[np.floating]]
# len: batch; element i shape: (*signal_shape_i,)


# Outputs
TextBatchT = TypeVar("TextBatchT", covariant=True)
ImageBatchT = TypeVar("ImageBatchT", covariant=True)

## ---------------------------------------------------------
## Single method ModelWrapper Protocols
## ---------------------------------------------------------


class TrueLabelModelWrapper(Protocol[BatchT]):
    def get_true_labels(self, batch: BatchT) -> LabelSignalBatch:
        """Extract true labels per sample of the batch.

        Data-only, no need for model inference. Classifier only.

        Parameters
        ----------

        batch : BatchT
            Input samples.

        Returns
        -------

        LabelSignalBatch
            Label for each input sample.
        """
        ...


class PredictedLabelModelWrapper(Protocol[BatchT]):
    def get_predicted_labels(self, batch: BatchT) -> LabelSignalBatch:
        """Extract predicted labels per sample of the batch.

        Data-only. Classifier only.

        Parameters
        ----------

        batch : BatchT
            Input samples.

        Returns
        -------

        LabelSignalBatch
            Label for each input sample.
        """
        ...


class LossModelWrapper(Protocol[BatchT]):
    """Protocol for loss model wrappers."""

    def get_loss(self, batch: BatchT) -> ScalarSignalBatch:
        """Compute the loss for each sample in the batch.

        The result is a 1D array (e.g. ensure reduction=None for torch).
        Note that BatchT are required to incorporate both features & labels to compute the loss.

        Parameters
        ----------

        batch : BatchT
            Input samples.

        Returns
        -------

        ScalarSignalBatch
            Loss for each input sample.
        """
        ...


class LogitsModelWrapper(Protocol[BatchT]):
    """Protocol for logits model wrappers."""

    def get_logits(self, batch: BatchT) -> ArraySignalBatch:
        """Compute logits for each sample in the batch.

        Parameters
        ----------

        batch : BatchT
            Input samples.

        Returns
        -------

        ArraySignalBatch
            Logits for each input sample.
        """
        ...


class LossGradientModelWrapper(Protocol[BatchT]):
    """Protocol for loss gradient model wrappers."""

    def get_loss_gradient_wrt_last_layer(self, batch: BatchT) -> ArraySignalBatch:
        """Compute the gradient of the loss w.r.t. the last layer for each sample in the batch.

        Parameters
        ----------

        batch : BatchT
            Input samples.

        Returns
        -------

        ArraySignalBatch
            Loss gradient for each input sample.
        """
        ...


class EmbeddingsModelWrapper(Protocol[BatchT]):
    """Protocol for embeddings model wrappers."""

    def get_embeddings(self, batch: BatchT) -> ArraySignalBatch:
        """Compute embeddings for each token of each sample in the batch.

        Parameters
        ----------

        batch : BatchT
            Input samples.

        Returns
        -------

        ArraySignalBatch
            Embeddings for each input sample.
        """
        ...


## ---------------------------------------------------------
## Single method ModelWrapper Protocols - Modality Specific
## ---------------------------------------------------------


class ActualCausalLogProbsWrapper(Protocol[BatchT]):
    """Protocol for actual token log probabilities model wrappers."""

    def get_causal_logprobs(self, batch: BatchT) -> RaggedArraySignalBatch:
        """Compute the log probability of each token in a sequence given its previous context, for each sequence in the
        batch.

        Parameters
        ----------

        batch : BatchT
            Input samples.

        Returns
        -------

        RaggedArraySignalBatch
            Causal probabilities for each input sample.
        """
        ...


class CausalLogitsModelWrapper(Protocol[BatchT]):
    """Protocol for causal logits model wrappers."""

    def get_causal_logits(self, batch: BatchT) -> RaggedArraySignalBatch:
        """Compute the logits of each token in a sequence given its previous context, for each sequence in the
        batch.

        Parameters
        ----------

        batch : BatchT
            Input samples.

        Returns
        -------

        RaggedArraySignalBatch
            Causal logits for each input sample.
        """
        ...


## ---------------------------------------------------------
## Combined method ModelWrapper Protocols (used for multi-requirements)
## ---------------------------------------------------------

## Classifiers


class LogitsAndTrueLabelModelWrapper(
    LogitsModelWrapper[BatchT],
    TrueLabelModelWrapper[BatchT],
    Protocol[BatchT],
):
    """Protocol for models providing access to both logits and ground truth labels."""


class TrueAndPredictedLabelModelWrapper(
    TrueLabelModelWrapper[BatchT],
    PredictedLabelModelWrapper[BatchT],
    Protocol[BatchT],
):
    """Protocol for models providing access to both predicted labels and ground truth labels."""


## LLMs


class ActualCausalLogProbsAndLossModelWrapper(
    ActualCausalLogProbsWrapper[BatchT],
    LossModelWrapper[BatchT],
    Protocol[BatchT],
):
    """Protocol for models providing access to both actual tokens logprobabilities and loss."""


class TextGenerationWrapper(Protocol[BatchT]):

    def generate_text(
        self,
        batch: BatchT | None,
        num_samples: int,
        max_new_tokens: int,
        initial_temp: float,
        final_temp: float | None,
        top_k: int,
    ) -> list[str]:
        """
        Generates text either unconditionally (from BOS) or continuing from provided prefixes.
        Supports both fixed and decaying temperature sampling.

        Parameters
        ----------
        batch : BatchT or None, default=None
            If provided, must contain a "text" key with a list of prefixes (prompts).
            If None, generates unconditionally using the model's BOS token.
        num_samples : int, default=1
            If batch is None, this is the total number of samples to generate.
            If batch is provided, this is the number of continuations to generate *per prefix*.
        max_new_tokens : int, default=50
            Maximum number of newly generated tokens (excluding the prompt).
        initial_temp : float, default=1.0
            Starting temperature for sampling.
        final_temp : float | None, default=None
            Final temperature. If None or equal to initial_temp, constant temperature is used.
        top_k : int, default=40
            Top-K sampling parameter. Set to 0 to disable.

        Returns
        -------
        generated_texts : list[str]
            The generated text continuations (excluding the provided prefixes).
        """
        ...


class ImageGenerationWrapper(Protocol[BatchT, ImageBatchT]):

    def generate_images(
        self,
        batch: BatchT | None,
        num_samples: int,
        num_inference_steps: int,
        guidance_scale: float,
        height: int | None,
        width: int | None,
        seed: int | None,
    ) -> ImageBatchT:
        """
        Generates images from provided text prompts or unconditionally.

        Parameters
        ----------
        batch : BatchT or None, default=None
            If provided, must contain a "text" key with a list of prompts.
            If None, generates unconditionally (e.g., using a blank or default prompt).
        num_samples : int, default=1
            If batch is None, this is the total number of images to generate.
            If batch is provided, this is the number of images to generate *per prompt*.
        num_inference_steps : int, default=30
            The number of denoising steps used in the diffusion process.
        guidance_scale : float, default=7.0
            Classifier-free guidance scale. Higher values force the model to follow
            the prompt more strictly at the potential cost of image diversity.
        height : int | None, default=None
            The height of the generated image(s) in pixels. If None, uses the model's default.
        width : int | None, default=None
            The width of the generated image(s) in pixels. If None, uses the model's default.
        seed : int | None, default=None
            A random seed to ensure reproducibility of the generation process.

        Returns
        -------
        generated_images : ImageBatchT
            The generated images (e.g., a list of PIL Images, NumPy arrays, or PyTorch tensors).
        """
        ...
