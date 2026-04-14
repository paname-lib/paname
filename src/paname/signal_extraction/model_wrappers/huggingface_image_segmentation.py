# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Signal extraction for HuggingFace semantic segmentation models (e.g. SegFormer)."""

import numpy as np
import torch
import torch.nn as nn

from paname.signal_extraction.model_wrappers.base import (
    LogitsModelWrapper,
    LossModelWrapper,
    PredictedLabelModelWrapper,
)


SegmentationBatch = tuple[torch.Tensor, torch.Tensor]
"""(pixel_values, segmentation_masks) where masks have shape (B, H, W) with integer class ids."""

SegmentationBatchLoss = np.ndarray
SegmentationBatchLogits = np.ndarray
SegmentationBatchLabels = np.ndarray
SegmentationBatchPixelProbs = list[np.ndarray]


class HuggingfaceImageSegmentationWrapper(
    LossModelWrapper[SegmentationBatch, SegmentationBatchLoss],
    LogitsModelWrapper[SegmentationBatch, SegmentationBatchLogits],
    PredictedLabelModelWrapper[SegmentationBatch, SegmentationBatchLabels],
):
    """Signal extractor for HuggingFace semantic segmentation models.

    Wraps models such as ``SegformerForSemanticSegmentation`` to provide
    per-sample loss, per-pixel logits, predicted label maps, and per-pixel
    prediction probabilities that can be used as MIA signals.

    The model outputs logits at a reduced spatial resolution (typically H/4 x W/4).
    Ground-truth masks are downsampled to match before computing loss.

    Parameters
    ----------

    model : torch.nn.Module
        A HuggingFace semantic segmentation model.
    num_labels : int
        Number of segmentation classes.
    ignore_index : int, default=255
        Label index to ignore in cross-entropy (e.g. void / unlabeled pixels).
    device : str, default="auto"
        Device to map the model to.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        num_labels: int,
        ignore_index: int = 255,
        device: str = "auto",
    ):
        self.model = model
        self.num_labels = num_labels
        self.ignore_index = ignore_index

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model.to(self.device)
        self.model.eval()
        self.criterion = nn.CrossEntropyLoss(reduction="none", ignore_index=ignore_index)

    def _forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Run forward pass and return logits tensor.

        Parameters
        ----------

        pixel_values : torch.Tensor
            Input images of shape (B, C, H, W).

        Returns
        -------

        logits : torch.Tensor
            Model logits of shape (B, num_labels, h, w).
        """
        pixel_values = pixel_values.to(self.device)
        with torch.no_grad():
            outputs = self.model(pixel_values=pixel_values)
        return outputs.logits

    @staticmethod
    def _downsample_masks(masks: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
        """Downsample ground-truth masks to match model output resolution.

        Uses nearest-neighbor interpolation to preserve integer class labels.

        Parameters
        ----------

        masks : torch.Tensor
            Ground-truth masks of shape (B, H, W).
        target_h : int
            Target height.
        target_w : int
            Target width.

        Returns
        -------

        downsampled : torch.Tensor
            Masks of shape (B, target_h, target_w).
        """
        # interpolate expects (B, C, H, W) float input
        masks_4d = masks.unsqueeze(1).float()
        downsampled = nn.functional.interpolate(
            masks_4d, size=(target_h, target_w), mode="nearest"
        )
        return downsampled.squeeze(1).long()

    def get_loss(self, batch: SegmentationBatch) -> SegmentationBatchLoss:
        """Compute per-sample mean cross-entropy loss.

        The loss is averaged over all valid (non-ignored) pixels for each sample.

        Parameters
        ----------

        batch : SegmentationBatch
            Tuple of (pixel_values, segmentation_masks).

        Returns
        -------

        losses : SegmentationBatchLoss
            1D array of per-sample losses, shape (n_samples,).
        """
        pixel_values, masks = batch
        logits = self._forward(pixel_values)  # (B, num_labels, h, w)
        _, _, h, w = logits.shape

        masks = masks.to(self.device)
        masks = self._downsample_masks(masks, h, w)

        # pixel-level CE: (B, h, w)
        per_pixel_loss = self.criterion(logits, masks)

        # mean over spatial dims per sample, ignoring masked pixels
        valid_mask = (masks != self.ignore_index)
        losses = []
        for i in range(logits.shape[0]):
            valid = valid_mask[i]
            if valid.any():
                losses.append(per_pixel_loss[i][valid].mean().item())
            else:
                losses.append(0.0)

        return np.array(losses, dtype=np.float32)

    def get_logits(self, batch: SegmentationBatch) -> SegmentationBatchLogits:
        """Compute per-pixel logits.

        Parameters
        ----------

        batch : SegmentationBatch
            Tuple of (pixel_values, segmentation_masks).

        Returns
        -------

        logits : SegmentationBatchLogits
            Array of shape (n_samples, num_labels, h, w).
        """
        pixel_values, _ = batch
        logits = self._forward(pixel_values)
        return logits.cpu().numpy()

    def get_predicted_labels(self, batch: SegmentationBatch) -> SegmentationBatchLabels:
        """Compute predicted segmentation maps (argmax over classes).

        Parameters
        ----------

        batch : SegmentationBatch
            Tuple of (pixel_values, segmentation_masks).

        Returns
        -------

        predicted : SegmentationBatchLabels
            Array of shape (n_samples, h, w) with predicted class indices.
        """
        pixel_values, _ = batch
        logits = self._forward(pixel_values)
        return logits.argmax(dim=1).cpu().numpy()

    def get_pixel_probs(self, batch: SegmentationBatch) -> SegmentationBatchPixelProbs:
        """Compute per-pixel log-probabilities of the ground-truth class.

        For each pixel, this returns the log-probability that the model assigns
        to the correct class. This is analogous to ``get_causal_probs`` for LLMs
        and can be used as a fine-grained MIA signal (e.g. with Min-K%-style
        attacks adapted to spatial data).

        Parameters
        ----------

        batch : SegmentationBatch
            Tuple of (pixel_values, segmentation_masks).

        Returns
        -------

        pixel_probs : SegmentationBatchPixelProbs
            List of 1D arrays, one per sample. Each array contains the
            log-probability of the true class for every valid (non-ignored)
            pixel, flattened in row-major order.
        """
        pixel_values, masks = batch
        logits = self._forward(pixel_values)  # (B, num_labels, h, w)
        _, _, h, w = logits.shape

        masks = masks.to(self.device)
        masks = self._downsample_masks(masks, h, w)

        log_probs = torch.nn.functional.log_softmax(logits, dim=1)  # (B, C, h, w)

        results = []
        for i in range(logits.shape[0]):
            sample_log_probs = log_probs[i]  # (C, h, w)
            sample_mask = masks[i]  # (h, w)
            valid = sample_mask != self.ignore_index

            # gather log-prob of the true class at each valid pixel
            true_classes = sample_mask[valid]  # (n_valid,)
            # index into class dimension
            pixel_log_probs = sample_log_probs[:, valid]  # (C, n_valid)
            gathered = pixel_log_probs[true_classes, torch.arange(true_classes.shape[0], device=self.device)]
            results.append(gathered.cpu().float().numpy())

        return results
