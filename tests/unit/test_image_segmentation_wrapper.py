# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Unit tests for the HuggingFace image segmentation model wrapper."""

import random

import numpy as np
import pytest
import torch
import torch.nn as nn

from paname.signal_extraction.model_wrappers.huggingface_image_segmentation import (
    HuggingfaceImageSegmentationWrapper,
    SegmentationBatch,
)


DEVICE = "cpu"
NUM_LABELS = 4
IGNORE_INDEX = 255
BATCH_SIZE = 3
IMG_H, IMG_W = 64, 64


def set_seed(seed=1337):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


class _FakeSegmentationOutput:
    """Mimics HuggingFace model output with a .logits attribute."""

    def __init__(self, logits: torch.Tensor):
        self.logits = logits


class _FakeSegmentationModel(nn.Module):
    """Minimal segmentation model that outputs logits at half resolution."""

    def __init__(self, num_labels: int):
        super().__init__()
        self.conv = nn.Conv2d(3, num_labels, kernel_size=1)

    def forward(self, pixel_values: torch.Tensor, **kwargs):
        logits = self.conv(pixel_values)
        # downsample to half resolution to mimic SegFormer behaviour
        logits = nn.functional.interpolate(logits, scale_factor=0.5, mode="bilinear", align_corners=False)
        return _FakeSegmentationOutput(logits)


@pytest.fixture(name="segmentation_wrapper")
def fixture_segmentation_wrapper():
    set_seed()
    model = _FakeSegmentationModel(NUM_LABELS)
    model.to(DEVICE)
    return HuggingfaceImageSegmentationWrapper(
        model=model,
        num_labels=NUM_LABELS,
        ignore_index=IGNORE_INDEX,
        device=DEVICE,
    )


@pytest.fixture(name="segmentation_batch")
def fixture_segmentation_batch() -> SegmentationBatch:
    set_seed()
    pixel_values = torch.randn(BATCH_SIZE, 3, IMG_H, IMG_W)
    masks = torch.randint(0, NUM_LABELS, (BATCH_SIZE, IMG_H, IMG_W))
    return pixel_values, masks


@pytest.fixture(name="segmentation_batch_with_ignore")
def fixture_segmentation_batch_with_ignore() -> SegmentationBatch:
    set_seed()
    pixel_values = torch.randn(BATCH_SIZE, 3, IMG_H, IMG_W)
    masks = torch.randint(0, NUM_LABELS, (BATCH_SIZE, IMG_H, IMG_W))
    # mark ~25% of pixels as ignored
    ignore_mask = torch.rand(BATCH_SIZE, IMG_H, IMG_W) < 0.25
    masks[ignore_mask] = IGNORE_INDEX
    return pixel_values, masks


def test_get_loss_shape(segmentation_wrapper, segmentation_batch):
    losses = segmentation_wrapper.get_loss(segmentation_batch)
    assert isinstance(losses, np.ndarray)
    assert losses.shape == (BATCH_SIZE,)


def test_get_loss_positive(segmentation_wrapper, segmentation_batch):
    losses = segmentation_wrapper.get_loss(segmentation_batch)
    assert (losses >= 0).all(), "Cross-entropy losses should be non-negative"


def test_get_loss_with_ignore(segmentation_wrapper, segmentation_batch_with_ignore):
    losses = segmentation_wrapper.get_loss(segmentation_batch_with_ignore)
    assert isinstance(losses, np.ndarray)
    assert losses.shape == (BATCH_SIZE,)
    assert (losses >= 0).all()


def test_get_logits_shape(segmentation_wrapper, segmentation_batch):
    logits = segmentation_wrapper.get_logits(segmentation_batch)
    assert isinstance(logits, np.ndarray)
    assert logits.shape[0] == BATCH_SIZE
    assert logits.shape[1] == NUM_LABELS
    # output spatial dims = input / 2 (from fake model)
    assert logits.shape[2] == IMG_H // 2
    assert logits.shape[3] == IMG_W // 2


def test_get_predicted_labels_shape(segmentation_wrapper, segmentation_batch):
    predicted = segmentation_wrapper.get_predicted_labels(segmentation_batch)
    assert isinstance(predicted, np.ndarray)
    assert predicted.shape[0] == BATCH_SIZE
    assert predicted.shape[1] == IMG_H // 2
    assert predicted.shape[2] == IMG_W // 2


def test_get_predicted_labels_range(segmentation_wrapper, segmentation_batch):
    predicted = segmentation_wrapper.get_predicted_labels(segmentation_batch)
    assert predicted.min() >= 0
    assert predicted.max() < NUM_LABELS


def test_get_pixel_probs_shape(segmentation_wrapper, segmentation_batch):
    probs = segmentation_wrapper.get_pixel_probs(segmentation_batch)
    assert isinstance(probs, list)
    assert len(probs) == BATCH_SIZE
    # all pixels are valid (no ignore) so each should have h*w values
    out_h, out_w = IMG_H // 2, IMG_W // 2
    for p in probs:
        assert isinstance(p, np.ndarray)
        assert p.shape == (out_h * out_w,)


def test_get_pixel_probs_are_log_probabilities(segmentation_wrapper, segmentation_batch):
    probs = segmentation_wrapper.get_pixel_probs(segmentation_batch)
    for p in probs:
        assert (p <= 0).all(), "Log-probabilities should be <= 0"


def test_get_pixel_probs_with_ignore(segmentation_wrapper, segmentation_batch_with_ignore):
    probs = segmentation_wrapper.get_pixel_probs(segmentation_batch_with_ignore)
    assert len(probs) == BATCH_SIZE
    # with ~25% ignored, each sample should have fewer than all pixels
    out_h, out_w = IMG_H // 2, IMG_W // 2
    total_pixels = out_h * out_w
    for p in probs:
        assert len(p) < total_pixels
        assert len(p) > 0


def test_loss_consistency_with_pixel_probs(segmentation_wrapper, segmentation_batch):
    """Loss and pixel_probs should be consistent: loss = -mean(pixel_log_probs)."""
    losses = segmentation_wrapper.get_loss(segmentation_batch)
    probs = segmentation_wrapper.get_pixel_probs(segmentation_batch)
    for i in range(BATCH_SIZE):
        expected_loss = -probs[i].mean()
        assert pytest.approx(expected_loss, abs=0.05) == losses[i]
