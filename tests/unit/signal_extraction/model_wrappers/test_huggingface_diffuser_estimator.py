# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

from unittest.mock import Mock

import pytest
import torch
from datasets import Dataset
from PIL import Image


pytest.importorskip("diffusers", reason="requires the `diffusion` extra")

from paname.signal_extraction.model_wrappers.huggingface_diffusers import (  # noqa: E402
    DiffusersTextToImageWrapper,
)
from paname.utils.device import resolve_device  # noqa: E402


@pytest.fixture
def mock_pipeline() -> Mock:
    pipeline = Mock()
    pipeline.to.return_value = pipeline
    output = Mock()
    output.images = [Image.new("RGB", (8, 8)) for _ in range(2)]
    pipeline.return_value = output
    return pipeline


@pytest.fixture
def wrapper(mock_pipeline) -> DiffusersTextToImageWrapper:
    return DiffusersTextToImageWrapper(pipeline=mock_pipeline, device="cpu")


def test_init_moves_pipeline_to_device(mock_pipeline):
    DiffusersTextToImageWrapper(pipeline=mock_pipeline, device="cpu")
    mock_pipeline.to.assert_called_once_with(torch.device("cpu"))


def test_init_auto_device(mock_pipeline):
    wrapper = DiffusersTextToImageWrapper(pipeline=mock_pipeline)
    expected = resolve_device("auto")
    assert isinstance(wrapper.device, torch.device)
    assert wrapper.device == expected
    mock_pipeline.to.assert_called_once_with(expected)


def test_preprocess_batch_prompts_and_seeds(wrapper):
    processed = wrapper._preprocess_batch({"text": ["a cat", "a dog"], "seed": 42})
    assert processed["prompt"] == ["a cat", "a dog"]
    assert isinstance(processed["generator"], torch.Generator)
    assert processed["generator"].device == torch.device("cpu")

    processed = wrapper._preprocess_batch({"text": ["a", "b"], "seed": [1, 2]})
    assert len(processed["generator"]) == 2
    assert all(isinstance(g, torch.Generator) for g in processed["generator"])


def test_preprocess_batch_without_seed(wrapper):
    processed = wrapper._preprocess_batch({"text": ["a cat"]})
    assert processed == {"prompt": ["a cat"]}


def test_preprocess_batch_bare_string_raises(wrapper):
    with pytest.raises(ValueError, match="must be a list of strings"):
        wrapper._preprocess_batch({"text": "a cat"})


def test_custom_preprocess_batch(mock_pipeline):
    wrapper = DiffusersTextToImageWrapper(
        pipeline=mock_pipeline,
        custom_preprocess_batch=lambda batch: {"prompt": ["custom"]},
        device="cpu",
    )
    assert wrapper._preprocess({"text": ["ignored"]}) == {"prompt": ["custom"]}


def test_generate_images_conditional(wrapper, mock_pipeline):
    images = wrapper.generate_images({"text": ["a cat", "a dog"]}, num_samples=2, guidance_scale=3.5)

    assert images == mock_pipeline.return_value.images
    _, kwargs = mock_pipeline.call_args
    assert kwargs["prompt"] == ["a cat", "a dog"]
    assert kwargs["num_images_per_prompt"] == 2
    assert kwargs["guidance_scale"] == 3.5
    assert kwargs["num_inference_steps"] == 30


def test_generate_images_default_guidance_scale_omitted(wrapper, mock_pipeline):
    wrapper.generate_images({"text": ["a cat"]})

    _, kwargs = mock_pipeline.call_args
    assert "guidance_scale" not in kwargs
    assert kwargs["num_images_per_prompt"] == 1


def test_generate_images_unconditional(wrapper, mock_pipeline):
    images = wrapper.generate_images(batch=None, num_samples=3, seed=7)

    assert images == mock_pipeline.return_value.images
    _, kwargs = mock_pipeline.call_args
    assert kwargs["prompt"] == [""]
    assert kwargs["num_images_per_prompt"] == 3
    assert isinstance(kwargs["generator"], torch.Generator)


def test_generate_images_accepts_dataset_batch(wrapper, mock_pipeline):
    images = wrapper.generate_images(Dataset.from_dict({"text": ["a cat"]}))

    assert images == mock_pipeline.return_value.images
    _, kwargs = mock_pipeline.call_args
    assert kwargs["prompt"] == ["a cat"]
