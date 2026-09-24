# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""unit test: the tinysd use-case loads a pipeline and generates images.

Uses `hf-internal-testing/tiny-stable-diffusion-torch` (random weights, a few MB) instead of
`segmind/tiny-sd` so the test stays fast on CPU. Requires network access to the HF Hub.
"""

import numpy as np
import pytest
from PIL import Image


pytest.importorskip("diffusers", reason="requires the `diffusion` extra")

from use_cases import tinysd  # noqa: E402


_TINY_MODEL_NAME = "hf-internal-testing/tiny-stable-diffusion-torch"
_NUM_INFERENCE_STEPS = 2


@pytest.fixture(scope="module")
def wrapper():
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(tinysd, "_MODEL_NAME", _TINY_MODEL_NAME)
        return tinysd._load_model_wrapper()


def test_generates_one_image_per_prompt(wrapper):
    prompts = tinysd._PROMPTS[:2]

    images = wrapper.generate_images({"text": prompts}, num_inference_steps=_NUM_INFERENCE_STEPS, seed=0)

    assert len(images) == len(prompts)
    assert all(isinstance(image, Image.Image) for image in images)
    assert len({image.size for image in images}) == 1


def test_num_samples_per_prompt(wrapper):
    images = wrapper.generate_images(
        {"text": tinysd._PROMPTS[:1]},
        num_samples=3,
        num_inference_steps=_NUM_INFERENCE_STEPS,
        seed=0,
    )

    assert len(images) == 3


def test_same_seed_same_images(wrapper):
    batch = {"text": tinysd._PROMPTS[:1]}

    first = wrapper.generate_images(batch, num_inference_steps=_NUM_INFERENCE_STEPS, seed=123)
    second = wrapper.generate_images(batch, num_inference_steps=_NUM_INFERENCE_STEPS, seed=123)

    np.testing.assert_array_equal(np.asarray(first[0]), np.asarray(second[0]))


def test_audit_dataset_builds():
    # Members split is empty by design: checks make_mia_dataset_huggingface accepts it.
    assert tinysd._load_audit_dataset() is not None
