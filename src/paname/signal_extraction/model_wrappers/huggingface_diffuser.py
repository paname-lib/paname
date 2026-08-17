# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Text-to-image generation wrapper for HuggingFace diffusion models."""

import inspect
from collections.abc import Callable
from typing import Any

import torch
from diffusers import DiffusionPipeline
from PIL import Image

from paname.signal_extraction.model_wrappers.base import ImageGenerationWrapper


HuggingfaceTextBatch = str | list[str]
HuggingfaceDiffusionGenerations = list[Image.Image] | list[list[Image.Image]]


# pylint: disable=duplicate-bases
class DiffusersTextToImageWrapper(
    ImageGenerationWrapper[HuggingfaceTextBatch, HuggingfaceDiffusionGenerations],
):
    """Wrapper to abstract text-to-image generation for HuggingFace diffusion pipelines.

    Parameters
    ----------
    pipeline : DiffusionPipeline
        The HuggingFace pretrained diffusion pipeline (e.g., StableDiffusionPipeline, FluxPipeline).
    custom_preprocess_batch : Callable or None, default=None
        Optional custom preprocessing function.
    device : str, default="auto"
        Device to map the pipeline to.
    """

    def __init__(
        self,
        pipeline: DiffusionPipeline,
        custom_preprocess_batch: Callable | None = None,
        device: str = "auto",
    ):
        self.pipeline = pipeline
        self.tokenizer = getattr(pipeline, "tokenizer", None)
        self.custom_preprocess_batch = custom_preprocess_batch
        self.device = device

        # Move the entire pipeline to the target device
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.pipeline.to(self.device)

        # Fetch valid arguments for image gen
        self.valid_params = set(inspect.signature(pipeline.__call__).parameters.keys())

    def _preprocess(self, batch: HuggingfaceTextBatch) -> HuggingfaceTextBatch:
        """Choose whether to use a custom preprocess function or the default preprocess function."""
        if self.custom_preprocess_batch:
            return self.custom_preprocess_batch(batch)
        else:
            return batch

    def generate_images(
        self,
        batch: HuggingfaceTextBatch | None,
        num_images_per_prompt: int = 1,
        num_inference_steps: int = 30,
        guidance_scale: float = 7.0,
        height: int | None = None,
        width: int | None = None,
        seed: int | None = None,
        **kwargs,
    ) -> HuggingfaceDiffusionGenerations:
        """
        Generates images from provided text prompts or unconditionally.

        Parameters
        ----------
        batch : HuggingfaceTextBatch or None, default=None
            If provided, must be a prompt or list of prompts.
            If None, generates unconditionally using empty prompts.
        num_images_per_prompt : int, default=1
            If batch is None, this is the total number of images to generate.
            If batch is provided, this is the number of images to generate *per prompt*.
        num_inference_steps : int, default=30
            The number of denoising steps used in the diffusion process.
        guidance_scale : float, default=7.0
            Classifier-free guidance scale.
        height : int | None, default=None
            The height of the generated image(s) in pixels. If None, uses the model's default.
        width : int | None, default=None
            The width of the generated image(s) in pixels. If None, uses the model's default.
        seed : int | None, default=None
            A random seed to ensure reproducibility of the generation process.

        Returns
        -------
        generated_images : HuggingfaceDiffusionGenerations
            List of generated PIL images.
        """

        # 1. Resolve PyTorch generator seed if provided
        generator = torch.Generator(device=self.device).manual_seed(seed) if seed is not None else None

        # 2. Resolve Prompts
        if batch is None:
            # Unconditional generation (using blank prompts)
            prompts = [""]
        else:
            prompts = self._preprocess(batch)

        # 3. Build Pipeline Arguments
        invalid = set(kwargs) - self.valid_params

        if invalid:
            raise ValueError(f"Invalid arguments: {invalid}")

        generation_kwargs: dict[str, Any] = dict(kwargs)

        generation_kwargs["num_inference_steps"] = num_inference_steps
        generation_kwargs["guidance_scale"] = guidance_scale
        generation_kwargs["num_images_per_prompt"] = num_images_per_prompt
        if height is not None:
            generation_kwargs["height"] = height
        if width is not None:
            generation_kwargs["width"] = width
        if generator is not None:
            generation_kwargs["generator"] = generator

        # 4. Execute Pipeline
        with torch.no_grad():
            output = self.pipeline(prompt=prompts, **generation_kwargs)

        if num_images_per_prompt > 1:
            return [
                output.images[i : i + num_images_per_prompt]
                for i in range(0, len(output.images), num_images_per_prompt)
            ]

        return output.images


# TODO: do we include get loss here or use an indep helper function ?
