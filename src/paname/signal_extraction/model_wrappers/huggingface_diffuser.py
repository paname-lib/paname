# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Text-to-image generation wrapper for HuggingFace diffusion models."""

from collections.abc import Callable
from typing import Any

import torch
from diffusers import DiffusionPipeline
from PIL import Image

from paname.signal_extraction.model_wrappers.base import ImageGenerationWrapper


HuggingfaceTextBatch = dict[str, Any]  # Typically contains a 'text' key and an optional 'seed' key
HuggingfaceDiffusionGenerations = list[Image.Image]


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

        super().__init__(
            model=pipeline,
            tokenizer=getattr(pipeline, "tokenizer", None),
            custom_preprocess_batch=custom_preprocess_batch,
            device=device,
        )

        # Move the entire pipeline to the target device
        self.pipeline.to(self.device)

    def _preprocess(self, batch: HuggingfaceTextBatch) -> dict[str, Any]:
        """Choose whether to use a custom preprocess function or the default preprocess function."""
        if self.custom_preprocess_batch:
            return self.custom_preprocess_batch(batch)
        else:
            return self._preprocess_batch(batch)

    def _preprocess_batch(self, batch: HuggingfaceTextBatch) -> dict[str, Any]:
        """Extract and format the text prompts and optional parameters from the batch."""
        texts = batch["text"]
        if not isinstance(texts, list):
            texts = list(texts)

        processed = {"prompt": texts}

        # Resolve PyTorch generator seed if provided in the batch
        if "seed" in batch:
            seed = batch["seed"]
            if isinstance(seed, int):
                processed["generator"] = torch.Generator(device=self.device).manual_seed(seed)
            elif isinstance(seed, list):
                processed["generator"] = [torch.Generator(device=self.device).manual_seed(s) for s in seed]

        return processed

    def generate_images(
        self,
        batch: HuggingfaceTextBatch | None,
        num_samples: int = 1,
        num_inference_steps: int = 30,
        guidance_scale: float = 7.0,
        height: int | None = None,
        width: int | None = None,
        seed: int | None = None,
    ) -> HuggingfaceDiffusionGenerations:
        """
        Generates images from provided text prompts or unconditionally.

        Parameters
        ----------
        batch : HuggingfaceTextBatch or None, default=None
            If provided, must contain a "text" key with a list of prompts.
            If None, generates unconditionally using empty prompts.
        num_samples : int, default=1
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
        # 1. Resolve Prompts and Generators
        if batch is None:
            # Unconditional generation (using blank prompts)
            prompts = [""]
            generator = torch.Generator(device=self.device).manual_seed(seed) if seed is not None else None
        else:
            preprocessed = self._preprocess(batch)
            prompts = preprocessed["prompt"]

            # Explicit function-level seed argument overrides seed defined inside the batch dict
            if seed is not None:
                generator = torch.Generator(device=self.device).manual_seed(seed)
            else:
                generator = preprocessed.get("generator", None)

        # 2. Build Pipeline Arguments
        generation_kwargs: dict[str, Any] = {
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
            "num_images_per_prompt": num_samples,
        }

        if height is not None:
            generation_kwargs["height"] = height
        if width is not None:
            generation_kwargs["width"] = width
        if generator is not None:
            generation_kwargs["generator"] = generator

        # 3. Execute Pipeline
        with torch.no_grad():
            output = self.pipeline(prompt=prompts, **generation_kwargs)

        return output.images
