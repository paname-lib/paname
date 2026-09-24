"""
Dataset : synthetic prompts (generated locally, no download)
Target Model : segmind/tiny-sd (~55% fewer UNet params than SD1.5)
Fine-tuning : NO

To run :

uv sync --extra cu126 --extra diffusion
uv run python scripts/run_mia.py run-mia --use-case-name TINYSD_SYNTHETIC --mias <MIA>

#NOTE : all prompts are synthetic, so none of them (nor the images they produce) come from the
#       tiny-sd training set: every sample is a non member and the member split is empty.
#       This use-case only targets the reconstruction path and functional testing.
#NOTE : for an even faster functional test (random weights, a few MB), swap `_MODEL_NAME` for
#       "hf-internal-testing/tiny-stable-diffusion-pipe".
"""

# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import torch
from datasets import Dataset
from diffusers.pipelines.pipeline_utils import DiffusionPipeline

from paname.io.dataset import MIADataset
from paname.io.huggingface import make_dataloader_builder_huggingface, make_mia_dataset_huggingface
from paname.signal_extraction.model_wrappers.huggingface_diffuser import DiffusersTextToImageWrapper
from paname.use_case import PanameUseCase


_MODEL_NAME = "segmind/tiny-sd"
_DATASET_NAME = "synthetic-prompts"

# Synthetic prompts (kept few: each prompt costs a full diffusion run)
_PROMPTS = [
    "a red fox in the snow, watercolor painting",
    "a lighthouse at sunset, studio photograph",
    "a bowl of ramen on a wooden table, digital art",
    "a vintage bicycle against a brick wall, pencil sketch",
    "a snowy mountain under a starry sky, oil painting",
    "a green parrot on a branch, studio photograph",
    "a windmill in a tulip field, watercolor painting",
    "a slice of pizza on a white background, digital art",
    "a sailboat on a calm sea, pencil sketch",
    "a desert canyon at noon, oil painting",
]


# Use-case internal helpers

## Data


def _load_audit_dataset() -> MIADataset:
    """
    Synthetic prompts from `_PROMPTS`.

    Members : none (no prompt comes from the training set)
    Non members : all prompts
    """
    non_members = Dataset.from_dict({"text": _PROMPTS})
    members = non_members.select([])  # empty, same features as non_members
    return make_mia_dataset_huggingface(members, non_members)


## Model
def _load_model_wrapper() -> DiffusersTextToImageWrapper:
    # fp16 is only worth it (and only well supported) on GPU
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    pipeline = DiffusionPipeline.from_pretrained(_MODEL_NAME, torch_dtype=dtype)
    pipeline.set_progress_bar_config(disable=True)
    return DiffusersTextToImageWrapper(pipeline, device="auto")


# Factory

TINYSD_SYNTHETIC = PanameUseCase(
    name=f"{_DATASET_NAME}_{_MODEL_NAME}",
    model_wrapper_factory=_load_model_wrapper,
    audit_dataset_factory=_load_audit_dataset,  # To split auto between calibration & audit
    dataloader_builder=make_dataloader_builder_huggingface(),
    target_model_name=_MODEL_NAME,
)
