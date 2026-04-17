# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""SegFormer semantic segmentation use case on CityScapes.

This use case audits ``nvidia/segformer-b0-finetuned-cityscapes-1024-1024``
(b0 variant for reasonable compute) for training-data memorisation via
Membership Inference Attacks.

The CityScapes dataset is loaded from HuggingFace (``Chris1/cityscapes_segmentation``).
Members are drawn from the *train* split, non-members from the *validation*
split.  We use the fine-grained label map which the SegFormer CityScapes
models were trained on (19 classes, void = 255).

- Code : https://github.com/NVlabs/SegFormer
- Paper : https://arxiv.org/pdf/2105.15203
- Model (Huggingface) : https://huggingface.co/nvidia/segformer-b5-finetuned-cityscapes-1024-1024
- Model-alternative (MMSegmentation) : https://github.com/open-mmlab/mmsegmentation/tree/master/configs/segformer


To run : uv run python scripts/run_mia.py run-mia --use-case-name SEGFORMER_CITYSCAPES --mias Loss
"""

import logging

import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

from paname.io.dataset import MIADataset
from paname.signal_extraction.model_wrappers.huggingface_image_segmentation import (
    HuggingfaceImageSegmentationWrapper,
    SegmentationBatch,
)
from paname.use_cases.base import PanameUseCase


logger = logging.getLogger(name="paname")

_MODEL_ID = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"
_DATASET_ID = "Chris1/cityscapes_segmentation"  # TODO change ?
_N_MEMBERS = 64
_N_NON_MEMBERS = _N_MEMBERS
_BATCH_SIZE = 4
_NUM_LABELS = 19
_IGNORE_INDEX = 255
_NUM_WORKERS = 0


def _load_image_processor() -> SegformerImageProcessor:
    return SegformerImageProcessor.from_pretrained(_MODEL_ID)


""" NOTE: If we rather pass datasets via streaming=True
from datasets import load_dataset, interleave_datasets

def _build_audit_dataset():
    _HF_CACHE_DIR.mkdir(exist_ok=True, parents=True)
    # 1. Load as Iterable Datasets
    train_ds = load_dataset(_DATASET_ID, split="train", cache_dir=str(_HF_CACHE_DIR), streaming=True)
    val_ds = load_dataset(_DATASET_ID, split="validation", cache_dir=str(_HF_CACHE_DIR), streaming=True)
    # 2. Take the subsets
    members = train_ds.take(_N_MEMBERS)
    non_members = val_ds.take(_N_NON_MEMBERS)
    # 3. Fix the map functions (must return a dict)
    # Using dictionary unpacking to keep existing columns (image, label) and add 'membership'
    members = members.map(lambda x: {**x, "membership": 1})
    non_members = non_members.map(lambda x: {**x, "membership": 0})
    # 4. Mix the datasets together instead of concatenating
    dataset = interleave_datasets([members, non_members])
    return dataset
"""


def _build_audit_dataset() -> MIADataset:
    """Build an audit dataset mixing CityScapes train (members) and val (non-members).

    The resulting HuggingFace dataset has columns:
    - ``image``: PIL Image
    - ``label``: PIL Image (segmentation mask)
    - ``membership``: int (1 = member, 0 = non-member)
    """

    from datasets import Image, concatenate_datasets
    from huggingface_hub import hf_hub_download

    # Download just ONE parquet file out of the many in the repository
    file_path = hf_hub_download(repo_id=_DATASET_ID, filename="data/train-00000-of-00014.parquet", repo_type="dataset")
    members = load_dataset("parquet", data_files=file_path, split="train")

    nonmembers_file_path = hf_hub_download(
        repo_id=_DATASET_ID, filename="data/test-00000-of-00007.parquet", repo_type="dataset"
    )
    non_members = load_dataset("parquet", data_files=nonmembers_file_path, split="train")

    # Cast raw byte columns to Image so they decode to PIL Images
    members = members.cast_column("image", Image()).cast_column("semantic_segmentation", Image())
    non_members = non_members.cast_column("image", Image()).cast_column("semantic_segmentation", Image())

    members = members.select(range(_N_MEMBERS))
    non_members = non_members.select(range(_N_NON_MEMBERS))

    # Map functions for standard datasets (add the new column)
    members = members.add_column("membership", [1] * len(members))
    non_members = non_members.add_column("membership", [0] * len(non_members))

    # Now concatenate_datasets works perfectly because they are standard local datasets!
    dataset = concatenate_datasets([members, non_members])

    return MIADataset(dataset)


def _segmentation_dataloader_builder(
    dataset: MIADataset,
    batch_size: int = _BATCH_SIZE,
) -> DataLoader:
    """Build a DataLoader that preprocesses images with the SegFormer image processor.

    Each batch is a ``SegmentationBatch`` tuple of
    ``(pixel_values: Tensor[B,3,H,W], masks: Tensor[B,H,W])``.
    """
    image_processor = _load_image_processor()

    def _transform(samples):
        images = samples["image"]
        labels = samples["semantic_segmentation"]

        # SegformerImageProcessor expects masks as 2D numpy arrays (H, W) of
        # integer class ids — passing PIL Images breaks channel inference.
        if isinstance(labels, list):
            labels = [np.array(lbl) for lbl in labels]
        else:
            labels = np.array(labels)

        encoded = image_processor(
            images=images,
            segmentation_maps=labels,
            return_tensors="pt",
        )
        return {
            "pixel_values": encoded["pixel_values"],
            "mask": encoded["labels"],
        }

    hf_ds = dataset.huggingface_dataset.with_transform(_transform)

    def _collate(batch) -> SegmentationBatch:
        pixel_values = torch.stack([sample["pixel_values"] for sample in batch])
        masks = torch.stack([sample["mask"] for sample in batch])
        return pixel_values, masks

    return DataLoader(
        hf_ds,  # type: ignore[arg-type]
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=_collate,
        num_workers=_NUM_WORKERS,
    )


def _load_segformer_wrapper() -> HuggingfaceImageSegmentationWrapper:
    model = SegformerForSemanticSegmentation.from_pretrained(_MODEL_ID)
    return HuggingfaceImageSegmentationWrapper(
        model=model,
        num_labels=_NUM_LABELS,
        ignore_index=_IGNORE_INDEX,
    )


SEGFORMER_CITYSCAPES = PanameUseCase(
    name="segformer_cityscapes",
    model_wrapper_factory=_load_segformer_wrapper,
    audit_dataset_factory=_build_audit_dataset,
    dataloader_builder=_segmentation_dataloader_builder,
    target_model_name=_MODEL_ID,
)
