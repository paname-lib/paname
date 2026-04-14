# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""SegFormer semantic segmentation use case on CityScapes.

This use case audits ``nvidia/segformer-b0-finetuned-cityscapes-1024-1024``
(b0 variant for reasonable compute) for training-data memorisation via
Membership Inference Attacks.

The CityScapes dataset is loaded from HuggingFace (``logicbear/cityscapes``).
Members are drawn from the *train* split, non-members from the *validation*
split.  We use the fine-grained label map which the SegFormer CityScapes
models were trained on (19 classes, void = 255).
"""

import logging

import torch
from datasets import Dataset as ArrowDataset, load_dataset
from torch.utils.data import DataLoader
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

from paname.config import _HF_CACHE_DIR
from paname.io.dataset import MIADataset
from paname.signal_extraction.model_wrappers.huggingface_image_segmentation import (
    HuggingfaceImageSegmentationWrapper,
    SegmentationBatch,
)
from paname.use_cases.base import PanameUseCase


logger = logging.getLogger(name="paname")

_MODEL_ID = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"
_DATASET_ID = "logicbear/cityscapes"
_N_MEMBERS = 50
_N_NON_MEMBERS = 50
_BATCH_SIZE = 4
_NUM_LABELS = 19
_IGNORE_INDEX = 255


def _load_image_processor() -> SegformerImageProcessor:
    return SegformerImageProcessor.from_pretrained(_MODEL_ID)


def _build_audit_dataset() -> MIADataset:
    """Build an audit dataset mixing CityScapes train (members) and val (non-members).

    The resulting HuggingFace dataset has columns:
    - ``image``: PIL Image
    - ``label``: PIL Image (segmentation mask)
    - ``membership``: int (1 = member, 0 = non-member)
    """
    _HF_CACHE_DIR.mkdir(exist_ok=True, parents=True)

    train_ds = load_dataset(_DATASET_ID, split="train", cache_dir=str(_HF_CACHE_DIR))
    val_ds = load_dataset(_DATASET_ID, split="validation", cache_dir=str(_HF_CACHE_DIR))

    members = train_ds.select(range(min(_N_MEMBERS, len(train_ds))))
    non_members = val_ds.select(range(min(_N_NON_MEMBERS, len(val_ds))))

    def _to_records(split_ds, membership_value):
        for row in split_ds:
            yield {
                "image": row["image"],
                "label": row["fine_label"],
                "membership": membership_value,
            }

    def _generator():
        yield from _to_records(members, 1)
        yield from _to_records(non_members, 0)

    arrow_ds = ArrowDataset.from_generator(_generator, cache_dir=str(_HF_CACHE_DIR))
    return MIADataset(arrow_ds)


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
        labels = samples["label"]

        # SegformerImageProcessor returns pixel_values and optionally labels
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
