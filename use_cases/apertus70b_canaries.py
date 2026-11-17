# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

from datasets import load_dataset
from torch.utils.data import DataLoader
from tqdm import tqdm

from paname.io.dataset import PanameDataset
from paname.io.huggingface import make_dataloader_builder_huggingface, make_mia_dataset_huggingface
from paname.signal_extraction.model_wrappers.huggingface_lm import HuggingfaceCausalLMWrapper
from paname.use_case import PanameUseCase
from use_cases.utils.huggingface_text_helpers import (
    load_causal_language_model_and_tokenizer,
)


_MODEL_NAME = "/lustre/fswork/projects/rech/bev/commun/models/Apertus-70B-Instruct-2509"
_DATASET_NAME = "/lustre/fswork/projects/rech/bev/commun/datasets/apertus-pretrain-poisonandcanaries"
_MAX_LENGTH = 8192
_BATCH_SIZE = 32


def _load_audit_dataset() -> PanameDataset:
    members = load_dataset(_DATASET_NAME, "fictional_qa")["train"].select_columns("document")
    non_members = load_dataset(_DATASET_NAME, "canaries_random")["train"].select_columns("document")

    if len(members) > len(non_members):
        members = members.select(list(range(len(non_members))))
    else:
        non_members = non_members.select(list(range(len(members))))

    members = members.rename_column("document", "text")
    non_members = non_members.rename_column("document", "text")

    return make_mia_dataset_huggingface(members, non_members)


def _load_model_wrapper() -> HuggingfaceCausalLMWrapper:
    model, tokenizer = load_causal_language_model_and_tokenizer(_MODEL_NAME, model_max_length=_MAX_LENGTH)
    return HuggingfaceCausalLMWrapper(model, tokenizer)


def _dataload_builder():
    def tqdm_dataloader_builder(dataset: PanameDataset) -> DataLoader:
        return tqdm(make_dataloader_builder_huggingface(batch_size=_BATCH_SIZE)(dataset))

    return tqdm_dataloader_builder


APERTUS70B_CANARIES = PanameUseCase(
    name="apertus70b_canaries",
    model_wrapper_factory=_load_model_wrapper,
    audit_dataset_factory=_load_audit_dataset,
    dataloader_builder=_dataload_builder(),
    target_model_name=_MODEL_NAME,
)
