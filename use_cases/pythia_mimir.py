# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Pythia + MIMIR use cases.

Pre-configured `PanameUseCase` instances that pair a Pythia target model
with a MIMIR subset (members = The Pile training data, non-members = held-out).

Defaults to Pythia-70m for low-RAM iteration; bump `_MODEL_NAME` to a larger
checkpoint (pythia-2.8b, pythia-6.9b) for more realistic MIA signal.
"""

import json

from datasets import Dataset
from huggingface_hub import hf_hub_download

from paname.io.dataset import MIADataset
from paname.io.huggingface import make_dataloader_builder_huggingface
from paname.signal_extraction.model_wrappers.huggingface_lm import HuggingfaceCausalLMWrapper
from paname.use_case import PanameUseCase
from use_cases.huggingface_text_helpers import (
    load_causal_language_model_and_tokenizer,
)


_MODEL_NAME = "EleutherAI/pythia-70m"
_MAX_LENGTH = 512
_SEED = 42
_N_TRAIN = 32
_N_TEST = 32


def build_mimir_membership_dataset(
    subset_name: str = "pile_cc_ngram_13_0.8",
    cache_dir: str = "cache_100_200_1000_512",
    seed: int = 42,
    n_members: int | None = None,
    n_nonmembers: int | None = None,
) -> Dataset:
    """
    Downloads member and non-member data from the Mimir dataset, ignores neighbors,
    and returns a Hugging Face Dataset with 'text' and 'membership' columns.
    """
    repo_id = "iamgroot42/mimir"

    member_file = f"{cache_dir}/train/{subset_name}.jsonl"
    nonmember_file = f"{cache_dir}/test/{subset_name}.jsonl"

    print(f"Downloading member file: {member_file}...")
    member_path = hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=member_file)

    print(f"Downloading non-member file: {nonmember_file}...")
    nonmember_path = hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=nonmember_file)

    def data_generator():
        # Process Members (Label: 1 - Target's Train Data)
        with open(member_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                # SHORT-CIRCUIT: Stop reading if we hit the limit
                if n_members is not None and i >= n_members:
                    break

                row = json.loads(line)
                if isinstance(row, dict):
                    text_content = row.get("text", str(row))
                else:
                    text_content = str(row)
                yield {"text": text_content, "membership": 1}

        # Process Non-members (Label: 0 - Target's Test Data)
        with open(nonmember_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                # SHORT-CIRCUIT: Stop reading if we hit the limit
                if n_nonmembers is not None and i >= n_nonmembers:
                    break

                row = json.loads(line)
                if isinstance(row, dict):
                    text_content = row.get("text", str(row))
                else:
                    text_content = str(row)
                yield {"text": text_content, "membership": 0}

    print("Compiling Hugging Face Dataset...")
    dataset = Dataset.from_generator(data_generator)
    dataset = dataset.shuffle(seed=seed)

    return dataset


def _load_model_wrapper() -> HuggingfaceCausalLMWrapper:
    model, tokenizer = load_causal_language_model_and_tokenizer(_MODEL_NAME, model_max_length=_MAX_LENGTH)
    return HuggingfaceCausalLMWrapper(model, tokenizer=tokenizer)


def _load_mimir_dataset() -> MIADataset:
    return MIADataset(
        build_mimir_membership_dataset(
            subset_name="pile_cc_ngram_13_0.8", seed=_SEED, n_members=_N_TRAIN, n_nonmembers=_N_TEST
        )
    )


PYTHIA_MIMIR_PILE_13_0_8 = PanameUseCase(
    name="mimir_PYTHIA",
    model_wrapper_factory=_load_model_wrapper,
    audit_dataset_factory=_load_mimir_dataset,
    dataloader_builder=make_dataloader_builder_huggingface(),
    target_model_name=_MODEL_NAME,
)
