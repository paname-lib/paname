# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Pythia + MIMIR use cases.

Pre-configured `PanameUseCase` instances that pair a Pythia target model
with a MIMIR subset (members = The Pile training data, non-members = held-out).

Defaults to Pythia-70m for low-RAM iteration; bump `_MODEL_NAME` to a larger
checkpoint (pythia-2.8b, pythia-6.9b) for more realistic MIA signal.

The reference model used for `Reference-based` MIA defaults to `gpt2` (not trained on The Pile)
The MIMIR paper uses `stabilityai/stablelm-base-alpha-3b-v2` (not added yet).
"""

import json

from datasets import Dataset
from huggingface_hub import hf_hub_download

from paname.io.dataset import MIADataset
from paname.signal_extraction.model_wrappers.huggingface_lm import HuggingfaceCausalLMWrapper
from paname.use_cases.base import PanameUseCase
from paname.use_cases.huggingface_text_helpers import (
    huggingface_dataloader_builder,
    load_causal_language_model_and_tokenizer,
)


_MODEL_NAME = "EleutherAI/pythia-70m"
_REFERENCE_MODEL_NAME = "gpt2"
_MAX_LENGTH = 512
_SEED = 42
_N_TRAIN = 32
_N_TEST = 32

# Subsets reported in the MIMIR paper (Table 1).
MIMIR_SUBSETS = (
    "wikipedia_(en)",
    "github",
    "pile_cc",
    "pubmed_central",
    "arxiv",
    "dm_mathematics",
    "hackernews",
)
MIMIR_NGRAMS = (7, 13)
MIMIR_OVERLAPS = (0.2, 0.8)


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


def _mimir_subset_id(subset: str, ngram: int, overlap: float) -> str:
    return f"{subset}_ngram_{ngram}_{overlap}"


def make_pythia_mimir_use_case(
    subset: str = "pile_cc",
    ngram: int = 13,
    overlap: float = 0.8,
    model_name: str = _MODEL_NAME,
    reference_model_name: str = _REFERENCE_MODEL_NAME,
    n_members: int = _N_TRAIN,
    n_nonmembers: int = _N_TEST,
    seed: int = _SEED,
    max_length: int = _MAX_LENGTH,
) -> PanameUseCase:
    """Build a Pythia + MIMIR `PanameUseCase` for a given subset / n-gram / overlap."""
    subset_id = _mimir_subset_id(subset, ngram, overlap)

    def _load_model_wrapper() -> HuggingfaceCausalLMWrapper:
        model, tokenizer = load_causal_language_model_and_tokenizer(model_name, model_max_length=max_length)
        return HuggingfaceCausalLMWrapper(model, tokenizer=tokenizer)

    def _load_reference_model_wrapper() -> HuggingfaceCausalLMWrapper:
        model, tokenizer = load_causal_language_model_and_tokenizer(
            reference_model_name, model_max_length=max_length
        )
        return HuggingfaceCausalLMWrapper(model, tokenizer=tokenizer)

    def _load_mimir_dataset() -> MIADataset:
        return MIADataset(
            build_mimir_membership_dataset(
                subset_name=subset_id, seed=seed, n_members=n_members, n_nonmembers=n_nonmembers
            )
        )

    short_model = model_name.split("/")[-1]
    return PanameUseCase(
        name=f"mimir_{short_model}_{subset_id}",
        model_wrapper_factory=_load_model_wrapper,
        audit_dataset_factory=_load_mimir_dataset,
        dataloader_builder=huggingface_dataloader_builder,
        target_model_name=model_name,
        reference_model_wrapper_factory=_load_reference_model_wrapper,
    )


PYTHIA_MIMIR_PILE_CC_13_0_8 = make_pythia_mimir_use_case(subset="pile_cc", ngram=13, overlap=0.8)
PYTHIA_MIMIR_WIKIPEDIA_13_0_8 = make_pythia_mimir_use_case(subset="wikipedia_(en)", ngram=13, overlap=0.8)
PYTHIA_MIMIR_GITHUB_13_0_8 = make_pythia_mimir_use_case(subset="github", ngram=13, overlap=0.8)
PYTHIA_MIMIR_ARXIV_13_0_8 = make_pythia_mimir_use_case(subset="arxiv", ngram=13, overlap=0.8)
