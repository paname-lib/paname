# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

# pylint: disable=redefined-outer-name

import json
import logging
import logging.config
from collections.abc import Callable

import numpy as np
from datasets import DatasetDict, concatenate_datasets, load_dataset
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    PreTrainedModel,
    PreTrainedTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

from paname.config import env_config
from paname.extraction_techniques.mia.min_k_prob import MinKProbMIA
from paname.io.dataset import MIADataset
from paname.metrics.mia import MIAResult
from paname.reporting import generate_mia_report
from paname.signal_extraction.model_wrappers.huggingface_lm import (
    HuggingfaceLanguageModelingWrapper,
)


logging.config.dictConfig(json.loads(env_config.logging_conf_str))
logger = logging.getLogger(name="scripts")

MODEL_NAME = "gpt2"  # "LucasMagnana/gpt2-perplexity_mia"
OUTPUT_DIR = "output/"
set_seed(42)


def get_tokenizer_and_model(model_name: str) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    model = AutoModelForCausalLM.from_pretrained(model_name)
    # preprocessing
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = model.config.eos_token_id
    return model, tokenizer


def finetune_model(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizer, dataset: DatasetDict, collate_fn: Callable
) -> PreTrainedModel:
    """
    See:
      - https://huggingface.co/learn/llm-course/chapter7/3
      - https://huggingface.co/docs/transformers/tasks/masked_language_modeling
    """
    training_args = TrainingArguments(
        "output/test-trainer-huggingface-MLM",
        num_train_epochs=8,
    )

    trainer = Trainer(
        model,
        training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        data_collator=collate_fn,
        processing_class=tokenizer,
    )
    trainer.train()
    model.push_to_hub("gpt2-perplexity_mia")  # type: ignore
    return model


def get_dataloader(dataset: MIADataset) -> DataLoader:
    return tqdm(DataLoader(dataset, batch_size=8))  # type: ignore


if __name__ == "__main__":

    ########################### USER USE-CASE #############################

    # IMDB Dataset
    imdb_dataset = load_dataset("imdb")
    imdb_dataset.set_format(columns=["text"])  # type: ignore

    imdb_dataset = DatasetDict(
        {
            "train": imdb_dataset["train"].shuffle(seed=42).select(range(800)),  # type: ignore
            "test": imdb_dataset["test"].shuffle(seed=41).select(range(200)),  # type: ignore
        }
    )

    # Preprocessing
    user_model, user_tokenizer = get_tokenizer_and_model(MODEL_NAME)

    if MODEL_NAME == "gpt2":

        def tokenize(x, tokenizer: PreTrainedTokenizer):
            result = tokenizer(x["text"], truncation=True, padding="max_length", max_length=512)
            return result

        # Data Collator automatically handles labels creation
        user_collate_fn = DataCollatorForLanguageModeling(tokenizer=user_tokenizer, mlm=False)

        # Model training / fine-tuning
        user_tokenized_datasets = imdb_dataset.map(tokenize, fn_kwargs={"tokenizer": user_tokenizer}, batched=True)
        user_model = finetune_model(user_model, user_tokenizer, user_tokenized_datasets, user_collate_fn)

    ########################### USER DEFINED : Paname Adapters #############################

    # Instanciate Signal Extractor
    signal_extractor = HuggingfaceLanguageModelingWrapper(user_model, user_tokenizer)
    # Add the membership information and build the MIADataset
    train_imdb_dataset = imdb_dataset["train"].map(lambda _: {"membership": 1})
    test_imdb_dataset = imdb_dataset["test"].map(lambda _: {"membership": 0})

    dataset = MIADataset(concatenate_datasets([train_imdb_dataset, test_imdb_dataset]))

    ########################### RUN mia_min_k_prob #############################
    k_list = [5, 10, 15, 20, 25, 30]
    mias = [MinKProbMIA(signal_extractor, k=k) for k in k_list]

    mia_scores = [mia.compute_mia_score(dataset, get_dataloader) for mia in mias]
    membership_audit = np.array(dataset.huggingface_dataset["membership"])

    mia_results = [MIAResult(membership_audit, mia_scores) for mia_scores in mia_scores]

    md_path = generate_mia_report(
        results={f"MinKProbMIA_{k}": mia_result for k, mia_result in zip(k_list, mia_results)},
        output_dir=OUTPUT_DIR,
        title="MIA Report — Synthetic Classification",
        target_model_name=MODEL_NAME,
    )
    print(f"Report written to: {md_path}")
