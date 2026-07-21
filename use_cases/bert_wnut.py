# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Use case: Fine-tuned BERT NER model on WNUT-17.

Fine-tunes ``bert-base-cased`` on a small subset of WNUT-17 for token
classification (NER), following the approach from the HuggingFace docs:
https://huggingface.co/docs/transformers/tasks/token_classification

The train split is used as *members* and the test split as *non-members*.
"""

import functools

from datasets import Dataset as ArrowDataset
from datasets import DatasetDict, concatenate_datasets, load_dataset
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    PreTrainedModel,
    PreTrainedTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

from paname.config import _CACHE_PATH
from paname.io.dataset import MIADataset
from paname.signal_extraction.model_wrappers.huggingface_token_classification import (
    HuggingfaceTokenClassificationWrapper,
)
from paname.use_case import PanameUseCase


_MODEL_NAME = "distilbert-base-uncased"
_NUM_LABELS = 13
_SEED = 42
_N_TRAIN = 50
_N_TEST = 50
_BATCH_SIZE = 8
_OUTPUT_DIR = str(_CACHE_PATH / "test-trainer-huggingface-ner-wnut17")
_N_EPOCH_FINETUNING = 5


def _load_model_and_tokenizer(model_name: str) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(model_name, num_labels=_NUM_LABELS)
    return model, tokenizer


@functools.lru_cache(maxsize=1)
def _load_wnut17_dataset() -> DatasetDict:
    set_seed(_SEED)
    raw = load_dataset("leondz/wnut_17", revision="refs/convert/parquet")
    raw.set_format(columns=["tokens", "ner_tags"])  # type: ignore
    return DatasetDict(
        {
            "train": raw["train"].shuffle(seed=_SEED).select(range(_N_TRAIN)),  # type: ignore
            "test": raw["test"].shuffle(seed=_SEED - 1).select(range(_N_TEST)),  # type: ignore
        }
    )


def _align_labels_with_tokens(labels: list[int], word_ids: list[int | None]) -> list[int]:
    """Map word-level NER labels to subtoken positions.

    * Special tokens (``word_id is None``) get ``-100``.
    * The first subtoken of each word keeps the original label.
    * Continuation subtokens get ``-100`` (ignored by the loss).
    """
    aligned: list[int] = []
    previous_word_idx: int | None = None
    for word_idx in word_ids:
        if word_idx is None:
            aligned.append(-100)
        elif word_idx != previous_word_idx:
            aligned.append(labels[word_idx])
        else:
            aligned.append(-100)
        previous_word_idx = word_idx
    return aligned


def _tokenize_and_align_labels(
    examples: dict,
    tokenizer: PreTrainedTokenizer,
) -> dict:
    tokenized = tokenizer(
        examples["tokens"],
        truncation=True,
        is_split_into_words=True,
    )
    all_labels = examples["ner_tags"]
    new_labels = []
    for i, labels in enumerate(all_labels):
        word_ids = tokenized.word_ids(batch_index=i)
        new_labels.append(_align_labels_with_tokens(labels, word_ids))
    tokenized["labels"] = new_labels
    return tokenized  # type: ignore


def _finetune_ner_model(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    dataset: DatasetDict,
) -> PreTrainedModel:
    """Fine-tune a token classification model on the train split."""
    tokenized_dataset = dataset.map(
        _tokenize_and_align_labels,
        fn_kwargs={"tokenizer": tokenizer},
        batched=True,
        remove_columns=dataset["train"].column_names,
    )
    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)
    training_args = TrainingArguments(
        _OUTPUT_DIR,
        num_train_epochs=_N_EPOCH_FINETUNING,
        learning_rate=2e-5,
        weight_decay=0.01,
        per_device_train_batch_size=_BATCH_SIZE,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["test"],
        data_collator=data_collator,
        processing_class=tokenizer,
    )
    trainer.train()
    return model


def _build_membership_mia_dataset(member_dataset: ArrowDataset, non_member_dataset: ArrowDataset) -> MIADataset:
    members = member_dataset.map(lambda _: {"membership": 1})
    non_members = non_member_dataset.map(lambda _: {"membership": 0})
    return MIADataset(concatenate_datasets([members, non_members]))


def _load_audit_dataset() -> MIADataset:
    wnut_dataset = _load_wnut17_dataset()
    return _build_membership_mia_dataset(wnut_dataset["train"], wnut_dataset["test"])


def _load_model_wrapper() -> HuggingfaceTokenClassificationWrapper:
    wnut_dataset = _load_wnut17_dataset()
    model, tokenizer = _load_model_and_tokenizer(_MODEL_NAME)
    finetuned_model = _finetune_ner_model(model, tokenizer, wnut_dataset)
    return HuggingfaceTokenClassificationWrapper(finetuned_model, tokenizer)


def _collate_fn(batch: list[dict]) -> dict:
    """Collate variable-length token sequences into lists (no stacking)."""
    return {key: [sample[key] for sample in batch] for key in batch[0]}


def _dataloader_builder(dataset: MIADataset, batch_size: int = _BATCH_SIZE) -> DataLoader:
    return DataLoader(
        dataset.huggingface_dataset,  # type: ignore
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=_collate_fn,
    )


BERT_WNUT17 = PanameUseCase(
    name="wnut17_bert_ner",
    model_wrapper_factory=_load_model_wrapper,
    audit_dataset_factory=_load_audit_dataset,
    dataloader_builder=_dataloader_builder,
    target_model_name=_MODEL_NAME,
)
