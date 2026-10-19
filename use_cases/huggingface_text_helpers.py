# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

from collections.abc import Callable, Mapping
from typing import Any, Protocol

from datasets import DatasetDict, load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BatchEncoding,
    PreTrainedModel,
    PreTrainedTokenizer,
    Trainer,
    TrainingArguments,
)


class _TokenIdPaddingTokenizer(Protocol):
    """Structural type of the tokenizer attributes read by the token-ID batch preprocessing hook."""

    pad_token_id: int | None
    eos_token_id: int | None
    name_or_path: str


def load_causal_language_model_and_tokenizer(
    model_name: str, model_max_length=None
) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    model = AutoModelForCausalLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name, model_max_length=model_max_length)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = model.config.eos_token_id  # type: ignore
    return model, tokenizer


def load_tokenizer(model_name: str, model_max_length=None, model=None) -> PreTrainedTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(model_name, model_max_length=model_max_length)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = model.config.eos_token_id  # type: ignore
    return tokenizer


def load_imdb_dataset(seed: int, n_train: int, n_test: int) -> DatasetDict:
    imdb_dataset = load_dataset("stanfordnlp/imdb")
    imdb_dataset.set_format(columns=["text"])  # type: ignore
    return DatasetDict(
        {
            "train": imdb_dataset["train"].shuffle(seed=seed).select(range(n_train)),  # type: ignore
            "test": imdb_dataset["test"].shuffle(seed=seed - 1).select(range(n_test)),  # type: ignore
        }
    )


def make_token_id_batch_preprocessor(
    tokenizer: _TokenIdPaddingTokenizer, max_length: int
) -> Callable[[Mapping[str, Any]], BatchEncoding]:
    """Return a wrapper preprocessing hook for batches of token-ID sequences.

    Wrappers whose default preprocessing only accepts text (e.g.
    ``HuggingfaceCausalLMWrapper``) can be constructed with the returned
    function as their ``custom_preprocess_batch`` hook to accept the
    pre-tokenized sequences scored by the discoverable extraction evaluator:
    each sequence of token IDs is right-truncated to ``max_length`` and
    right-padded to the longest sequence of the batch, mirroring the
    wrapper's text path (``truncation=True, padding=True, max_length=...``).

    Parameters
    ----------
    tokenizer : _TokenIdPaddingTokenizer
        The tokenizer of the wrapped model; its pad token (or EOS token as
        a fallback) pads the batch.
    max_length : int
        The wrapper context length each sequence is right-truncated to.

    Returns
    -------
    Callable[[Mapping[str, Any]], BatchEncoding]
        A preprocessing function mapping a ``{"text": ...}`` batch of token
        ID sequences to a ``BatchEncoding`` with ``input_ids`` and
        ``attention_mask``.

    Raises
    ------
    ValueError
        If the tokenizer has neither a pad token nor an EOS token.
    """
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_token_id is None:
        raise ValueError(
            f"Tokenizer {tokenizer.name_or_path!r} has neither a pad token nor an EOS token to pad token-ID batches."
        )

    def preprocess_token_id_batch(batch: Mapping[str, Any]) -> BatchEncoding:
        sequences = [list(token_ids)[:max_length] for token_ids in batch["text"]]
        batch_length = max(len(sequence) for sequence in sequences)
        input_ids = [sequence + [pad_token_id] * (batch_length - len(sequence)) for sequence in sequences]
        attention_mask = [[1] * len(sequence) + [0] * (batch_length - len(sequence)) for sequence in sequences]
        return BatchEncoding(data={"input_ids": input_ids, "attention_mask": attention_mask})

    return preprocess_token_id_batch


def tokenize_text_batch(batch, tokenizer: PreTrainedTokenizer, max_length: int):
    return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=max_length)


def finetune_language_model(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    dataset: DatasetDict,
    collate_fn,
    output_dir: str,
    num_train_epochs: int | float | None = None,
) -> PreTrainedModel:
    training_kwargs = {}
    if num_train_epochs is not None:
        training_kwargs["num_train_epochs"] = num_train_epochs

    training_args = TrainingArguments(output_dir, **training_kwargs)
    trainer = Trainer(
        model,
        training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        data_collator=collate_fn,
        processing_class=tokenizer,
    )
    trainer.train()
    return model
