# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

# pylint: disable=redefined-outer-name

import json
import logging
import logging.config

from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BatchEncoding,
    PreTrainedModel,
    PreTrainedTokenizer,
)

from paname.config import env_config
from paname.signal_extractor.huggingface_language_modeling_signal_extractor import (
    HuggingfaceBatch,
    HuggingfaceLanguageModelingSignalExtractor,
)


logging.config.dictConfig(json.loads(env_config.logging_conf_str))
logger = logging.getLogger(name="scripts")

MODEL_NAME = "gpt2"


def custom_preprocess_batch(batch: HuggingfaceBatch) -> BatchEncoding:
    one_sentence_dataset = "\n\n".join(batch["text"])  # type: ignore
    return user_tokenizer(one_sentence_dataset, return_tensors="pt")  # type: ignore


def get_tokenizer_and_model(model_name: str) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    model = AutoModelForCausalLM.from_pretrained(model_name)
    # preprocessing
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = model.config.eos_token_id
    return model, tokenizer


if __name__ == "__main__":

    ########################### USER USE-CASE #############################

    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    # Preprocessing
    user_model, user_tokenizer = get_tokenizer_and_model(MODEL_NAME)

    ########################### USER DEFINED : Paname Adapters #############################

    # Instanciate Model Wrapper
    custom_wrapped_model = HuggingfaceLanguageModelingSignalExtractor(
        user_model, user_tokenizer, custom_preprocess_batch=custom_preprocess_batch
    )

    logger.info("Computing perplexity, this might take some times...")
    batch_perplexity = custom_wrapped_model.get_perplexity(dataset)

    logger.info("Perplexity : %s", batch_perplexity)  # Perplexity : 25.170399
