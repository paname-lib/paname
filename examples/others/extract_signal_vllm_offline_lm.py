# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

# pylint: disable=redefined-outer-name

import json
import logging
import logging.config
import random

from datasets import Dataset
from huggingface_hub import snapshot_download
from paname_core.config import env_config
from paname_core.signal_extraction.model_wrappers.vllm_offline_lm import VllmModelWrapper


logging.config.dictConfig(json.loads(env_config.logging_conf_str))
logger = logging.getLogger(name="scripts")


if __name__ == "__main__":
    ########################### USER USE-CASE #############################

    # Text Dataset
    user_texts = ["".join(random.choices("abcdefghijklmnopqrstuvwxyz", k=40)) for _ in range(10)]
    arrow_dataset_list_of_dict = [{"text": text} for _, text in enumerate(user_texts)]
    full_dataset = Dataset.from_list(arrow_dataset_list_of_dict)

    # Downloading language model
    safetensor_path = snapshot_download(repo_id="HuggingFaceTB/SmolLM2-135M")

    # Instantiating GGUF Signal Extractor
    signal_extractor = VllmModelWrapper(model_path=safetensor_path, model_max_length=512)

    ########################### RUN _preprocess_batch #############################
    def get_preprocessed_batch(signal_extractor, batch):
        preprocessed_batch = signal_extractor._preprocess_batch(batch)
        print("\nPreprocessed and truncated input sequences : \n", preprocessed_batch)

    get_preprocessed_batch(signal_extractor, full_dataset)
    # Note : this function is not supposed to be called by the user.
    # A custom preprocessing function can be used.

    ########################### RUN get_causal_logprobs #######################
    def get_causal_logprobs(signal_extractor, batch):
        causal_logprobs = signal_extractor.get_causal_logprobs(batch)
        print("\nFor each input sequence, causal logprobs for each token : \n", causal_logprobs)

    get_causal_logprobs(signal_extractor, full_dataset)

    ########################### RUN get_loss ###############################
    def get_loss(signal_extractor, batch):
        loss = signal_extractor.get_loss(batch)
        print("\nor each input sequence, loss of the input : \n", loss)

    get_loss(signal_extractor, full_dataset)
