# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

# pylint: disable=redefined-outer-name

import logging
import random

from datasets import Dataset
from huggingface_hub import hf_hub_download

from paname.config import configure_logging
from paname.signal_extraction.model_wrappers.gguf_lm import GGUFModelWrapper


logger = logging.getLogger("paname.examples." + __name__)


if __name__ == "__main__":
    configure_logging()
    ########################### USER USE-CASE #############################

    # Text Dataset
    rng = random.Random(42)
    user_texts = ["".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=40)) for _ in range(10)]
    arrow_dataset_list_of_dict = [{"text": text} for _, text in enumerate(user_texts)]
    full_dataset = Dataset.from_list(arrow_dataset_list_of_dict)

    # Downloading language model
    model_path = hf_hub_download(
        repo_id="QuantFactory/SmolLM-135M-GGUF", filename="SmolLM-135M.Q4_0.gguf", revision="main"
    )

    # Instantiating GGUF Signal Extractor
    signal_extractor = GGUFModelWrapper(model_path=model_path, n_ctx=512, n_batch=32, n_threads=2)

    ########################### RUN _preprocess_batch #############################
    def get_preprocessed_batch(signal_extractor, batch):
        preprocessed_batch = signal_extractor._preprocess_batch(batch)
        print("\nPreprocessed tokenized, and truncated input sequences : \n", preprocessed_batch)

    get_preprocessed_batch(signal_extractor, full_dataset)
    # Note : this function is not supposed to be called by the user.
    # A custom preprocessing function can be used.

    ########################### RUN get_logits #############################
    def get_full_logits_distribution(signal_extractor, batch):
        logits = signal_extractor.get_logits(batch)
        print("\nFor each input sequence, full logits distribution for each token : \n", logits)

    get_full_logits_distribution(signal_extractor, full_dataset)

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

    ########################### Closing Llama.cpp instance ###############################
    signal_extractor.close()
