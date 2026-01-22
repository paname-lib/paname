# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import numpy as np

# Import API stuffs here (VLLM / openai / etc)
from openai import OpenAI

from paname.estimator.base import LogitsEstimator, LossEstimator


APIBatch = list  # or Sequence ?

# This will depend on the API response types
APIBatchLoss = np.ndarray
APIBatchLogits = np.ndarray
APIBatchLogprobs = np.ndarray


class APIClientWrapper:
    """
    Wrapper for the API client initialization and configuration.
    Wraps different functions for different API libraries (VLLM, Ollama, llama.cpp, etc).

    :param api_key: API key for authentication
    :type api_key: str
    :param api_lib: API library to use (default: "vllm")
    :type api_lib: str
    """

    def __init__(
        self, api_key: str, api_lib: str = "vllm", addr: str = "http://localhost:8000/v1", model: str = "gpt-4"
    ):
        self.api_key = api_key
        self.api_lib = api_lib
        self.addr = addr
        self.model = model
        self.client = None
        self.loss = None
        self.logprobs = None
        self.logits = None

    def get_model_logprobs(self, prompt: str, topK: int):
        match self.api_lib:
            case "openai":
                # OpenAI specific logprob retrieval
                # This is just a template - not sure it works as is
                self.client = OpenAI(base_url=self.addr, api_key=self.api_key)
                response = self.client.chat.completions.create(
                    model=self.model, messages=[{"role": "user", "content": prompt}], logprobs=True, top_logprobs=topK
                )
                logprobs = response.choices[0].logprobs
                return logprobs

            case "vllm":
                # VLLM specific loss retrieval if any
                pass
            case "ollama":
                # Ollama specific loss retrieval if any
                pass
            case "llama.cpp":
                # llma.cpp specific loss retrieval if any
                pass
            case _:
                raise ValueError(f"Unsupported API library: {self.api_lib}")
        # return loss
        pass

    def get_model_logits(self, client, topK: int):
        # same stuff here
        logits = []
        return logits

    def get_model_loss(self, client):
        # same stuff here
        loss = []
        return loss


class LLMAPIWrapper(LossEstimator[APIBatch, APIBatchLoss], LogitsEstimator[APIBatch, APIBatchLogits]):
    """
    Wrapper for LLM API interactions to retrieve loss and logits.
    """

    def __init__(self, model: str, api_lib: str = "vllm", topK_logprobs: int = 3, topK_logits: int = 3):
        self.model = model
        self.api_lib = api_lib
        self.topK_logprobs = topK_logprobs
        self.topK_logits = topK_logits

        # Connect to API
        self.api_client = APIClientWrapper(api_lib=api_lib, api_key="")

    def get_loss(self, batch: APIBatch) -> APIBatchLoss:
        """
        Standardized access to the loss via the LLM API

        :param batch: input batch made of features and labels
        :type batch: APIBatch
        :return: loss for each individual item in the input batch
        :rtype: APIBatchLoss
        """
        losses = []
        for item in batch:
            loss = self.api_client.get_model_loss(item)
            losses.append(loss)
        return np.array(losses)

    def get_logits(self, batch: APIBatch) -> APIBatchLogits:
        """
        Standardized access to the logits via the LLM API

        :param batch: input batch made of features and labels
        :type batch: APIBatch
        :return: logits of the model for each feature in the input batch
        :rtype: APIBatchLogits
        """
        logits = []
        for item in batch:
            logit = self.api_client.get_model_logits(item, self.topK_logits)  # placeholder
            logits.append(logit)
        return np.array(logits)

    def get_logprobs(self, batch: APIBatch) -> APIBatchLogits:
        # Logprobs for Gemini : https://developers.googleblog.com/unlock-gemini-reasoning-with-logprobs-on-vertex-ai/
        """
        Standardized access to the logprobs via the LLM API

        :param batch: input batch made of features and labels
        :type batch: APIBatch
        :return: logprobs of the model for each feature in the input batch
        :rtype: APIBatchLogits
        """
        logprobs = []
        for item in batch:
            logprob = self.api_client.get_model_logprobs(item, self.topK_logprobs)  # placeholder
            logprobs.append(logprob)
        return np.array(logprobs)
