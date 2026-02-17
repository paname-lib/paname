# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

# Import API stuffs here (VLLM / openai / etc)
import litellm
import numpy as np
from litellm import ModelResponse

from paname.estimator.base import LogprobsEstimator


APIBatch = list  # or Sequence ?

# This will depend on the API response types
APIBatchLoss = np.ndarray
APIBatchLogits = np.ndarray
APIBatchLogprobs = np.ndarray


class APIClientWrapper:
    def __init__(self, addr: str = "http://localhost:8000/v1", model: str = "gpt-4", api_lib: str = "openai"):
        self.api_lib = api_lib.lower()
        self.addr = addr
        self.model = model

    def get_model_logprobs(self, prompt: str, topK: int):
        response = litellm.completion(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            # prompt = prompt,
            api_base=self.addr,
            logprobs=True,
            top_logprobs=topK,
            # drop_params=True  # if added : the code won't crash if logprobs aren't supported
        )

        if isinstance(response, ModelResponse):
            if response.choices and len(response.choices) > 0:
                choice = response.choices[0]
                return choice.logprobs

        return None


class LLMAPIGetSignal(LogprobsEstimator[APIBatch, APIBatchLogprobs]):
    def __init__(self, model, api_addr):
        self.model = model
        self.api_client = APIClientWrapper(addr=api_addr)

    def get_logprobs(self, batch: APIBatch, topK: int = 5) -> APIBatchLogprobs:
        logprobs = []
        for item in batch:
            logprob = self.api_client.get_model_logprobs(item, topK)
            logprobs.append(logprob)
        return np.array(logprobs)
