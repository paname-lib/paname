# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Signal Extraction for LLM exposed over API.
Note : works for causal LLMs only
# TODO : devoir préciser le <start> token ?
"""

import numpy as np
from datasets import Dataset
import requests
from typing import List, Dict
from paname.signal_extractor.base import LogprobsEstimator
from llama_cpp import Llama



# TODO : replace with np.ndarrays and convert in the code
LLMBatch = Dataset | Dict
LLMBatchLogprobs = np.ndarray
LLMBatchPerplexity = np.ndarray


class Connector:
    """Creates the API Client that will be used for extraction.

    #TODO : description od the class

        Parameters
        ----------

        url : str
            The url of the exposed server API.
            - for vLLM
            - #TODO for llama.cpp
        type_lib : str
            The type of python SDK the user is going with
            to request the API. (OpenAI-API, vLLM, python-requests, ...)
            # TODO : evaluate if necessary
        type_api : str
            The server API type. We focus on vLLM et Llama.cpp.

        model : str
            The model instantiated on the API.
            #TODO : evaluate if necessary
        api_key : str
            Optional.
            The key used to connect to the API.
    """
    VLLM = "vllm"
    LLAMACPP = "llama_cpp"
    VALID_APIS = ["vllm", "llama_cpp"]

    def __init__(self, url : str, api_type : str, api_key: str = "", ignore_proxy : bool = False):
        if api_type not in self.VALID_APIS:
            raise ValueError(f"api_type must be one of {self.VALID_APIS}")
        self.api_type = api_type

        self.url = url.rstrip('/')

        llm = Llama(
            model_path="model.gguf",
            n_ctx=2048,
            n_threads=8,   # tune for your CPU
        )

        self.session = requests.Session()
        if api_key:
            self.session.headers.update({"Authorization": f"Bearer {api_key}"})

        if ignore_proxy:
            self.session.trust_env = False 
            self.session.proxies = {
                "http": None,
                "https": None,
            }



class APILanguageModelingSignalExtractor(LogprobsEstimator[LLMBatch, LLMBatchLogprobs]):
    """Signal extractor from API endpoint for LLM.

    Maybe the logits part is not necessary
    # TODO : description

        Parameters
        ----------

        connector : Connector
            The client that will allow the user to connect to the API.
        logprobs : bool, default=True
            Wether the user wants to retrieve the logprobs.
        logits : bool, default=False
            Wether the user wants to retrieve the logits.
            (Not possible most of the times).
        perplexity : bool, default=False
            Wether the user wants to retrieve the perplexity.
        prompt: str --> Same thing than LLMBatch ???
            The prompt to extract signal from.
        nb_logprobs : int, default=20
            Number of logprobs to retrieve for each token.
            If negative value is provided, it is assusmed that full voacbulary is available
        nb_logits : int, default=20
            Number of logits to retrieve for each token.
        'proche_en_proche' : bool, default=True
            Must evaluate one token at a time.

    """

    def __init__(
        self,
        connector : Connector,
        nb_logprobs: int
    ):
        self.connector = connector
        self.nb_logprobs = nb_logprobs if nb_logprobs > 0 else 2**32 - 1

    def get_logprobs(self, batch : LLMBatch) -> LLMBatchLogprobs:
        logprobs = []
        for prompt in batch :
            logprobs.append(self._get_single_logprobs(prompt))
        return logprobs
    
    def get_perplexity(self, batch : LLMBatch) -> LLMBatchPerplexity :
        perplexity = []
        for prompt in batch :
            perplexity.append(self._get_single_perplexity(prompt))
        return perplexity

    def _get_single_logprobs(self, prompt: str) -> List[float]:
        tokens = self._tokenize(prompt)
        print(tokens)
        if len(tokens) <= 1 :
            return []
        
        logprobs_list = []
        
        if self.connector.api_type == Connector.LLAMACPP :
            for i in range(1, len(tokens)) :
                tmp_tokens = tokens[:i]
                target_token = tokens[i]

                payload = {
                    "tokens" : tmp_tokens
                }

                response = self.connector.session.post(
                    f"{self.connector.url}/detokenize", 
                    json=payload
                ).json()
                tmp_prompt = response["content"]

                payload = {
                    "prompt": tmp_prompt,
                    "n_predict": 1,
                    "n_probs": self.nb_logprobs,
                    "temperature": 0, # TODO : configurable ?
                    "stream": False
                }

                response = self.connector.session.post(
                    f"{self.connector.url}/completions", 
                    json=payload
                ).json()

                completion_probabilities = response["completion_probabilities"][0]

                if completion_probabilities["id"] == target_token:
                        logprobs_list.append(completion_probabilities["logprob"])
                else:
                    found = False
                    for token in completion_probabilities["top_logprobs"]:
                        if token["id"] == target_token:
                            logprobs_list.append(token["logprob"])
                            found = True
                            break
                    
                    if not found: #case where nb_logprbs < vocab size
                        logprobs_list.append(-20.0)

            return logprobs_list
        
        else :
            return []
    
    def _get_single_perplexity(self, prompt: str) -> float :
        logprobs_list = self._get_single_logprobs(prompt)
        print(logprobs_list)
        if not logprobs_list:
            return float('inf')
        
        avg_neg_loglikelihood = -(np.sum(logprobs_list) / len(logprobs_list))
        return np.exp(avg_neg_loglikelihood)

    def _tokenize(self, text: str) -> List[float] :
        if self.connector.api_type == Connector.LLAMACPP :
            endpoint = f"{self.connector.url}/tokenize"
            response = self.connector.session.post(endpoint, json={"content": text})
            response.raise_for_status()
            return response.json().get("tokens", [])
        else :
            return []





# IDEES
# RECUPERER LE VOCABULAIrE AVEC UNE PREmIERE REQUEte -> pour calculer la perplexity de proche en proche
# REFAIRE LA TOKENISATION A LA MAIN DE CHAQUE REQUETE
# OBTENIR LOGPROBS