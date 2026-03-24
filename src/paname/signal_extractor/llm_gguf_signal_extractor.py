# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""
Signal Extraction for LLM loaded through GGUF files.
"""

import numpy as np
from datasets import Dataset
from typing import Dict
from paname.signal_extractor.base import LogitsEstimator, LossEstimator, LossGradientEstimator
from llama_cpp import Llama
import torch.nn as nn
import torch

GGUFBatch = Dataset | Dict
GGUFBatchLogits = (np.ndarray, np.ndarray)
GGUFBatchPerplexity = np.ndarray
GGUFBatchLoss = np.ndarray # to determine : relevant or not ? Token-level or prompt-level ?


class GGUFSignalExtractor(
    LogitsEstimator[GGUFBatch, GGUFBatchLogits],
    LossEstimator[GGUFBatch, GGUFBatchLoss]) :

    def __init__(
        self,
        model_path : str,
        n_ctx : int,
        n_batch : int,
        n_threads : int,
        n_gpu_layers=-1
    ):
        self.llm = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_batch=n_batch,
            n_threads=n_threads,
            n_gpu_layers=n_gpu_layers,
            logits_all=True
        )
        self.IGNORE_INDEX = self.llm.token_eos() #padding token
        self.criterion = nn.CrossEntropyLoss(reduction="mean", ignore_index=self.IGNORE_INDEX)
        
    def _preprocess_batch(self, batch: GGUFBatch) -> (np.ndarray, np.ndarray) :
        """Preprocessing function that transforms a batch of texts into tokenized and collated data.

        Parameters
        ----------

        batch : GGUFBatch
            A batch containing a `text` key.

        Returns
        -------

        result : (np.ndarray, np.ndarray)
            Tokenized and collated batch and its computed attention mask
        """

        texts = batch["text"]
        if not isinstance(texts, list):
            texts = list(texts)  # useful when a Dataset is used as batch

        # tokenizing prompts
        tokenized_prompts = []
        for text in texts :
            tmp_result = self.llm.tokenize(text.encode("utf-8"))
            tokenized_prompts.append(tmp_result)
        
        max_length = np.max([len(tokenized_prompt) for tokenized_prompt in tokenized_prompts])
        
        # padding and attention mask
        attention_mask = np.zeros(shape=(len(tokenized_prompts), max_length))
        
        
        for (i,tokens) in enumerate(tokenized_prompts) :
            attention_mask[i,: len(tokens)] = 1
            tokenized_prompts[i] = tokens + [self.IGNORE_INDEX] * (max_length - len(tokens))

        batched_tokenized_prompts = np.asarray(tokenized_prompts)
        return (batched_tokenized_prompts, attention_mask)
                

    def get_logits(self, batch : GGUFBatch) -> GGUFBatchLogits:
        """Standardized access to the logits.

        Parameters
        ----------

        batch : HuggingfaceBatch
            A batch containing a `text` column.

        Returns
        -------

        logits : GGUFBatchLogits
            Logits of the model for each token in the input batch.
        """
        (batched_tokenized_prompts, attention_mask) = self._preprocess_batch(batch)
        
        output = []
        for tokens in batched_tokenized_prompts :
            self.llm.eval(tokens)
            output.append(self.llm._scores[:len(tokens)])
        return (np.asarray(output), attention_mask)

    def _get_loss(self, batch : GGUFBatch, temperature : float = 1.0) -> GGUFBatchLoss :
        """Standardized access to the loss with scalable logits with respect to a temperature hyperparameter. Mainly used to compute perplexity.

        Parameters
        ----------

        batch : GGUFBatch
            A batch containing a `text` column.
        
        temperature : 
            An float corresponding to the temperature hyperparameter.

        Returns
        -------

        losses : GGUFBatchLoss
            Loss (self.criterion) for each individual sequence in the input batch.
        """
        (batched_tokenized_prompts, attention_mask) = self._preprocess_batch(batch)
        losses = []
        
        for tokens in batched_tokenized_prompts :
            tmp_losses = []         
            self.llm.eval(tokens)
            logits = torch.tensor(self.llm._scores[:len(tokens)])
            
            tokens_tensor = torch.tensor(tokens).unsqueeze(0)
            y_hat = (logits[:-1, :]) / temperature
            y = tokens_tensor[0, 1:]

            for (i,token) in enumerate(tokens[:-1]): 
                if token == self.IGNORE_INDEX : tmp_losses.append(-100)
                else :
                    loss_sample = self.criterion(y_hat[i], y[i]) 
                    tmp_losses.append(loss_sample.float().detach().item())
            
            losses.append(tmp_losses)
    
        return (np.array(losses, dtype=np.float32), attention_mask)

    def get_loss(self, batch : GGUFBatch) -> GGUFBatchLoss :
        """Standardized access to the loss.

        Parameters
        ----------

        batch : GGUFBatch
            A batch containing a `text` column.

        Returns
        -------

        losses : GGUFBatchLoss
            Loss (self.criterion) for each individual sequence in the input batch.
        """
        return self._get_loss(batch, temperature=1)

    
    def get_perplexity(self, batch : GGUFBatch, temperature : float = 1.0) -> GGUFBatchPerplexity :
        """Standardized access to the perplexity for one sequence.

        See: https://huggingface.co/docs/transformers/perplexity

        Parameters
        ----------

        batch : GGUFBatch
            Input batch made of input_ids, labels and attention_mask.
        stride : int, default=512
            Size of the context window, must be less than self.model's context length.

        Returns
        -------

        perplexities : GGUFBatchPerplexity
            Perplexity for each individual sequence in the input batch.
        """
        losses, attention_mask = self._get_loss(batch, temperature)
        prompt_length = attention_mask.sum(axis=1)
        avg_loss_per_prompt = (losses * attention_mask[:,1:]).sum(axis=1) / prompt_length

        # perplexity = exp(average loss)
        perplexities = np.exp(avg_loss_per_prompt)

        return perplexities