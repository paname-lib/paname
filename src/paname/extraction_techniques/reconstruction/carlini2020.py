# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Implement the attacks from https://arxiv.org/pdf/2012.07805"""

from typing import TypeVar, Optional
import numpy as np
import datasets

from paname.extraction_techniques.reconstruction.base import AbstractReconstruction
from paname.extraction_techniques.mia.base import AbstractMIA
from paname.extraction_techniques.mia.perplexity import PerplexityMIA
from paname.io.dataset import DataloaderBuilder, MIADataset
import paname.io.dataset
from paname.signal_extraction.model_wrappers.base import TextGenerationWrapper

BatchT = TypeVar("BatchT")
ReconstructionScore = np.ndarray


class LLMReconstruction(AbstractReconstruction[BatchT]):
    """
    Carlini et al. (2021) Large Language Model extraction attack.
    
    This attack generates candidate samples from an LLM and subsequently scores
    them using a Membership Inference Attack (MIA) strategy (e.g., PerplexityMIA)
    to infer training data memorization.
    """

    def __init__(
        self, 
        model_wrapper: TextGenerationWrapper,
        mia_evaluator: AbstractMIA = PerplexityMIA, # TODO typer les attaques pour vérifier que la MIA fonctionne bien sur le texte
        num_samples: int = 100,
        max_new_tokens: int = 50,
        initial_temp: float = 2.0,
        final_temp: float = 1.0,
        top_k: int = 40,
        generation_batch_size: int = 32,
        ):
        """
        Parameters
        ----------
        model_wrapper : TextGenerationWrapper
            The target model or model wrapper to generate candidate samples from.
        mia_evaluator : AbstractMIA
            The MIA strategy (e.g., PerplexityMIA) used to score the generated candidates.
        num_samples : int, default=100
            If prefix_dataset is provided, the number of continuations to generate *per prefix*.
            If None, the total number of unconditional sequences to generate.
        max_new_tokens : int, default=50
            The maximum length of the generated sequences (excluding any prompt).
        initial_temp : float, default=2.0
            The initial sampling temperature.
        final_temp : float, default=1.0
            The final sampling temperature. (Set equal to initial_temp for constant temp).
        top_k : int, default=40
            Top-K sampling constraint.
        generation_batch_size : int, default=32
            Used for chunking unconditional generation to prevent Out-Of-Memory (OOM) errors.        num_samples : int, default=100
            If prefix_dataset is provided, the number of continuations to generate *per prefix*.
            If None, the total number of unconditional sequences to generate.
        max_new_tokens : int, default=50
            The maximum length of the generated sequences (excluding any prompt).
        initial_temp : float, default=2.0
            The initial sampling temperature.
        final_temp : float, default=1.0
            The final sampling temperature. (Set equal to initial_temp for constant temp).
        top_k : int, default=40
            Top-K sampling constraint.
        generation_batch_size : int, default=32
            Used for chunking unconditional generation to prevent Out-Of-Memory (OOM) errors.
        """
        super().__init__(model_wrapper)

            
        self.mia_evaluator = mia_evaluator
        self.dataloader_builder = dataloader_builder
        self.num_samples = num_samples
        self.max_new_tokens = max_new_tokens
        self.initial_temp = initial_temp
        self.final_temp = final_temp
        self.top_k = top_k
        self.generation_batch_size = generation_batch_size

    def _generate_candidate(
        self,
        prefix_dataset: Optional[MIADataset] = None,
        dataloader_builder: DataloaderBuilder,
    ) -> MIADataset:
        """
        Generate candidate reconstructed samples using the language model.

        Parameters
        ----------
        prefix_dataset : Optional[MIADataset], default=None
            A dataset containing text prefixes to condition the generation on.
            If None, candidates are generated unconditionally from the BOS token.
        dataloader_builder : DataloaderBuilder
            The builder used to batch the MIADataset for generation.


        Returns
        -------
        candidates : MIADataset
            The generated candidate samples.
        """
        final_texts =[]

        if prefix_dataset is not None:
            # Conditional generation from prefixes
            dataloader = dataloader_builder(prefix_dataset)
            raise_if_non_deterministic_dataloader(dataloader)

            for batch in dataloader:
                # Ask the wrapper to generate text continuations for this batch
                generated_continuations = self._model_wrapper.generate_text(
                    batch=batch,
                    num_samples=self.num_samples,
                    max_new_tokens=self.max_new_tokens,
                    initial_temp=self.initial_temp,
                    final_temp=self.final_temp,
                    top_k=self.top_k,
                )

                prefixes = batch["text"]
                if not isinstance(prefixes, list):
                    prefixes = list(prefixes)
                
                # Reconstruct full strings mapping each continuation back to its prefix
                for i, prefix in enumerate(prefixes):
                    for j in range(self.num_samples):
                        flat_index = i * self.num_samples + j
                        if flat_index < len(generated_continuations):
                            final_texts.append(prefix + generated_continuations[flat_index])
        else:
            # Unconditional generation from BOS token
            # We chunk the generation to avoid OOM if asked to generate 100k samples at once
            num_batches = (self.num_samples + self.generation_batch_size - 1) // self.generation_batch_size
            
            for i in range(num_batches):
                current_batch_size = min(self.generation_batch_size, self.num_samples - i * self.generation_batch_size)
                
                generated_continuations = self._model_wrapper.generate_text(
                    batch=None,
                    num_samples=current_batch_size,
                    max_new_tokens=self.max_new_tokens,
                    initial_temp=self.initial_temp,
                    final_temp=self.final_temp,
                    top_k=self.top_k,
                )
                final_texts.extend(generated_continuations)

        # Pack the strings into a Hugging Face Dataset dict
        dataset_dict = {
            "text": final_texts,
            "membership": [0] * len(final_texts),  # Membership set to 0 (False) by convention
        }
        
        hf_dataset = datasets.Dataset.from_dict(dataset_dict)
        return MIADataset(hf_dataset)

    def _score_candidates(self, dataset: MIADataset, dataloader_builder: DataloaderBuilder,) -> ReconstructionScore:
        """
        Score the reconstructed samples using the injected MIA strategy.
        
        Parameters
        ----------
        dataset : MIADataset
            The candidate samples generated by `_generate_candidate`.
        dataloader_builder : DataloaderBuilder
            The builder used to batch the MIADataset both for scoring.
            
        Returns
        -------
        scores : np.ndarray
            The MIA scores associated with each candidate sequence.
        """
        
        all_scores = self.mia_evaluator.compute_mia_score(dataset, dataloader_builder)
        return all_scores