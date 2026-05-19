# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Implement the attacks from https://arxiv.org/abs/2301.13188"""

from typing import TypeVar

import datasets
import numpy as np

from paname.extraction_techniques.reconstruction.base import AbstractReconstruction
from paname.io.dataset import DataloaderBuilder, MIADataset


BatchT = TypeVar("BatchT")
ReconstructionScore = np.ndarray


class DiffusionReconstruction(AbstractReconstruction[BatchT]):
    r"""
    Diffusion Model Training Data Extraction.

    This attack implements an adaptation of the "Generate-and-Rank" strategy for extracting
    training data from diffusion models. It assumes that the training dataset consist of
    images associated with captions. It is based on the principle that  when a diffusion model 
    has memorized a training image, the denoising process systematically converges toward that
    image regardless of the random seed; causing repeated generations with the same prompt to
    cluster around a single point rather than produce diverse outputs.

    **Overview**

    The extraction process consists of two distinct phases:

    1. **Candidate Generation**: The target model generates a large volume of
       candidate images given a set of known prompts/captions.

    2. **Discrimination**: Pairwise distances between generated images are computed.
       A similiarty graph is constructed, and cliques above a certain threshold are identified.
        The intuition is that if a prompt has been memorized, the generated images will cluster.
        Score = average distance in the clique (lower is better).

       
    .. note::
        **Reference:**
        Nicholas Carlini, Jamie Hayes, Milad Nasr, Matthew Jagielski, Vikash Sehwag, 
        Florian Tramèr, Borja Balle, Daphne Ippolito, and Eric Wallace (2023).
        *Extracting training data from diffusion models.* 
        `USENIX Security `
    **Threat Model**

    +-----------------------+-------------------------------------------------------+
    | Attribute             | Description                                           |
    +=======================+=======================================================+
    | **Knowledge**         | Black-box (Generated Image)     |
    +-----------------------+-------------------------------------------------------+
    | **Computation**       | High (Large-scale sampling and scoring)          |
    +-----------------------+-------------------------------------------------------+
    | **Data Requirements** | Public Prompts/Captions   |
    +-----------------------+-------------------------------------------------------+

    Parameters
    ----------
    model_wrapper : ImageGenerationWrapper
        The target Diffusion Model wrapper capable of image generation.
    num_samples : int, default=100
        Number of image to generate per prompt/caption.
    dist_threshold : float, default=0.5
        The distance threshold used to determine if generated images are considered similar (i.e., part of
        the same cluster).
    cluster_size_threshold : int, default=5
        The minimum number of images in a cluster for it to be considered indicative of memorization.    
    prompt_dataset : MIADataset
        A dataset containing the prompts/captions to condition the generation on. 
    """

    # TODO _model_wrapper: ImageGenerationWrapper

    def __init__(
        self,
        # TODO model_wrapper: ImageGenerationWrapper, see https://code.peren.gouv.fr/peren/2025-paname/paname/-/work_items/163
        num_samples: int = 100,
        dist_threshold: float = 0.5,   
        cluster_size_threshold: int = 5,
        prompt_dataset: MIADataset = None,
        ):
        """
            Parameters
    ----------
    model_wrapper : ImageGenerationWrapper
        The target Diffusion Model wrapper capable of image generation.
    num_samples : int, default=100
        Number of image to generate per prompt/caption.
    dist_threshold : float, default=0.5
        The distance threshold used to determine if generated images are considered similar (i.e., part of
        the same cluster).
    cluster_size_threshold : int, default=5
        The minimum number of images in a cluster for it to be considered indicative of memorization.    
    prompt_dataset : MIADataset
        A dataset containing the prompts/captions to condition the generation on. 
        """
        ## TODO 
        raise NotImplementedError

    def _generate_candidate(  # type: ignore
        self,
        dataloader_builder: DataloaderBuilder,
        prompt_dataset: MIADataset,
    ) -> MIADataset:
        """
        Generate candidate reconstructed samples using the diffusion model.

        Parameters
        ----------
        dataloader_builder : DataloaderBuilder
            The builder used to batch the MIADataset for generation.
        prompt_dataset : MIADataset
            A dataset containing text prompts (typically captions) to condition the generation on.

        Returns
        -------
        candidates : MIADataset
            The generated candidate samples.
        """
        ## TODO 
        raise NotImplementedError


    def _score_candidates(
        self,
        dataset: MIADataset,
        dataloader_builder: DataloaderBuilder,
    ) -> ReconstructionScore:
        """
        Score the reconstructed samples using the add hoc scoring strategy.

        Parameters
        ----------
        dataset : MIADataset
            The candidate samples generated by `_generate_candidate`.
        dataloader_builder : DataloaderBuilder
            The builder used to batch the MIADataset for scoring.

        Returns
        -------
        scores : np.ndarray
            The scores associated with each candidate sequence.
        """
        ## TODO see https://code.peren.gouv.fr/peren/2025-paname/paname/-/work_items/166
        raise NotImplementedError
