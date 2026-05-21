# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import logging
from pathlib import Path
from typing import Any, Literal, TypeVar

import tyro
import numpy as np

from paname.config import _CACHE_PATH
from paname.extraction_techniques.mia.abstract_shadow_mia import AbstractShadowMIA
from paname.extraction_techniques.mia.base import AbstractMIA, BatchT
from paname.extraction_techniques.mia.lira import LiRA
from paname.extraction_techniques.mia.loss import LossMIA
from paname.extraction_techniques.mia.min_k_prob import MinKProbMIA
from paname.extraction_techniques.mia.neighborhood import NeighborhoodMIA
from paname.extraction_techniques.mia.noise_label_only import NoiseLabelOnlyMIA
from paname.extraction_techniques.mia.perplexity import PerplexityMIA
from paname.extraction_techniques.mia.reference_based import ReferenceBasedMIA
from paname.extraction_techniques.mia.rmia import RMIA
from paname.extraction_techniques.mia.shokri2017 import DirectAttackModelMIA, ShadowAttackModelMIA
from paname.extraction_techniques.mia.zlib import ZlibMIA
from paname.mia_runner import run_mia_audit
from paname.reporting.report import generate_mia_report
from paname.signal_extraction.extractors import LogitsExtractor
from use_cases.cifar10_mobilenet import ONNX_IMAGE_CLASSIFIER_CIFAR10, TORCH_IMAGE_CLASSIFIER_CIFAR10
from use_cases.gpt2_imdb import GPT2_IMDB
from use_cases.gpt2_wikitext import GPT2_WIKITEXT
from use_cases.ministrallm_fineweb_hf_lm import MINISTRAL_FINEWEB_HF
from use_cases.pythia_mimir import PYTHIA_MIMIR_PILE_13_0_8
from use_cases.sklearn_classifier_synthetic import SKLEARN_CLASSIFIER_SYNTHETIC
from use_cases.sklearn_regressor_synthetic import SKLEARN_REGRESSOR_SYNTHETIC


logger = logging.getLogger(name="paname")

ModelWrapperT = TypeVar("ModelWrapperT")



MiaRegistry = dict[str, tuple[type[AbstractMIA[ModelWrapperT, BatchT]], dict[str, Any]]]
LLM_MIA_REGISTRY: MiaRegistry = {
    # Loss signal
    "Loss": (LossMIA, {}),
    # Causal log probs signal
    "Perplexity": (PerplexityMIA, {}),
    "Min-k-prob": (MinKProbMIA, {"k": 10}), 
    # Loss + metric on data
    "Z-lib": (ZlibMIA, {}), #NOTE : zlib computes zlib(text)
    # Loss + Loss from other model
    "Reference-based": (ReferenceBasedMIA, {}),
    # Loss + Loss on neighbor data
    "Neighborhood": (NeighborhoodMIA, {}),
    
}

mia_names = ["Loss", "Perplexity", "Z-lib", "Min-k-prob", "Reference-based"]# ,# "Neighborhood"]

if __name__ == "__main__":

    from use_cases.gpt2_imdb import GPT2_IMDB
    use_case = GPT2_IMDB
    use_case_name = "GPT2_IMDB"
    
    # Instanciate target model
    model_wrapper = use_case.model_wrapper_factory()
    
    # Instanciate reference model wrapper if needed
    reference_model_wrapper = None
    if "Reference-based" in mia_names:
        if use_case.reference_model_wrapper_factory is None:
            raise ValueError(
                f"Use case {use_case_name} does not define a reference model, "
                "so it cannot run the Reference-based MIA."
            )
        reference_model_wrapper = use_case.reference_model_wrapper_factory()
    
    # Instanciate all mias #TODO in future MR this can be automatized
    mia_list = []
    for mia_name in mia_names:
        mia_class, mia_kwargs = LLM_MIA_REGISTRY[mia_name]
        run_mia_kwargs = mia_kwargs.copy()

        if mia_class is ReferenceBasedMIA:
            run_mia_kwargs["reference_model_wrapper"] = reference_model_wrapper

        mia = mia_class(model_wrapper, **run_mia_kwargs)  # type: ignore
        mia_list.append(mia)
        
    # Instanciate use case Data
    dataset_audit = use_case.audit_dataset_factory()
    dataset_calibration = use_case.calibration_dataset_factory() if use_case.calibration_dataset_factory else None
    dataloader_builder = use_case.dataloader_builder
    membership_audit = np.array(dataset_audit["membership"])
        
        
    ## Compute necessary signals (TODO automatize in another MR via threat model)
    from paname.signal_extraction.extractors import LossExtractor
    
    ## TODO is this rather the LossExtractor on datasets ?
    loss_audit_target = []
    for batch in dataloader_builder(dataset_audit):
        batch_loss_audit_target = LossExtractor().extract(model_wrapper, batch)
        loss_audit_target.append(batch_loss_audit_target)
    loss_audit_target = np.concatenate(loss_audit_target)
    
    # Add perplexity too
    causalprobs_audit_target = []
    for batch in dataloader_builder(dataset_audit):
        batch_causalprobs_audit_target = model_wrapper.get_causal_probs(batch)
        causalprobs_audit_target += batch_causalprobs_audit_target
    #TODO warning causalprobs is list[np.ndarray] so cannot batch (or we padd but decided not to)
    
    """
    # Add Zlib #TODO too long
    from paname.utils.modality_specific import get_zlib_entropy
    zlib_entropy = []
    for batch in dataloader_builder(dataset_audit):
        batch_zlib_entropy = np.array(get_zlib_entropy(batch["text"]))
        zlib_entropy.append(zlib_entropy)
    zlib_entropy = np.concatenate(zlib_entropy)
    """
    
    # Add Reference model
    reference_model_wrapper = use_case.reference_model_wrapper_factory()
    loss_audit_reference = []
    for batch in dataloader_builder(dataset_audit):
        batch_loss_audit_reference = LossExtractor().extract(reference_model_wrapper, batch)
        loss_audit_reference.append(batch_loss_audit_reference)
    loss_audit_reference = np.concatenate(loss_audit_reference)
    del reference_model_wrapper
    
    #TODO add caching to disk manual (before doing automatic)
    
    # Add Neighbors
    
    ## Leverage precomputed signals in MIAs directly
    loss_mia, perplexity_mia,  zlib_mia, minkprobs_mia, reference_mia = mia_list
    
    #NOTE : check de length ?
    loss_mia_scores = loss_mia.compute_mia_score_from_signals(loss_audit_target=loss_audit_target)
    perplexity_mia_scores = perplexity_mia.compute_mia_score_from_signals(causalprobs_audit_target=causalprobs_audit_target)
    minkprobs_mia_scores = minkprobs_mia.compute_mia_score_from_signals(causal_probs=causalprobs_audit_target, k=minkprobs_mia.k) #TODO either static, then additional parameters must be fed (as done here), or non-static
    # zlib_mia_scores = zlib_mia.compute_mia_score_from_signals(causalprobs_audit_target=causalprobs_audit_target)
    reference_mia_scores = reference_mia.compute_mia_score_from_signals(loss_audit_target=loss_audit_target, loss_audit_reference=loss_audit_reference)
    # neighbor_mia_scores = neighbor_mia.compute_mia_score_from_signals(causalprobs_audit_target=causalprobs_audit_target, loss_audit_neighbors_target=loss_audit_neighbors_target)
    
    # Report ...
    
    
    
    
    

