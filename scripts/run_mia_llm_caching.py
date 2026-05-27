# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import json
import logging
from pathlib import Path
from typing import Any, Literal, TypeVar

import numpy as np
import tyro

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
from paname.signal_extraction.extractors import LogitsExtractor, LossExtractor
from use_cases.cifar10_mobilenet import ONNX_IMAGE_CLASSIFIER_CIFAR10, TORCH_IMAGE_CLASSIFIER_CIFAR10
from use_cases.gpt2_imdb import GPT2_IMDB
from use_cases.gpt2_wikitext import GPT2_WIKITEXT
from use_cases.ministrallm_fineweb_hf_lm import MINISTRAL_FINEWEB_HF
from use_cases.pythia_mimir import PYTHIA_MIMIR_PILE_13_0_8
from use_cases.sklearn_classifier_synthetic import SKLEARN_CLASSIFIER_SYNTHETIC
from use_cases.sklearn_regressor_synthetic import SKLEARN_REGRESSOR_SYNTHETIC


logger = logging.getLogger(name="paname")

ModelWrapperT = TypeVar("ModelWrapperT")


""" 
# First prototype for caching signals for LLMs MIAs

Implemented
- lazy model loading (target and reference successively and not at the same time)


We can try to do better from present lib state : 
- load only one model at a time (vs both target and reference modle in reference_based.py MIA)
- compute signals only once for all MIAs
- caching to disk 
- speed up zlib (and more generally sample/batch/dataset --> metric) from utils/modality_specific.py
- handle different types of signals between : 
    - sequence for CausalLogProbs : list[np.ndarray] (or padded eventually np.ndarray)
    - tensor for Logits, Loss ... (either 1D or ND btw)

What is not handled here
- signal acquisition core 
    - think more on what to delegate to model wrapper and signal extractor (e.g. batch or dataset level ?)
        - e.g. natively scikit & vllm at dataset level, while HF and Torch at batch level
- hashing / ID of signals for cache management
- automatic MIA Registry : manual for now
- automatic threat model declaration : manual for now for now --> we extract signals for the union of all MIAs we run 
    - Protocol for Signal Access
    - does it requires fitting ?
    - which other models are required (reference, shadow, ...)
    - which other data is required (neighbors, ...)
- no report / metrics for now
"""


MiaRegistry = dict[str, tuple[type[AbstractMIA[ModelWrapperT, BatchT]], dict[str, Any]]]
LLM_MIA_REGISTRY: MiaRegistry = {
    # Loss signal
    "Loss": (LossMIA, {}),
    # Causal log probs signal
    "Perplexity": (PerplexityMIA, {}),
    "Min-k-prob": (MinKProbMIA, {"k": 10}),
    # Loss + metric on data
    "Z-lib": (ZlibMIA, {}),  # NOTE : zlib computes zlib(text)
    # Loss + Loss from other model
    "Reference-based": (ReferenceBasedMIA, {}),
    # Loss + Loss on neighbor data
    "Neighborhood": (NeighborhoodMIA, {}),
}

mia_names = ["Loss", "Perplexity", "Z-lib", "Min-k-prob", "Reference-based"]  # ,# "Neighborhood"]


# ------------------- Cache helpers ------------------- #
# Two signal types are supported:
#   - "tensor"   : np.ndarray with fixed per-sample shape (e.g. Loss is (N,), Logits is (N, C))
#                  stored as .npy
#   - "sequence" : list[np.ndarray] with variable per-sample length (e.g. CausalLogProbs)
#                  stored as .npz with a flat array + offsets sidecar
#
# Signal naming convention:
#   <model>_<signal>_<dataset>[_<dataset_option>]
#   where <model> in {target, reference, ...}, <signal> in {loss, causal_probs, ...},
#         <dataset> in {audit, calibration, ...}, optional <dataset_option> e.g. "neighbors".
#
# Layout:
#   <_CACHE_PATH>/signals/<use_case_name>/audit/
#     target_loss_audit.npy           -- tensor (float32)
#     reference_loss_audit.npy        -- tensor (float32)
#     target_causal_probs_audit.npz   -- sequence: flat (float32), offsets (int64)
#     threat_model.json               -- declared MIAs + required signals


def _save_tensor(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr.astype(np.float32), allow_pickle=False)
    tmp.replace(path)


def _load_tensor(path: Path) -> np.ndarray:
    return np.load(path)


def _save_sequence(path: Path, arrays: list[np.ndarray]) -> None:
    flat = np.concatenate(arrays).astype(np.float32)
    offsets = np.cumsum([0] + [len(a) for a in arrays]).astype(np.int64)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, flat=flat, offsets=offsets)
    tmp.replace(path)


def _load_sequence(path: Path) -> list[np.ndarray]:
    z = np.load(path)
    flat, offsets = z["flat"], z["offsets"]
    return [flat[offsets[i] : offsets[i + 1]] for i in range(len(offsets) - 1)]


if __name__ == "__main__":

    # ------------------- Initialisation ------------------- #

    from use_cases.gpt2_imdb import GPT2_IMDB

    use_case = GPT2_IMDB
    use_case_name = "GPT2_IMDB"

    # Instanciate use case Data
    dataset_audit = use_case.audit_dataset_factory()
    dataset_calibration = use_case.calibration_dataset_factory() if use_case.calibration_dataset_factory else None
    dataloader_builder = use_case.dataloader_builder
    membership_audit = np.array(dataset_audit["membership"])

    cache_dir = _CACHE_PATH / "signals" / use_case_name / "audit"
    cache_dir.mkdir(parents=True, exist_ok=True)
    target_loss_audit_path = cache_dir / "target_loss_audit.npy"
    reference_loss_audit_path = cache_dir / "reference_loss_audit.npy"
    target_causal_probs_audit_path = cache_dir / "target_causal_probs_audit.npz"
    threat_model_path = cache_dir / "threat_model.json"

    # ------------------- Instantiate MIAs ------------------- #

    # TODO MIAs need a model_wrapper (+ other models) at construction time for now --> set to None (lazy loading during signal computation)
    model_wrapper = None
    reference_model_wrapper = None
    mia_list = []
    for mia_name in mia_names:
        mia_class, mia_kwargs = LLM_MIA_REGISTRY[mia_name]
        run_mia_kwargs = mia_kwargs.copy()
        if mia_class is ReferenceBasedMIA:
            run_mia_kwargs["reference_model_wrapper"] = (
                reference_model_wrapper  # signals are precomputed, no wrapper needed at score time
            )
        mia = mia_class(model_wrapper, **run_mia_kwargs)  # type: ignore
        mia_list.append(mia)

    # ------------------- Threat model (manual) ------------------- #
    # TODO: derive signal requirements automatically from each MIA class.
    threat_model: dict[str, Any] = {
        "use_case_name": use_case_name,
        "datasets": ("audit",),  # NOTE : no calib dataset recquired here
        "target_model_name": getattr(use_case, "target_model_name", None),
        "mias": mia_names,
        "signals": {
            "target_loss_audit": {"type": "tensor", "dtype": "float32", "source": "target_model"},
            "reference_loss_audit": {"type": "tensor", "dtype": "float32", "source": "reference_model"},
            "target_causal_probs_audit": {"type": "sequence", "dtype": "float32", "source": "target_model"},
        },
    }

    """ TODO will do later add more infos
    threat_model["n_samples"] = int(len(target_loss_audit))
    threat_model["signals"]["target_loss_audit"]["shape"] = list(target_loss_audit.shape)
    threat_model["signals"]["reference_loss_audit"]["shape"] = list(reference_loss_audit.shape)
    threat_model["signals"]["target_causal_probs_audit"]["n_sequences"] = len(target_causal_probs_audit)
    """

    threat_model_path.write_text(json.dumps(threat_model, indent=2))

    # ------------------- CACHING ------------------- #

    # ------------------- 1: Load already-cached signals ------------------- #
    signals: dict[str, Any] = {}
    if target_loss_audit_path.exists():
        logger.info("Loading target_loss_audit from cache.")
        signals["target_loss_audit"] = _load_tensor(target_loss_audit_path)
    if target_causal_probs_audit_path.exists():
        logger.info("Loading target_causal_probs_audit from cache.")
        signals["target_causal_probs_audit"] = _load_sequence(target_causal_probs_audit_path)
    if reference_loss_audit_path.exists():
        logger.info("Loading reference_loss_audit from cache.")
        signals["reference_loss_audit"] = _load_tensor(reference_loss_audit_path)

    # ------------------- 2: Compute missing signals ------------------- #
    # Target-model signals — instantiate the target wrapper only if anything is missing.
    need_target = ("target_loss_audit" not in signals) or ("target_causal_probs_audit" not in signals)
    if need_target:
        logger.info("Target signal cache miss — loading target model wrapper.")

        ## Target Model loading (TODO use a context manager ?)
        target_wrapper = use_case.model_wrapper_factory()

        # target_loss_audit
        if "target_loss_audit" not in signals:
            logger.info("Computing target_loss_audit...")
            signal_tensor_buffer = []
            for batch in dataloader_builder(dataset_audit):
                signal_tensor_buffer.append(LossExtractor().extract(target_wrapper, batch))
            signals["target_loss_audit"] = np.concatenate(signal_tensor_buffer)

        # target_causal_probs_audit
        if "target_causal_probs_audit" not in signals:
            logger.info("Computing target_causal_probs_audit...")
            signal_sequence_buffer: list[np.ndarray] = []
            for batch in dataloader_builder(dataset_audit):
                signal_sequence_buffer.extend(target_wrapper.get_causal_probs(batch))
            signals["target_causal_probs_audit"] = signal_sequence_buffer

        del target_wrapper  # free target weights before loading reference

    # Reference-model signals — instantiate the reference wrapper only on cache miss.
    if "reference_loss_audit" not in signals:
        logger.info("Reference signal cache miss — loading reference model wrapper.")

        ## Reference Model loading (TODO use a context manager ?)

        ref_wrapper = use_case.reference_model_wrapper_factory()
        signal_tensor_buffer = []
        for batch in dataloader_builder(dataset_audit):
            signal_tensor_buffer.append(LossExtractor().extract(ref_wrapper, batch))
        signals["reference_loss_audit"] = np.concatenate(signal_tensor_buffer)
        del ref_wrapper

    target_loss_audit = signals["target_loss_audit"]
    target_causal_probs_audit = signals["target_causal_probs_audit"]
    reference_loss_audit = signals["reference_loss_audit"]

    """
    # Add Zlib #TODO too long
    from paname.utils.modality_specific import get_zlib_entropy
    zlib_entropy = []
    for batch in dataloader_builder(dataset_audit):
        batch_zlib_entropy = np.array(get_zlib_entropy(batch["text"]))
        zlib_entropy.append(zlib_entropy)
    zlib_entropy = np.concatenate(zlib_entropy)
    """

    # ------------------- 3: Save computed signals to disk ------------------- #
    if not target_loss_audit_path.exists():
        _save_tensor(target_loss_audit_path, target_loss_audit)
    if not target_causal_probs_audit_path.exists():
        _save_sequence(target_causal_probs_audit_path, target_causal_probs_audit)
    if not reference_loss_audit_path.exists():
        _save_tensor(reference_loss_audit_path, reference_loss_audit)

    # ------------------- Run MIA ------------------- #

    # Add Neighbors

    ## Leverage precomputed signals in MIAs directly
    loss_mia, perplexity_mia, zlib_mia, minkprobs_mia, reference_mia = mia_list

    # NOTE : check de length ?
    loss_mia_scores = loss_mia.compute_mia_score_from_signals(loss_audit_target=target_loss_audit)
    perplexity_mia_scores = perplexity_mia.compute_mia_score_from_signals(
        causalprobs_audit_target=target_causal_probs_audit
    )
    minkprobs_mia_scores = minkprobs_mia.compute_mia_score_from_signals(
        causal_probs=target_causal_probs_audit, k=minkprobs_mia.k
    )  # TODO either static, then additional parameters must be fed (as done here), or non-static
    # zlib_mia_scores = zlib_mia.compute_mia_score_from_signals(causalprobs_audit_target=target_causal_probs_audit)
    reference_mia_scores = reference_mia.compute_mia_score_from_signals(
        loss_audit_target=target_loss_audit, loss_audit_reference=reference_loss_audit
    )
    # neighbor_mia_scores = neighbor_mia.compute_mia_score_from_signals(causalprobs_audit_target=target_causal_probs_audit, loss_audit_neighbors_target=target_loss_audit_neighbors)

    # Report ...

    """ 
    Example : Loss MIA

    class LossMIA(AbstractMIA[LossModelWrapper, BatchT]):

    @staticmethod
    def compute_mia_score_from_signals(loss_audit_target: np.ndarray):
        return - loss_audit_target  

    def compute_batch_mia_score(self, batch: BatchT) -> MIAScore:
        loss_signal = self._model_wrapper.get_loss(batch)
        return self.compute_mia_score_from_signals(loss_signal)
    
    """
