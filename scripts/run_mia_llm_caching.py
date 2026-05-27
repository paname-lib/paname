# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import gc
import hashlib
import json
import logging
import os
import random
import zlib as _zlib
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import torch

from paname.utils.text_neighbors import TextNeighborGenerator

from paname.config import _CACHE_PATH
from paname.extraction_techniques.mia.base import AbstractMIA, BatchT
from paname.extraction_techniques.mia.loss import LossMIA
from paname.extraction_techniques.mia.min_k_prob import MinKProbMIA
from paname.extraction_techniques.mia.neighborhood import NeighborhoodMIA
from paname.extraction_techniques.mia.perplexity import PerplexityMIA
from paname.extraction_techniques.mia.reference_based import ReferenceBasedMIA
from paname.extraction_techniques.mia.zlib import ZlibMIA
from paname.io.dataset import MIADataset
from paname.metrics.mia import MIAResult
from paname.reporting.report import generate_mia_report
from paname.signal_extraction.extractors import LossExtractor
from use_cases.gpt2_imdb import GPT2_IMDB


logger = logging.getLogger(name="paname")


def _release_model(name: str) -> None:
    """Drop refs and reclaim GPU memory so the next model can load."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info(f"Released {name} model resources.")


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

mia_names = ["Loss", "Perplexity", "Z-lib", "Min-k-prob", "Reference-based", "Neighborhood"]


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

    use_case_cache_dir = _CACHE_PATH / "signals" / use_case_name
    # Threat Model
    threat_model_path = use_case_cache_dir / "threat_model.json"

    # Caching initialization
    from caching_numpy import NumpyCacheBackend, SignalCachingKey

    cache_backend = NumpyCacheBackend(root_dir=use_case_cache_dir)

    # target_loss_audit_path = use_case_cache_dir / "target_loss_audit.npy"
    # reference_loss_audit_path = use_case_cache_dir / "reference_loss_audit.npy"
    # target_causal_probs_audit_path = cache_dir / "target_causal_probs_audit.npz"
    # threat_model_path = cache_dir / "threat_model.json"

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
    # TODO will do later add more infos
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

    threat_model_path.write_text(json.dumps(threat_model, indent=2))

    # ------------------- CACHING ------------------- #

    # ------------------- Neighbor-generation spec (used in cache key) ------------------- #
    # The fingerprint covers BOTH the function identity and its parameters: changing the
    # generator class OR any param produces a new dataset_fp, so cached neighbor losses
    # cannot silently match stale neighbor texts.
    NEIGHBOR_SEED = 0
    neighbor_spec = {
        "fn": f"{TextNeighborGenerator.__module__}.{TextNeighborGenerator.__qualname__}",
        "params": {
            "model_name": "bert-base-uncased",
            "num_neighbors": 10,
            "token_dropout": 0.7,
            "neighbors_batch_size": 25,
            "max_tokens_to_mask": 32,
            "seed": NEIGHBOR_SEED,
        },
    }
    neighbor_fp = hashlib.sha256(
        json.dumps(neighbor_spec, sort_keys=True).encode("utf-8")
    ).hexdigest()[:12]

    # ------------------- 1: Load already-cached signals if found ------------------- #

    target_loss_key = SignalCachingKey(signal="loss_audit", model_fp="target", dataset_fp="audit")
    reference_loss_key = SignalCachingKey(signal="loss_audit", model_fp="reference", dataset_fp="audit")
    target_causal_probs_key = SignalCachingKey(signal="causal_probs_audit", model_fp="target", dataset_fp="audit")
    target_neighbor_loss_key = SignalCachingKey(
        signal="neighbor_loss_audit", model_fp="target", dataset_fp=f"audit-nbr-{neighbor_fp}"
    )

    signals: dict[SignalCachingKey, Any] = {}
    for key in (target_loss_key, reference_loss_key, target_neighbor_loss_key):
        if cache_backend.has(key):
            signals[key] = cache_backend.load_tensor(key)
            logger.info(f"Loaded {key.filename()} from cache.")
    if cache_backend.has(target_causal_probs_key):
        signals[target_causal_probs_key] = cache_backend.load_sequence(target_causal_probs_key)
        logger.info(f"Loaded {target_causal_probs_key.filename()} from cache.")

    # ------------------- 2: Compute missing signals + save to cache ------------------- #

    # Generate neighbor texts first (loads BERT, then releases it) so the MLM and the
    # target LLM don't sit in memory at the same time. Only runs if the neighbor-loss
    # signal is missing — if it's cached, we already have everything Neighborhood needs.
    need_neighbors = target_neighbor_loss_key not in signals
    if need_neighbors:
        # `MIADataset` wraps the Arrow dataset; map/column_names/select live on the
        # underlying HF Dataset, so we drop down to it, mutate, then re-wrap.
        ds_hf = dataset_audit.huggingface_dataset
        if "neighbors" in ds_hf.column_names:
            logger.info("Reusing existing 'neighbors' column on dataset_audit.")
        else:
            logger.info("Generating neighbors via MLM (seed=%d)...", NEIGHBOR_SEED)
            random.seed(NEIGHBOR_SEED)
            np.random.seed(NEIGHBOR_SEED)
            torch.manual_seed(NEIGHBOR_SEED)
            neighbor_generator = TextNeighborGenerator(
                model_name=neighbor_spec["params"]["model_name"],
                token_dropout=neighbor_spec["params"]["token_dropout"],
                num_neighbors=neighbor_spec["params"]["num_neighbors"],
                neighbors_batch_size=neighbor_spec["params"]["neighbors_batch_size"],
                max_tokens_to_mask=neighbor_spec["params"]["max_tokens_to_mask"],
            )
            logger.info("Neighbor MLM device: %s", neighbor_generator._model_wrapper.device)
            # Run in the main process (no `num_proc`): `num_proc=1` still spawns a
            # worker pool, and forking after CUDA init breaks (`Cannot re-initialize
            # CUDA in forked subprocess`). batch_size=32 keeps the progress bar moving
            # — without it, HF defaults to 1000 (one batch for the whole dataset).
            ds_hf = ds_hf.map(
                lambda b: {"neighbors": neighbor_generator.generate_neighbors(b).tolist()},
                batched=True,
                batch_size=32,
            )
            del neighbor_generator
            _release_model("neighbor-MLM")

            # Inspection-friendly head dump (full data lives in the Arrow cache already).
            head_n = min(20, len(ds_hf))
            ds_hf.select(range(head_n)).to_json(str(use_case_cache_dir / "neighbors_head.jsonl"))

        dataset_audit = MIADataset(ds_hf)

    # Target-model signals — instantiate the target wrapper only if anything is missing.
    need_target = (
        (target_loss_key not in signals)
        or (target_causal_probs_key not in signals)
        or need_neighbors
    )
    if need_target:
        logger.info("Target signal cache miss — loading target model wrapper.")

        ## Target Model loading (TODO use a context manager ?)
        target_wrapper = use_case.model_wrapper_factory()

        # target_loss_audit
        if target_loss_key not in signals:
            logger.info("Computing target_loss_audit...")
            signal_tensor_buffer = []
            for batch in dataloader_builder(dataset_audit):
                signal_tensor_buffer.append(LossExtractor().extract(target_wrapper, batch))
            signals[target_loss_key] = np.concatenate(signal_tensor_buffer)
            cache_backend.save_tensor(target_loss_key, signals[target_loss_key])

        # target_causal_probs_audit
        if target_causal_probs_key not in signals:
            logger.info("Computing target_causal_probs_audit...")
            signal_sequence_buffer: list[np.ndarray] = []
            for batch in dataloader_builder(dataset_audit):
                signal_sequence_buffer.extend(
                    np.asarray(a, dtype=np.float32) for a in target_wrapper.get_causal_probs(batch)
                )
            signals[target_causal_probs_key] = signal_sequence_buffer
            cache_backend.save_sequence(target_causal_probs_key, signal_sequence_buffer, dtype=np.dtype(np.float32))

        # target_neighbor_loss_audit: shape (N_samples, num_neighbors).
        # Iterate the HF dataset directly (NOT via dataloader_builder): torch's
        # default_collate transposes list-of-list columns to (num_neighbors, B),
        # which would silently misalign neighbor losses with their source samples.
        # `Dataset.iter` yields dict-of-lists in true row-major order. We then
        # re-chunk by `neighbors_batch_size` to mirror NeighborhoodMIA's GPU pattern.
        if target_neighbor_loss_key not in signals:
            logger.info("Computing target_neighbor_loss_audit...")
            nbr_chunk = neighbor_spec["params"]["neighbors_batch_size"]
            num_neighbors = neighbor_spec["params"]["num_neighbors"]
            per_batch_losses: list[np.ndarray] = []
            for batch in dataset_audit.huggingface_dataset.iter(batch_size=8):
                neighbors_batch = batch["neighbors"]  # list[list[str]], shape (B, num_neighbors)
                B = len(neighbors_batch)
                flat = [t for row in neighbors_batch for t in row]
                flat_losses = np.zeros(len(flat), dtype=np.float32)
                for i in range(0, len(flat), nbr_chunk):
                    flat_losses[i : i + nbr_chunk] = target_wrapper.get_loss(
                        {"text": flat[i : i + nbr_chunk]}
                    )
                per_batch_losses.append(flat_losses.reshape(B, num_neighbors))
            neighbor_losses = np.concatenate(per_batch_losses, axis=0)
            assert neighbor_losses.shape == (
                len(dataset_audit),
                num_neighbors,
            ), f"neighbor_losses shape {neighbor_losses.shape} != ({len(dataset_audit)}, {num_neighbors})"
            signals[target_neighbor_loss_key] = neighbor_losses
            cache_backend.save_tensor(target_neighbor_loss_key, neighbor_losses)

        del target_wrapper
        _release_model("target")

    # Reference-model signals — instantiate the reference wrapper only on cache miss.
    if reference_loss_key not in signals:
        logger.info("Reference signal cache miss — loading reference model wrapper.")

        ## Reference Model loading (TODO use a context manager ?)

        ref_wrapper = use_case.reference_model_wrapper_factory()
        signal_tensor_buffer = []
        for batch in dataloader_builder(dataset_audit):
            signal_tensor_buffer.append(LossExtractor().extract(ref_wrapper, batch))
        signals[reference_loss_key] = np.concatenate(signal_tensor_buffer)
        cache_backend.save_tensor(reference_loss_key, signals[reference_loss_key])
        del ref_wrapper
        _release_model("reference")

    target_loss_audit = signals[target_loss_key]
    target_causal_probs_audit = signals[target_causal_probs_key]
    reference_loss_audit = signals[reference_loss_key]
    target_neighbor_loss_audit = signals[target_neighbor_loss_key]

    # ------------------- Other required information (per-batch before) ------------------- #

    # Zlib entropy — dataset-only signal, computed via HF map (parallel + auto-cached on disk).
    dataset_audit = dataset_audit.huggingface_dataset.map(
        lambda b: {"zlib_entropy": [len(_zlib.compress(t.encode("utf-8"))) for t in b["text"]]},
        batched=True,
        num_proc=max(1, (os.cpu_count() or 1) // 2),
    )
    zlib_entropy_audit = np.asarray(dataset_audit["zlib_entropy"], dtype=np.float32)

    # ------------------- Run MIA ------------------- #

    # Add Neighbors

    ## Leverage precomputed signals in MIAs directly
    loss_mia, perplexity_mia, zlib_mia, minkprobs_mia, reference_mia, neighbor_mia = mia_list

    # NOTE : check de length ?
    loss_mia_scores = loss_mia.compute_mia_score_from_signals(loss_audit_target=target_loss_audit)
    perplexity_mia_scores = perplexity_mia.compute_mia_score_from_signals(
        causalprobs_audit_target=target_causal_probs_audit
    )
    minkprobs_mia_scores = minkprobs_mia.compute_mia_score_from_signals(
        causal_probs=target_causal_probs_audit, k=minkprobs_mia.k
    )  # TODO either static, then additional parameters must be fed (as done here), or non-static
    zlib_mia_scores = zlib_mia.compute_mia_score_from_signals(
        causalprobs_audit_target=target_causal_probs_audit, zlib_entropy=zlib_entropy_audit
    )
    reference_mia_scores = reference_mia.compute_mia_score_from_signals(
        loss_audit_target=target_loss_audit, loss_audit_reference=reference_loss_audit
    )
    neighbor_mia_scores = neighbor_mia.compute_mia_score_from_signals(
        loss_audit_target=target_loss_audit,
        loss_audit_neighbors_target=target_neighbor_loss_audit,
    )

    # ------------------- Report ------------------- #

    mia_results_dict: dict[str, MIAResult] = {
        loss_mia.__class__.__name__: MIAResult(membership_audit, loss_mia_scores),
        perplexity_mia.__class__.__name__: MIAResult(membership_audit, perplexity_mia_scores),
        minkprobs_mia.__class__.__name__: MIAResult(membership_audit, minkprobs_mia_scores),
        zlib_mia.__class__.__name__: MIAResult(membership_audit, zlib_mia_scores),
        reference_mia.__class__.__name__: MIAResult(membership_audit, reference_mia_scores),
        neighbor_mia.__class__.__name__: MIAResult(membership_audit, neighbor_mia_scores),
    }

    output_dir = Path("output/reports/cli") / use_case_name
    output_dir.mkdir(parents=True, exist_ok=True)
    generate_mia_report(
        results=mia_results_dict,
        output_dir=output_dir,
        title=f"MIA Report — run {use_case_name} with mias {', '.join(mia_names)}",
        target_model_name=getattr(use_case, "target_model_name", None),
    )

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
