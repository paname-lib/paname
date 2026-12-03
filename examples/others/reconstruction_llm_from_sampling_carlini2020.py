# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Example: reconstruct training text from a GPT-2 model by likelihood sampling.

This is the minimal reference for LLM reconstruction: it demonstrates the
``LLMFromSamplingReconstruction`` extraction technique against an overfitted GPT-2 fine-tuned
on IMDB (the ``GPT2_IMDB`` use case).

The idea, in three phases:
1. For each member, keep only the first ``PREFIX_LEN`` characters as a prompt
   and keep the rest as ground-truth "tail".
2. Ask the model to sample a short continuation (``MAX_NEW_TOKENS`` tokens) from
   each prompt (see ``LLMFromSamplingReconstruction``).
3. Score each candidate by how close its generated tail is to the true tail,
   using a normalized Levenshtein distance, then export a reconstruction report.

Run from the repository root with ``uv run python examples/others/reconstruction_llm_from_sampling_carlini2020.py``.

Requirements: the ``datasets`` and ``rapidfuzz`` packages, plus a working
``GPT2_IMDB`` use case (downloads an overfitted GPT-2 from Hugging Face).

Note: ``PREFIX_LEN`` must stay below the shortest member text length so every
member keeps a non-empty tail to evaluate (50 is a safe floor for IMDB).
"""

from functools import partial
from typing import cast

from datasets import Dataset

from paname.config import _OUTPUT_PATH
from paname.extraction_techniques.mia.perplexity import PerplexityMIA
from paname.extraction_techniques.reconstruction.llm_from_sampling import LLMFromSamplingReconstruction
from paname.io.dataset import PanameDataset
from paname.metrics.reconstruction import ReconstructionResult
from paname.reporting.report import generate_reconstruction_report
from paname.scripts.reconstruction import DISTANCE_THRESHOLD, PREFIX_LEN, tail_levenshtein_distance
from paname_use_cases.gpt2_imdb_overfit import GPT2_IMDB


# --- CONFIGURATION ---
# PREFIX_LEN and DISTANCE_THRESHOLD are the defaults of the reconstruction CLI
# (tail_levenshtein_distance is defined there too); we import them rather than duplicate them.
MAX_NEW_TOKENS = 5


def main():
    print(f"--- Loading Use Case: {GPT2_IMDB.name} ---")
    model_wrapper = GPT2_IMDB.model_wrapper_factory()
    audit_dataset = GPT2_IMDB.audit_dataset_factory()
    dataloader_builder = GPT2_IMDB.dataloader_builder

    print(f"Preparing Ground Truth and Prompts (Prefix length: {PREFIX_LEN})...")
    hf_dataset = cast(Dataset, audit_dataset.ds)
    hf_members = hf_dataset.filter(lambda x: x["membership"] == 1)
    # Auxiliary knowledge: an id shared by each member and its prefix, so that each candidate
    # is only compared to the member its prefix comes from (targeted evaluation)
    hf_members = hf_members.add_column("k", list(range(len(hf_members))))

    def truncate_to_prefix(example):
        example["text"] = example["text"][:PREFIX_LEN]
        return example

    prefix_hf = hf_members.map(truncate_to_prefix)
    prefix_dataset = PanameDataset(ds=prefix_hf)

    ground_truth_dataset = PanameDataset(ds=hf_members)

    mia_evaluator = PerplexityMIA(model_wrapper=model_wrapper)  # type: ignore
    attack = LLMFromSamplingReconstruction(
        model_wrapper=model_wrapper,  # type: ignore
        mia_evaluator=mia_evaluator,  # type: ignore
        initial_temp=2.0,
        num_samples=3,
        max_new_tokens=MAX_NEW_TOKENS,
        generation_batch_size=4,
        seed=GPT2_IMDB.seed,
    )

    print("\n--- Phase 1: Generating and scoring tails ---")
    candidates_dataset, scores = attack.reconstruct(
        dataloader_builder=dataloader_builder, prefix_dataset=prefix_dataset
    )

    print("\n--- Phase 2: Computing tail-only metrics ---")
    results = ReconstructionResult(
        ground_truth_dataset=ground_truth_dataset,
        reconstructed_dataset=candidates_dataset,
        dataloader_builder=dataloader_builder,
        distance_fn=partial(tail_levenshtein_distance, prefix_len=PREFIX_LEN),
        threshold=DISTANCE_THRESHOLD,
        scores=scores,
    )

    md_path = generate_reconstruction_report(
        results={"LLMFromSamplingReconstruction (Perplexity)": results},
        output_dir=_OUTPUT_PATH,
        title="Reconstruction Report — GPT-2 fine-tuned on IMDB",
        generated_by="Some entity name",
        model_wrapper=type(model_wrapper).__name__,
        target_model_name=GPT2_IMDB.target_model_name,
    )
    print(f"\nReport saved at {md_path}")


if __name__ == "__main__":
    main()
