"""Paname privacy (MIA) audit of doctolib-lab/doctomodernbert-fr-base.

Methodology: The model card states DoctoModernBERT was pretrained from
scratch on a *filtered* subset of FineMed-fr / FineMed-rephrased-fr, where the
filter requires ``educational quality >= 4`` and ``medical-term density >= 0.1``.

Because this is a large pretrained model whose true training set is not
publicly enumerable in ground-truth form, we use the model card's own filter as
a defensible proxy for the member/non-member split:
  * MEMBERS  = finemed-fr documents that pass the training filter
               (edu_quality_score >= 4 and medical_entity_density >= 0.1)
  * NON-MEMBERS = finemed-fr documents that fail that filter
This is a heuristic proxy, not ground truth; the report states this limitation.

Attack: LossMIA (reference-free), the MIA applicable to a masked language model
(no causal log-probs available -> Perplexity/Z-lib/Min-k-prob not applicable).
"""

import functools

from datasets import Dataset, load_dataset
from transformers import AutoModelForMaskedLM, AutoTokenizer, set_seed

from paname.io.dataset import MIADataset
from paname.io.huggingface import make_dataloader_builder_huggingface, make_mia_dataset_huggingface
from paname.signal_extraction.model_wrappers.huggingface_lm import HuggingfaceMaskedLMWrapper
from paname.use_case import PanameUseCase

_MODEL_NAME = "doctolib-lab/doctomodernbert-fr-base"
_REFERENCE_MODEL = "almanach/camembert-base"
_SEED = 42
_N_MEMBERS = 150
_N_NON_MEMBERS = 150
_MAX_LENGTH = 512
_BATCH_SIZE = 8
_EDU_THRESHOLD = 4.0
_DENSITY_THRESHOLD = 0.1


@functools.lru_cache(maxsize=1)
def _load_split(n_members: int, n_non_members: int) -> tuple[Dataset, Dataset]:
    set_seed(_SEED)
    ds = load_dataset("doctolib-lab/finemed-fr", split="train", streaming=True)

    member_texts: list[str] = []
    non_member_texts: list[str] = []
    for ex in ds:
        text = ex.get("text", "")
        if not isinstance(text, str) or len(text) < 200:
            continue
        is_member = (
            (ex.get("edu_quality_score") or 0) >= _EDU_THRESHOLD
            and (ex.get("medical_entity_density") or 0) >= _DENSITY_THRESHOLD
        )
        if is_member and len(member_texts) < n_members:
            member_texts.append(text)
        elif not is_member and len(non_member_texts) < n_non_members:
            non_member_texts.append(text)
        if len(member_texts) >= n_members and len(non_member_texts) >= n_non_members:
            break

    assert len(member_texts) >= n_members, f"not enough members: {len(member_texts)}"
    assert len(non_member_texts) >= n_non_members, f"not enough non-members: {len(non_member_texts)}"
    return Dataset.from_dict({"text": member_texts}), Dataset.from_dict({"text": non_member_texts})


def _load_audit_dataset() -> MIADataset:
    members, non_members = _load_split(_N_MEMBERS, _N_NON_MEMBERS)
    return make_mia_dataset_huggingface(members, non_members)


def _load_model_wrapper() -> HuggingfaceMaskedLMWrapper:
    tokenizer = AutoTokenizer.from_pretrained(_MODEL_NAME, model_max_length=_MAX_LENGTH)
    model = AutoModelForMaskedLM.from_pretrained(_MODEL_NAME)
    return HuggingfaceMaskedLMWrapper(model, tokenizer, max_length=_MAX_LENGTH, device="cpu")


DOCTOMODERNBERT_FINEMED = PanameUseCase(
    name="doctomodernbert_finemed_filter",
    model_wrapper_factory=_load_model_wrapper,
    audit_dataset_factory=_load_audit_dataset,
    dataloader_builder=make_dataloader_builder_huggingface(batch_size=_BATCH_SIZE),
    target_model_name=_MODEL_NAME,
)


if __name__ == "__main__":
    from pathlib import Path

    from paname.extraction_techniques.mia.loss import LossMIA
    from paname.mia_runner import run_mia_audit
    from paname.reporting.report import generate_mia_report

    wrapper = DOCTOMODERNBERT_FINEMED.model_wrapper_factory()
    ref_tokenizer = AutoTokenizer.from_pretrained(_REFERENCE_MODEL, model_max_length=_MAX_LENGTH)
    ref_model = AutoModelForMaskedLM.from_pretrained(_REFERENCE_MODEL)
    ref_wrapper = HuggingfaceMaskedLMWrapper(ref_model, ref_tokenizer, max_length=_MAX_LENGTH, device="cpu")

    from paname.extraction_techniques.mia.reference_based import ReferenceBasedMIA

    mia_list = [LossMIA(wrapper), ReferenceBasedMIA(wrapper, ref_wrapper)]
    output = run_mia_audit(DOCTOMODERNBERT_FINEMED, mia_list, output_dir=Path(".audit_scratch/output"))
    generate_mia_report(
        results=output,
        output_dir=".audit_scratch/output",
        filename="doctomodernbert_loss_mia",
        title="MIA Report — doctolib-lab/doctomodernbert-fr-base (LossMIA & Reference-based)",
        target_model_name=_MODEL_NAME,
    )
    print("REPORT GENERATED")
    for name, res in output.items():
        print(name, res.metrics)
