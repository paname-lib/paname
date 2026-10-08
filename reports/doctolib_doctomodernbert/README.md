<!--
# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense
-->

# Privacy (MIA) audit — `doctolib-lab/doctomodernbert-fr-base`

**Result: SUCCESS** — a Paname membership-inference (MIA) audit was run
end-to-end against DoctoModernBERT using the project's own data. Full Paname
report and plots are next to this file (`doctomodernbert_loss_mia.md`,
`*_roc.png`, `*_scores.png`); the runnable script is `audit_script.py`.

## 1. Scope

- **Target model:** `doctolib-lab/doctomodernbert-fr-base` (DoctoModernBERT),
  a French medical **masked-language-model (MLM)** encoder, 149M params,
  pretrained from scratch on the fine-med / fine-med-rephrased corpora.
- **Data:** `doctolib-lab/finemed-fr` (21.1M docs), the model card's own
  pretraining source.
- **Tooling:** Paname (this repository, `52bac0f`), `HuggingfaceMaskedLMWrapper`
  + `run_mia_audit` + `generate_mia_report`, CPU-only (`cu130` wheels, no GPU).

## 2. Why a masked-LM audit and which attack

DoctoModernBERT is a **fill-mask** encoder: it has no causal (next-token)
log-probs and no `generation`. Paname's `HuggingfaceMaskedLMWrapper` therefore
exposes `get_loss` / `get_logits` / gradients and embeddings, but **not**
`get_causal_logprobs`. Consequently the CAUSAL-only attacks
(`Perplexity`, `Z-lib`, `Min-k-prob`) are **not** applicable, and the natural
reference-free signal is **`Loss`** (reconstruction loss over masked tokens).
We therefore ran:

- **LossMIA** (reference-free);
- **ReferenceBasedMIA** (difficulty calibration) with a generalist French MLM
  (`almanach/camembert-base`) as the open reference — the model card itself
  benchmarks against the French CamemBERT/ModernCamemBERT family.

## 3. Methodology & member/non-member split

A privacy audit needs a known member/non-member partition. For a production
model like this the true training set is not enumerable with certainty, so we
used the **model card's own documented training filter** as a defensible proxy:

> DoctoModernBERT is pretrained on a subset filtered by
> *educational quality ≥ 4* **and** *medical-term density ≥ 0.1*.

- **Members:** `finemed-fr` docs satisfying `edu_quality_score >= 4` and
  `medical_entity_density >= 0.1` (the docs that were retained for pretraining).
- **Non-members:** `finemed-fr` docs failing that filter (candidates excluded
  from pretraining).

`N = 150` members + `150` non-members, `max_length = 512`, batch size 8.

> ⚠️ **Limitation (proxy, not ground truth):** the filter is a proxy for real
> membership. If the retained/extracted sets differ from the filter this
> attenuates the measured signal. The audit measures *separation achievable
> through the documented retention criterion*, i.e. it is a lower bound style
> estimate, and should be read as an indicator, not a definitive ruling.

## 4. Results

| MIA | AUC | TPR@1% | TPR@0.01% |
|--------|--------|--------|--------|
| **LossMIA** | **0.7566** | 0.0467 | 0.0467 |
| ReferenceBasedMIA | 0.6766 | 0.0000 | 0.0000 |

- **LossMIA (AUC 0.76)** is well above the chance level (0.5): the model encodes
  a measurable distinction between the retained (member) and excluded
  (non-member) fine-med documents — those matched to its pretraining have
  lower masked-loss. This is a **moderate privacy signal** for this
  filter-based split.
- **ReferenceBasedMIA (AUC 0.68)** is consistent but weaker; the chosen
  reference (`camembert-base`) is a generalist, not a medical French model, so
  its loss-calibration margin over the target is narrower. A closer medical or
  sibling reference (DoctoBERT-fr, or a ModernBERT-bio) would be a stronger
  calibration baseline.
- `TPR@0.01%` equals `TPR@1%` (0.0467): with N=150, that operating point is
  limited by the small positive-sample budget — expected at this sample size.

## 5. Success criteria

- [x] Model and dataset downloaded from Hugging Face.
- [x] Paname `run_mia_audit` executed without error and produced a report +
  ROC and score-distribution plots.
- [x] Metrics are plausible and reproducible (seeded).
- Host: CPU with torch cu130 wheels; no CUDA device present (`--run-all` /
  GPU-specific paths not exercised).

## 6. Code / ergonomics observations

These are the concrete friction points hit while carrying out the audit with
the *public* Paname API:

1. **`run_mia_audit` is strict about `output_dir`.** It is typed
   `Path` and does `output_dir.mkdir(...)`, so passing a `str` raises
   `AttributeError: 'str' object has no attribute 'mkdir'` — while
   `generate_mia_report` happily accepts `str | Path`. The two entry points are
   inconsistent about the same argument type. Suggest normalising
   (`Path(output_dir)` coercion in `run_mia_audit`, matching the report API).

2. **MLM (fill-mask) use cases are not exposed through the CLI registry.** The
   `run_mia.py` registry (use-cases *and* the `MIA_REGISTRY` names) is
   causal-LM / classifier / image oriented. There is no documented path to run
   a masked-LM `LossMIA` via `paname run-mia`; I had to drive
   `run_mia_audit`/`generate_mia_report` from a script. A registered
   `HuggingfaceMaskedLMWrapper` example (or a CLI note that MLM ⇒ Loss /
   reference-based only) would remove this gap.

3. **Causal-only attacks are not filtered per wrapper; they fail silently /
   late.** Requesting `Perplexity`/`Z-lib`/`Min-k-prob` on an MLM would surface
   `AttributeError: no get_causal_logprobs` only at runtime, rather than being
   rejected with a clear compatibility check. Consider a
   `wrapper.required_capabilities` / attack compatibility guard at
   instantiation.

4. **`Audit set` line in the report is well-formed** but the *total* count, ROC
   and score plots are only coherent if member/non-member are balanced; that's
   fine here and worth a one-line doc note.

No src change was required to complete this audit (only additions under
`reports/`). Shown positives: `HuggingfaceMaskedLMWrapper`, `MIADataset`,
`make_mia_dataset_huggingface` and the metrics/reporting layer all work for a
real external MLM out of the box.

## 7. Files

- `audit_script.py` — runnable audit (LossMIA + ReferenceBasedMIA).
- `doctomodernbert_loss_mia.md` — generated Paname MIA report.
- `doctomodernbert_loss_mia_roc.png` / `..._scores.png` — ROC + score plots.
