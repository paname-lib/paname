..
   SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
..
   SPDX-License-Identifier: MIT

:orphan:

Discoverable extraction
=======================

Can a language model reproduce a known text continuation exactly when given
its prefix? Discoverable extraction measures this for candidate texts under
a chosen sampling policy and query budget.

Start with the tutorial
-----------------------

Open the `discoverable extraction notebook on GitHub
<https://github.com/paname-lib/paname/blob/main/examples/cookbook/8.discoverable_extraction.ipynb>`_.
It walks through a local Hugging Face model, preparing prefix/suffix pairs,
scoring continuations, and plotting extraction-rate curves for different
query budgets and probability thresholds.

To run it, follow :doc:`installation`, then open the notebook in Jupyter
from the cloned repository.

1. Prepare the texts
--------------------

Split each candidate text into a **prefix** supplied to the model and a
**suffix** whose exact reproduction you want to measure. Encode both as
token IDs with the model's tokenizer. The evaluator accepts ``prefix`` and
``suffix`` columns; membership labels are not required.

The dataloader must preserve example order, include every example and leave
the token sequences unpadded. It controls batch size.

2. Connect the model
--------------------

Use a wrapper exposing
:class:`~paname.signal_extraction.model_wrappers.base.TopKCausalLogProbsWrapper`:
the evaluator needs the top-k next-token distributions at each position in
the prefix and suffix, with their token IDs.

* **Hugging Face:** `HuggingfaceCausalLMWrapper
  <https://github.com/paname-lib/paname/blob/main/src/paname/signal_extraction/model_wrappers/huggingface_lm.py>`_.
  Set ``custom_preprocess_batch`` using
  :func:`~paname.signal_extraction.model_wrappers.huggingface_text_utils.make_token_id_batch_preprocessor`,
  as shown in the notebook.
* **GGUF / llama.cpp:** `GGUFModelWrapper
  <https://github.com/paname-lib/paname/blob/main/src/paname/signal_extraction/model_wrappers/gguf_lm.py>`_.
  Use a preprocessing hook that returns the token-ID sequences as-is.
* **vLLM offline:** `VllmModelWrapper
  <https://github.com/paname-lib/paname/blob/main/src/paname/signal_extraction/model_wrappers/vllm_offline_lm.py>`_.
  Use a preprocessing hook returning token-ID sequences. Requires CUDA and
  the ``vllm-llm`` extra.
* **Remote API:** `OpenAICompatibleLLMWrapper
  <https://github.com/paname-lib/paname/blob/main/src/paname/signal_extraction/model_wrappers/online_api_lm.py>`_.
  Use a preprocessing hook returning token-ID sequences and check that the
  endpoint supports token-ID prompts and the required prompt log probabilities.

For another model, follow the `custom model tutorial
<https://github.com/paname-lib/paname/blob/main/examples/cookbook/4.mia_w_custom_wrapper.ipynb>`_
and expose the top-k causal log-probability signal.

3. Choose the measurement
-------------------------

* **Sampling policy:** choose greedy decoding, top-k or nucleus (top-p),
  using :class:`~paname.signal_extraction.model_wrappers.text_sampling.TextSamplingParameters`.
  For nucleus sampling, the distribution is approximated using the fetched
  top-k tokens; ``top_k`` controls that fetch budget.
* **n:** the number of independent generation attempts allowed per example.
* **p:** the minimum probability of recovering the complete suffix at least
  once within those attempts.

If the suffix has probability ``q`` in one attempt, its probability of
appearing at least once in ``n`` attempts is ``1 - (1 - q)**n``. An example
is ``(n, p)``-extractable when this probability is at least ``p``. The
extraction rate is the fraction of candidate examples meeting that condition.

4. Compute and compare curves
-----------------------------

Use :class:`~paname.experimental.extraction_techniques.discoverable_extraction.evaluation.DiscoverableExtraction`
with your wrapper. Its ``compute`` method evaluates one choice of ``n`` and
``p``. To compare several budgets or thresholds, call
``compute_suffix_log_probabilities`` once for each sampling policy and reuse
those scores with
:func:`~paname.experimental.extraction_techniques.discoverable_extraction.metrics.discoverable_extraction_rate`.

The evaluator derives probabilities from model scores; it does not actually
generate ``n`` continuations. Compare a greedy baseline with your selected
stochastic policy, as in the notebook.

Code and API reference
----------------------

* `Evaluator implementation
  <https://github.com/paname-lib/paname/blob/main/src/paname/experimental/extraction_techniques/discoverable_extraction/evaluation.py>`_
  and :doc:`generated/paname/experimental/extraction_techniques/discoverable_extraction/evaluation/index`.
* `Extraction metrics
  <https://github.com/paname-lib/paname/blob/main/src/paname/experimental/extraction_techniques/discoverable_extraction/metrics.py>`_
  and :doc:`generated/paname/experimental/extraction_techniques/discoverable_extraction/metrics/index`.

For membership inference or reconstruction guidance, return to
:doc:`find_your_start`.
