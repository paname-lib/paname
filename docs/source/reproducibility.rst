..
   SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
..
   SPDX-License-Identifier: MIT

Reproducibility
===============

Set ``seed`` on each stochastic component. The value ``0`` is a valid seed.
For reproducible runs, construct fresh components with the same seeds, inputs,
backend, device and batching configuration. Stateful samplers advance their
local random stream across successive calls; they do not restart it per sample.
``seed=None`` leaves sampling unseeded, except that the sklearn use case builder
defaults to seed 0 and unseeded sklearn attack models preserve their blueprint's
configured random states.

Membership inference
--------------------

* ``DirectAttackModelMIA`` and ``AttackModelWithShadowModelsMIA`` propagate their seed to
  every exposed sklearn ``random_state``, including nested pipeline and ensemble
  components. They clone the blueprint before setting these parameters.
* ``RMIA`` seeds reference-population subsampling in both the calibration and
  transductive workflows. ``random_state`` remains a deprecated alias for ``seed``.
* ``NoiseLabelOnlyMIA`` and ``NeighborhoodMIA`` use the seed of their perturbator
  unless an explicit extraction technique seed overrides it. ``reset_seed(seed)`` on a
  perturbator restarts its local Python, NumPy and PyTorch streams.
* ``MultiTargetHSJA`` passes its seed to the boundary-search perturbators, which
  draw a new child seed for each gradient estimate.
* LiRA and the direct signal-based scores do not sample internally. Their
  reproducibility depends on the supplied models, shadow pool and signals.

Use cases and the CLI
---------------------

``build_sklearn_use_case(seed=...)`` controls target-model training, shadow-model
training and population resampling. The optional third argument of
``shadow_model_pool_factory(dataset, directory, run_seed)`` overrides only the
shadow-training seed. Estimators without a ``random_state`` parameter are also
supported. The old ``random_state`` keyword remains a deprecated alias.

For the CLI, use for example (prefix commands with ``uv run`` after a source installation with
``uv``):

.. code-block:: bash

   paname mia run --use-case-name SKLEARN_CLASSIFIER_SYNTHETIC --mias RMIA --seed 1234

The CLI seed controls the extraction techniques and shadow training, and is recorded in the
report. When omitted, it defaults to ``PanameUseCase.seed``, or 0 if that is unset.
Dataset selection and target-model training use the seeds configured in their
use case factories; the CLI does not override them.
An explicit per-technique seed such as ``--configs.rmia.seed 0`` overrides the CLI
seed for that technique only.

Generation and preprocessing
----------------------------

``LLMFromSamplingReconstruction(seed=...)`` forwards seeds to the backend sampler and offsets
them between generation batches to avoid replaying the same samples.
``DiffusionCliqueReconstruction`` already provides the equivalent seed and batch-offset
mechanism for images. For direct text generation, pass
``TextSamplingParameters(seed=...)`` to the Hugging Face, GGUF or vLLM wrapper.
Discoverable extraction computes probabilities analytically without sampling,
so its sampling configuration's seed has no effect.

``HuggingfaceMaskedLMWrapper(seed=...)`` controls random MLM masking in signal
extraction; ``reset_seed(seed)`` replays the masking stream. This is independent
of the text-generation seed. Neighborhood
perturbation embeds the original tokens, bypassing that random masking, and
seeds its own position selection and embedding dropout.

The Hugging Face, sklearn and torch dataloader builders accept ``seed`` and own
their PyTorch generators. Creating and iterating them does not consume the
process-wide generator. Sample order stays fixed. Custom datasets, transforms
and collation functions must manage their own random state.

Seeds do not guarantee identical results across library versions, different
backends or devices, or nondeterministic GPU kernels. The local RNG isolation
used by perturbators and data loaders avoids resetting randomness elsewhere in
the application; training helpers may intentionally seed their framework.
