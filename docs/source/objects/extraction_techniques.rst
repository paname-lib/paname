..
   SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
..
   SPDX-License-Identifier: LicenseRef-PanameLicense

Extraction techniques
======================

Using extraction techniques
---------------------------

Extraction techniques operate on model wrappers rather than directly on a
specific model backend. A wrapper exposes the capabilities an attack needs,
such as loss, logits, or generation. A dataset and a dataloader builder provide
the data to process; signal extractors use the wrapper to obtain quantities
such as losses or probabilities. See :doc:`data` for dataset and dataloader
helpers.

Attacks use :class:`~paname.extraction_techniques.mia.base.SignalBasedAbstractMIA`,
which separates signal extraction from scoring. Call ``fit_mia`` before
scoring when the attack requires fitting, using the data required by that
attack. ``compute_mia_score`` returns one score per sample; a higher score
indicates stronger evidence of membership.

For example, this downloads a small Hugging Face model and scores two texts
with ``LossMIA``, which does not require fitting:

.. code-block:: python

   from datasets import Dataset
   from transformers import AutoModelForCausalLM, AutoTokenizer

   from paname.extraction_techniques.mia import LossMIA
   from paname.io.dataset import PanameDataset
   from paname.io.huggingface import make_dataloader_builder_huggingface
   from paname.signal_extraction.model_wrappers.huggingface_lm import HuggingfaceCausalLMWrapper

   model_name = "sshleifer/tiny-gpt2"
   tokenizer = AutoTokenizer.from_pretrained(model_name)
   model = AutoModelForCausalLM.from_pretrained(model_name)
   wrapper = HuggingfaceCausalLMWrapper(model, tokenizer, device="cpu")

   audit_dataset = PanameDataset(
       Dataset.from_dict({
           "text": ["The weather is sunny today.", "A small example of text."],
           "membership": [True, False],
       })
   )
   dataloader_builder = make_dataloader_builder_huggingface(batch_size=2)
   scores = LossMIA(wrapper).compute_mia_score(audit_dataset, dataloader_builder)
   print(scores)

The membership labels above are placeholders, not verified training data.
For a meaningful audit, use samples with known membership in the model's
training data. The example requires a network connection to download the model.

Some attacks also require a reference model or a :ref:`shadow model pool
<shadow-model-pools>`. See :doc:`../adding_attack` for how to implement a
signal-based attack and :doc:`../quickstart` for complete examples.

Reconstruction attacks implement
:class:`~paname.extraction_techniques.reconstruction.base.AbstractReconstruction`:
``reconstruct`` generates and scores candidate samples. Discoverable extraction
instead evaluates prefix/suffix token pairs through ``DiscoverableExtraction.compute``.

Membership inference attacks
----------------------------

DirectAttackModelMIA
~~~~~~~~~~~~~~~~~~~~

.. autoclass:: paname.extraction_techniques.mia.DirectAttackModelMIA
   :no-members:
   :no-index:

GradientMIA
~~~~~~~~~~~

.. autoclass:: paname.extraction_techniques.mia.GradientMIA
   :no-members:
   :no-index:

LossMIA
~~~~~~~

.. autoclass:: paname.extraction_techniques.mia.LossMIA
   :no-members:
   :no-index:

MinKProbMIA
~~~~~~~~~~~

.. autoclass:: paname.extraction_techniques.mia.MinKProbMIA
   :no-members:
   :no-index:

MultiTargetHSJA
~~~~~~~~~~~~~~~

.. autoclass:: paname.extraction_techniques.mia.MultiTargetHSJA
   :no-members:
   :no-index:

NeighborhoodMIA
~~~~~~~~~~~~~~~

.. autoclass:: paname.extraction_techniques.mia.NeighborhoodMIA
   :no-members:
   :no-index:

NoiseLabelOnlyMIA
~~~~~~~~~~~~~~~~~

.. autoclass:: paname.extraction_techniques.mia.NoiseLabelOnlyMIA
   :no-members:
   :no-index:

PerplexityMIA
~~~~~~~~~~~~~

.. autoclass:: paname.extraction_techniques.mia.PerplexityMIA
   :no-members:
   :no-index:

ReferenceBasedMIA
~~~~~~~~~~~~~~~~~

.. autoclass:: paname.extraction_techniques.mia.ReferenceBasedMIA
   :no-members:
   :no-index:

ZlibMIA
~~~~~~~

.. autoclass:: paname.extraction_techniques.mia.ZlibMIA
   :no-members:
   :no-index:

DiffusionCliqueMIA
~~~~~~~~~~~~~~~~~~

.. autoclass:: paname.extraction_techniques.reconstruction.diffusion_clique.DiffusionCliqueMIA
   :no-members:
   :no-index:

Shadow-model-based attacks
~~~~~~~~~~~~~~~~~~~~~~~~~~

These attacks use a :ref:`shadow model pool <shadow-model-pools>` to obtain
signals from models trained on subsets of a population dataset.

AttackModelWithShadowModelsMIA
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. autoclass:: paname.extraction_techniques.mia.AttackModelWithShadowModelsMIA
   :no-members:
   :no-index:

LiRA
^^^^

.. autoclass:: paname.extraction_techniques.mia.LiRA
   :no-members:
   :no-index:

RMIA
^^^^

.. autoclass:: paname.extraction_techniques.mia.RMIA
   :no-members:
   :no-index:

.. _shadow-model-pools:

Shadow model pools
~~~~~~~~~~~~~~~~~~

A shadow model pool manages the models needed for shadow model attacks. The current local
pool loads models that have already been trained; it does not train them.
The population dataset and its ordering must match the membership masks and
the data used to train the shadow models. See the
:doc:`shadow model notebook <../examples/3.mia_torchclassifier_w_shadow_models>`
for a simple example.

.. autoclass:: paname.extraction_techniques.mia.shadow_model_pool.base.AbstractShadowModelPool
   :no-members:
   :no-index:

.. autoclass:: paname.extraction_techniques.mia.shadow_model_pool.local_model.LocalModelShadowModelPool
   :no-members:
   :no-index:

.. autoclass:: paname.extraction_techniques.mia.shadow_model_pool.base.ResamplingDetails
   :no-members:
   :no-index:

Reconstruction attacks
----------------------

Reconstruction attacks generate candidate training samples from a model and
assign each candidate a score. A higher score indicates greater confidence
that the candidate reconstructs a training sample. The
:class:`~paname.extraction_techniques.reconstruction.base.AbstractReconstruction`
interface exposes both steps through ``reconstruct``, which returns the
candidates and their scores for evaluation.

DiffusionCliqueReconstruction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: paname.extraction_techniques.reconstruction.DiffusionCliqueReconstruction
   :no-members:
   :no-index:

InformedAdversaryReconstruction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: paname.extraction_techniques.reconstruction.InformedAdversaryReconstruction
   :no-members:
   :no-index:

LLMFromSamplingReconstruction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: paname.extraction_techniques.reconstruction.LLMFromSamplingReconstruction
   :no-members:
   :no-index:

Discoverable extraction
-----------------------

Discoverable extraction evaluates whether a causal language model can reproduce
a given suffix after its prefix. For each token-ID pair, it estimates the
probability of generating the complete suffix at least once in ``n`` independent
attempts under a chosen sampling policy. The extraction rate is the fraction
of pairs whose probability reaches the threshold ``p``. The evaluation uses
top-k log-probabilities rather than generating samples.

DiscoverableExtraction
~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: paname.extraction_techniques.discoverable_extraction.DiscoverableExtraction
   :no-members:
   :no-index:
