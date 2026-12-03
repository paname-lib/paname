..
   SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
..
   SPDX-License-Identifier: MIT
   
Theory
============

==========================================================================
Technical Introduction to Data Extraction Techniques on AI Models
==========================================================================

This document serves as a technical reference for understanding the fundamental concepts behind the PANAME library. The objective of our tool is to standardize the assessment of privacy leakage in Machine Learning models.

During their training phase, AI models can incorporate specific traces of their training data; this is referred to as **memorization**. This memorization is what is exploited by the extraction techniques described below.

----

1. Membership Inference Attacks (MIA)
-------------------------------------

**Membership Inference Attacks**

The Objective
~~~~~~~~~~~~~~

To determine whether a specific data sample :math:`x` was used to train the target model or not. This is the most fundamental technique for evaluating the memorization of AI models, as it aims to extract the most minimal information regarding an input datum. Furthermore, these techniques can serve as a prerequisite for other types of extraction (attribute inference, not yet implemented in the library, and reconstruction).

.. image:: mia_diagram.svg
   :alt: How a Membership Inference Attack (MIA) works
   :align: center

The Mechanism
~~~~~~~~~~~~~~

These techniques rely on the intuition that a model's "behavior" in the vicinity of training data can be statistically distinguished from its behavior in the vicinity of generic data. This can manifest, for example, through:

*   **High confidence:** On training data, the model often predicts with a probability (softmax) closer to 1.
*   **Low entropy:** The probability distribution is "sharper" (more peaked) on training data.

These techniques can generally be formalized as follows. We consider a training dataset :math:`D_{train} \sim \pi` obtained by sampling the probability distribution :math:`\pi` in an i.i.d. manner. We then train the parameters of a model using a stochastic algorithm (e.g., SGD or Adam):

.. math::

   \theta \sim \mathcal{A}(D_{train})

A MIA aims to define a membership score :math:`Score_{MIA}(x, \theta) \in \mathbb{R}` which will serve as a test statistic to distinguish the following hypotheses given :math:`x \sim \pi` and :math:`\theta`:

*  :math:`H_{in}` : :math:`x \in D_{train}`
*  :math:`H_{out}` : :math:`x \not\in D_{train}`

The final classification is obtained using a statistically calibrated threshold :math:`\beta`:

.. math::

   MIA(x,\theta) = 1_{Score_{MIA}(x, \theta)\geq \beta}


Implementation Strategies
~~~~~~~~~~~~~~~~~~~~~~~~~~~

There are two main families of implementation that the library can support:

1. **Shadow Models (Proxy Models):**
    * Several local models ("shadow models") are trained on data similar to that of the target :math:`D_{shadow} \sim \pi` (often called "population data"), with exact knowledge of which samples are "in" and which are "out".
    * A binary classifier (the attack model) is then trained; it takes the prediction vector (logits/probabilities) as input and predicts "Member" or "Non-Member".

2. **Metric-based (Threshold-based):**
    * Simpler and less expensive. A metric is calculated on the input (e.g., loss, maximum confidence).
    * If ``score(x) < threshold``, then :math:`x` is considered a member. The threshold is calibrated statistically.


Threat Model
~~~~~~~~~~~~~

Each MIA requires prior knowledge that can be more or less precise. For example:

* What is the knowledge regarding the distribution :math:`\pi` or the training set :math:`D_{train}`?
* What is the knowledge regarding the training procedure :math:`\mathcal{A}`?
* What is the level of access to the model :math:`\theta` (weights, activations, gradients, logits, labels, etc.)?

Evaluation
~~~~~~~~~~~

The most common metrics for evaluating the performance of an MIA are those associated with binary testing: ROC, AUC-ROC, TPR@FPR=x.

For further reading
~~~~~~~~~~~~~~~~~~~~

* `Membership Inference Attacks on Machine Learning: A Survey <https://arxiv.org/pdf/2103.07853>`_, Hu et. al. 21.


2. Reconstruction Attacks
--------------------------

This type of technique aims to approximately recreate the raw data used during training. Their operational logic may differ depending on the type of model.

A. Case of Discriminative Models (Model Inversion)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

*Applies to: Image classifiers, facial recognition systems, medical diagnostics, etc.*

**The Objective**

The model takes a complex input (:math:`X`) and outputs a class (:math:`Y`). The attacker seeks to do the opposite: find the input :math:`X` that corresponds to a given class :math:`Y`.
*Example: "What does the face of the person identified as 'ID_452' look like?"*

**The Mechanism**

This is an **inverse optimization** problem. We are not looking for an exact piece of data from the dataset, but for a **characteristic representation** (a prototype) that strongly activates the target class.

**Example Implementation Strategy**

1. **Gradient Ascent:**
   We freeze the model weights and perform gradient descent on the input (often initialized with noise).

   .. math::

      x_{t+1} = x_t + \alpha \cdot \nabla_x \text{Logit}(f(x_t), y_{target})

2. **Regularization:**
   Direct optimization often creates images containing artifacts. A pre-trained GAN (Generative Adversarial Network) is used as a regularizer to force the reconstructed image to remain realistic.

----

B. Case of Generative Models (Training Data Extraction)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

*Applies to: LLMs (GPT, Llama), Diffusion Models (Stable Diffusion).*

**The Objective**

These models are designed to generate data that are statistically similar to their training data. The goal is to push them to **regurgitate** (verbatim) exact sequences from their training that they have memorized by mistake (PII, API keys, proprietary code).
*Example: The attacker provides a prefix and the model completes it with private data.*

For a practical way to measure whether a language model reproduces a known
continuation from its prefix, see :doc:`discoverable_extraction`.

**The Mechanism**

The attack exploits the model's propensity to assign an **abnormally low perplexity (loss)** to sequences it has already seen (local "overfitting").

**Implementation Strategies**

1. **"Prompt Engineering" / "Prefix Attack":**
   The model is used with contextual prompts (e.g., "John Doe's email is", specific code blocks) to trigger automatic completion via memorization.

2. **Membership Inference as a filter:**
   Thousands of samples are generated, and then a metric (e.g., perplexity, zlib ratio, min-k prob) is used to sort the generations. Those with the lowest entropy are statistically pure training data.