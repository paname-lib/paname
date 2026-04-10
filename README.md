<!--
# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense
-->


# Paname documentation

## Context

According to the opinion of 17/12/2024 from EDPB : 
- AI models trained on personal data cannot, in all cases be considered anonymous
- As a consequence, a conformity assessement should be conducted to demonstrate that the model is anonymous
- In practice, this conformity assessment will rely on running extraction techniques on ai models
- The level of tests to consider may depend on the development & deployment of the ai model.


## Description

Paname aims at facilitating conformity assessment of ML models to RGPD, by aggregating and standardizing extraction techniques.

To this end the library is meant to
- define and implement abstractions for the different extraction techniques
- facilitate running extraction technique on production ml models at lower cost
- allow contribution and standardization of new extraction technique from the academic community

In practice, extraction techniques are segmented in 3 types : 
- **Membership Inference Attacks (MIA)** : guess if a sample was present in the training data (binary classification).
- **Attribute Inference Attacks (AIA)** : infer information on a sensitive data column.
- **Reconstruction Attacks (RA)** : reconstruct training samples. <!-- TODO is this rather called m-inv ?-->

These extraction techniques require more or less priors and access on training data and the ai model, denoted as the **Threat Model**.
Performance of extraction techniques may vary depending on the Threat Model, which may help orient defense mechanisms in ai systems.



## Installation

```bash
# Clone repository and navigate to project
git clone https://code.peren.gouv.fr/peren/2025-paname/paname.git
cd paname

# Dependency installation via uv==0.9.11
python -m venv .venv
uv sync --all-extras --all-groups

# Check installation by running test
uv run pytest tests/
# To run only tests that do not query huggingface
uv run pytest tests/ -k "not huggingface" 
```

## Use


To run Paname on registered use-cases (target model + dataset) : 

For use-case `GPT2_WIKITEXT` This project with 3 score-based MIAs : Min-k-prob Z-lib Perplexity : 

```
# Run CLI example
uv run python scripts/run_mia.py run-mia --use-case-name GPT2_WIKITEXT --mias Min-k-prob Z-lib Perplexity
```

Registered use-cases include both the user original use-case, and Paname adapters. To detail the process, we built
notebooks :

- [examples/notebooks/mia_perplexity.py](mia_perplexity.py) : Run a simple score-based MIA (perplexity score) on a LLM. In this simple case, MIA is performed via a simple overfitting check through the perplexity (higher perplexity = less likely to be a member of the training set).
- [examples/notebooks/mia_report_demo.py](mia_report_demo.py) : offline shadow-model integration pattern for a sklearn classifier.
- [examples/notebooks/mia_torchclassifier_with_shadow_models.py](mia_torchclassifier_with_shadow_models.py) : offline shadow-model integration pattern for a torch classifier trained on CIFAR100 (Shadow Model Training can take some time)

Alternatively, mia_sklearn_with_shadow_models can also be launched as a script:
- [examples/mia_sklearn_with_shadow_models.py](examples/shadow_model_training_offline.py) : offline shadow-model integration pattern



## Documentation

To generate the API documentation using Sphinx:
```bash
cd docs/
make html
```

## DINUM Tests

* [Introduction to the theory](theory/Introduction.md) of privacy attacks, to understand the context of PANAME
* [Guide and instructions](theory/guide_dinum.md) for running the tests
* Feedbacks : you can provide feedback by creating issues, and/or writing a report (feel free to do as you feel)


## Licence

Ce projet est sous licence LicenseRef-PanameLicense. Une copie intégrale du texte
de la licence se trouve dans le fichier [`/LICENSES/LICENCE_PHASE_DE_TEST.pdf`](/LICENSES/LICENCE_PHASE_DE_TEST.pdf).

## Funding

Paname is a joint project of ANSSI, CNIL, INRIA and PEReN.
