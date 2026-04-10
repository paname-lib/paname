<!--
# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense
-->

# Prise en main 

## Installation

```bash
# Clone repository and navigate to project
git clone https://code.peren.gouv.fr/peren/2025-paname/paname.git
cd paname

# Dependency installation via uv==0.9.11
python -m venv .venv
uv sync

# Optional additional dependencies installations
--all-groups : installs CI dependencies for contributing
--extra gguf : installs dependencies to run gguf models via llama.cpp
--extra vllm-llm : installs dependencies to run safetensors models via vLLM

# Example : install CI and ggud dependencies

uv sync --all-groups --extra gguf

# Check installation by running test
uv run pytest tests/
# To run only tests that do not query huggingface
uv run pytest tests/ -k "not huggingface" 
```


## Examples d'utilisation

### Notebooks (in the folder `notebooks`)
## Main idea of these notebooks
The goal of these notebooks is to give developers a first idea of what is possible to do with PANAME. The will consist in progressive tutorial to get a proper handling of the library and the abstractions.

For now there will be two notebooks that explain the process of building use-cases and Paname adapters :
- [`examples/notebooks/mia_llm_perplexity.ipynb`](examples/notebooks/1.mia_llm_perplexity.ipynb) : Run a simple score-based MIA (perplexity score) on a LLM. In this simple case, MIA is performed via a simple overfitting check through the perplexity (higher perplexity = less likely to be a member of the training set). There is also [`examples/notebooks/1b.mia_clm_perplexity_api.ipynb`](examples/notebooks/1b.mia_clm_perplexity_api.ipynb) that is the same notebook but accessing the language model with an API

TODO

- [examples/notebooks/mia_report_demo.py](mia_report_demo.py) : offline shadow-model integration pattern for a sklearn classifier.
- [examples/notebooks/mia_torchclassifier_with_shadow_models.py](mia_torchclassifier_with_shadow_models.py) : offline shadow-model integration pattern for a torch classifier trained on CIFAR100 (Shadow Model Training can take some time)

Alternatively, mia_sklearn_with_shadow_models can also be launched as a script:
- [examples/mia_sklearn_with_shadow_models.py](examples/shadow_model_training_offline.py) : offline shadow-model integration pattern

### Registered use-cases
Another approche to PANAME's use cases can be found in [`src/paname/use_cases`](src/paname/use_cases) and give examples of what to implement and do to run membership inference attacks.

To run those registered use-cases (target model + dataset) 

Il est également possible de lancer des cas d'usages en ligne de commande :

```
# Run CLI example
uv run python scripts/run_mia.py run-mia --use-case-name GPT2_WIKITEXT --mias Min-k-prob Z-lib Perplexity
```

## Documentation

Afin de générer la documentation Sphinx du repo, lancez les commandes suivantes:

```bash
cd docs/

#uncomment for cleaning previously generated doc
# uv run make clean 
uv run make html
```


# Présentation de PANAME

## Contexte

**Selon [l'avis 28/2024 du 17/12/2024 du CEPD](https://www.edpb.europa.eu/our-work-tools/our-documents/opinion-board-art-64/opinion-282024-certain-data-protection-aspects_en) et [les fiches pratiques de la CNIL](https://www.cnil.fr/fr/ia-analyser-le-statut-dun-modele-dia-au-regard-du-rgpd) :**

*   Les modèles d’IA entraînés sur des données à caractère personnel ne peuvent pas, dans tous les cas, être considérés comme anonymes.
*   Dans la plupart des cas, une évaluation doit être menée si le responsable du traitement souhaite conclure au caractère anonyme de son modèle.
*   En pratique, cette évaluation doit s’appuyer sur les moyens raisonnablement susceptibles d’être utilisés pour réidentifier les données personnelles, ce qui peut inclure des techniques d’extraction telles que :
    *   les attaques par inférence d’appartenance (*Membership Inference Attacks*) ;
    *   les attaques par inférence d’attributs (*Attribute Inference Attacks*) ;
    *   les attaques par reconstruction (*Reconstruction Attacks*).
*   Le niveau de tests à envisager peut dépendre du contexte de développement et de déploiement du modèle d’IA.



## Description

Paname vise à faciliter l'évaluation de la conformité des modèles d'IA au RGPD, en agrégeant et en standardisant la mise en œuvre des techniques d'extraction pour évaluer la mémorisation de données personnelles.

À cette fin, la bibliothèque est conçue pour :
- définir et implémenter des abstractions visant à factoriser l'implémentation des différentes techniques d'extraction ;
- faciliter l'exécution de techniques d'extraction sur des modèles d'IA en production à moindre coût ;
- permettre la contribution et la standardisation de nouvelles techniques d'extraction provenant de la communauté académique.

En pratique, les techniques d'extraction sont segmentées en 3 types : 
- **Attaques par inférence d'appartenance (*Membership Inference Attacks - MIA*)** : deviner si un échantillon était présent dans les données d'entraînement (classification binaire).
- **Attaques par inférence d'attributs (*Attribute Inference Attacks - AIA*)** : inférer des informations sur une colonne de données potentiellement sensibles.
- **Attaques par reconstruction (*Reconstruction Attacks - RA*)** : reconstruire des échantillons d'entraînement. 

Ces techniques d'extraction nécessitent plus ou moins de connaissances préalables (*priors*) et d'accès aux données d'entraînement ainsi qu'au modèle d'IA, ce que l'on appelle le **Modèle de Menace** (*Threat Model*).
La performance des techniques d'extraction peut varier en fonction du Modèle de Menace, ce qui peut aider à orienter les mécanismes d'atténuation (*mitigation*) dans les systèmes d'IA.



## Introduction théorique

Une note d'introduction à la théorie des tests d'extraction est disponible à [ce lien](theory/Introduction.md).

## Comment reporter un Bug ?

Pour reporter un Bug d'installation ou d'utilisation, vous pouvez créer un ticket directement à travers le repo Gitlab principal (public à tous les testeurs) ou sur votre bifurcation (fork) locales (visible par vous et les administrateurs systèmes du PEReN).


## Comment contribuer ?

1. Créer une bifurcation (fork) à l'aide du bouton "Créer une birfucation" de l'interface Gitlab
2. S'assurer que le fork local est à jour par rapport au repo principal 

```bash
git remote add upstream-paname url #TODO update url
git fetch upstream-paname
git merge upstream/main
```
3. Pousser vos changements sur votre bifurcation locale
4. Depuis l'interface Gitlab de votre bifurcation, ouvrez une requête de fusion vers le repo PANAME principal

## Retours de la phase de tests

- Les retours finaux sont à envoyer à l'aide du [formulaire de retours](others/formulaire_retours_tests.odt) avant le 15 Juin 2026
- L'envoi aura lieu à travers la plateforme sécurisée d'échange de la CNIL. Un lien de transfert vous sera envoyé au début du mois de Juin 2026.
- Un évènement de restitution aura lieu en visio le 29 Juin de 14h à 16h
- Si vous souhaitez y présenter vos retours, merci de nous transmettre, en même temps que votre formulaire de retours, une présentation d'environ 5  transparents / 10 minutes.

## Licence

Ce projet est sous licence LicenseRef-PanameLicense. Une copie intégrale du texte
de la licence se trouve dans le fichier [`/LICENSES/LICENCE_PHASE_DE_TEST.pdf`](/LICENSES/LICENCE_PHASE_DE_TEST.pdf).

## PANAME Consortium

PANAME est un projet conjoint de l'ANSSI, la CNIL, INRIA (Projet iPoP) et du PEReN.
