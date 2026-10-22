<!--
# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense
-->

# Prise en main 

## Jean-Zay

Les instructions pour les tests Jean-Zay sont [ici](examples/jean-zay/README.md) 

## Installation

```bash
# Clone repository and navigate to project
git clone https://code.peren.gouv.fr/peren/2025-paname/paname.git
cd paname
```

Comme Paname a recours à des bibliothèques ayant des implémentations spécifiques selon le _hardware_ (`torch`, `onnx-runtime`), il est **nécessaire** d'installer avec le groupe adapté à sa configuration 
via `uv` (v0.13.4) :
- `uv sync --group cpu`
- `uv sync --group mac` sur macOS
- `uv sync --group cu126` si CUDA 12
- `uv sync --group cu130` si CUDA 13

Pour installer les dépendances nécessaires pour contribuer, ajouter : `--dev --group reporting --group docs`

### Cas particulier pour les attaques de diffusion

Pour travailler avec les cas d'utilisation de diffusion, vous devrez synchroniser et exécuter les tests à l'aide de l'option `--extra diffusion` en complément d'un groupe :

```bash
uv sync --group <cpu | mac | cu126 | cu130> --extra diffusion
``` 

### Cas particulier des moteurs d'inférence de LLM
Il y a 4 implémentations pour l'inférence de LLM dans PANAME :
- `transformers` (repose sur `torch`), installée par défaut ;
- des API « compatibles OpenAI », également installées par défaut ;
- des modèles au format GGUF via llama.cpp : il faut installer manuellement avec `--extra gguf-llm` (pour installer une version de llama.cpp compatible GPU, il faut le _build flag_ `CMAKE_ARGS="-DGGML_CUDA=ON"`) ;
- des modèles instanciés via vLLM en « offline inference » (non en API, ⚠️ **indisponible** sur macOS et sur CPU) : là aussi il faut installer avec `--extra vllm-llm`.

### Environnement Docker

Pour reproduire l'environnement de développement (PEReN & CI) nous fournissons un Dockerfile : python 3.11, uv 0.13.4.

```bash
# décommentez la ligne suivante pour utiliser podman au lieu de docker
# https://docs.podman.io/en/latest/#what-is-podman
# alias docker=podman
docker build -t paname .
# utilisez l'image que vous venez de construire
docker container run -it --rm paname:latest
# puis, à l'intérieur du conteneur, installez les dépendances :
# uv sync --group cpu --dev --group reporting --group docs
```

## Vérifier l'installation
```bash
uv run poe test       # exécute la plupart des tests ; adapté aux configurations CPU (attention pas de tests de notebooks)

uv run poe test-all   # exécute tous les tests, ce qui n'est possible qu'avec CUDA en raison des dépendances

uv run poe test-fast  # exécute uniquement les tests qui ne font pas appel à Hugging Face
```

Ces commandes sont des tâches [poethepoet](https://poethepoet.natn.io/) définies dans `pyproject.toml` ; `uv run poe` les liste toutes (voir aussi [`CONTRIBUTING.md`](CONTRIBUTING.md)).

## Exemples d'utilisation

### Notebooks (`examples/cookbook/quickstart/`)

Des notebooks de prise en main de la bibliothèque sont disponibles dans le dossier `examples/cookbook/quickstart/`.
Il faut installer la bibliothèque avec l'option `--group reporting` pour lancer `jupyter`.

L’objectif de ces notebooks est de donner aux développeurs une première idée de ce qu’il est possible de faire avec **PANAME**. Ils consistent en des tutoriels progressifs pour bien maîtriser la bibliothèque et ses abstractions.

Les notebooks suivants expliquent le processus de construction de cas d’usage et d’adaptateurs Paname :
- [`1.mias_clm.ipynb`](examples/cookbook/quickstart/1.mias_clm.ipynb) : exécute une MIA simple sur un LLM. Dans ce cas, la MIA est réalisée via une vérification de surapprentissage grâce à la perplexité (une perplexité plus élevée = moins susceptible d’appartenir à l’ensemble d’entraînement). Deux variantes existent :
  - [`1b.mias_clm_api.ipynb`](examples/cookbook/quickstart/1b.mias_clm_api.ipynb) : le même notebook, en accédant au modèle de langage via une API ;
  - [`1c.mias_clm_gguf.ipynb`](examples/cookbook/quickstart/1c.mias_clm_gguf.ipynb) : le même notebook, avec un modèle au format GGUF via llama.cpp (nécessite `--extra gguf-llm`).
- [`2.mia_torchclassifier_w_shadow_models.ipynb`](examples/cookbook/quickstart/2.mia_torchclassifier_w_shadow_models.ipynb) : exécute une attaque par modèles fantômes sur un classifieur d’images basé sur torch.

---

### Cas d’usage enregistrés

Le dossier [`use_cases/`](use_cases/) (à la racine du dépôt) propose une autre approche : des exemples de ce qu’il faut implémenter pour exécuter des attaques par inférence d’appartenance sur un couple modèle cible + jeu de données.

Pour exécuter ces cas d’usage pré-enregistrés, lancer la ligne de commande suivante après avoir installé Paname avec l'option `--group reporting` :

```
# Run CLI example
uv run paname run-mia --use-case-name GPT2_WIKITEXT --mias Min-k-prob Z-lib Perplexity
```

## Documentation

Afin de générer la documentation Sphinx du dépôt (nécessite `--group docs`), lancez :

```bash
uv run poe docs
# pour nettoyer la documentation générée précédemment : cd docs/ && uv run make clean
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
- **Attaques par inférence d'attributs (*Attribute Inference Attacks - AIA*)** : inférer des informations sur une colonne de données potentiellement sensibles (*pas encore implémentées*).
- **Attaques par reconstruction (*Reconstruction Attacks - RA*)** : reconstruire des échantillons d'entraînement. 

Ces techniques d'extraction nécessitent plus ou moins de connaissances préalables (*priors*) et d'accès aux données d'entraînement ainsi qu'au modèle d'IA, ce que l'on appelle le **Modèle de Menace** (*Threat Model*).
La performance des techniques d'extraction peut varier en fonction du Modèle de Menace, ce qui peut aider à orienter les mécanismes d'atténuation (*mitigation*) dans les systèmes d'IA.


## Introduction théorique

Une note d'introduction à la théorie des tests d'extraction est disponible à [ce lien](theory/Introduction.md).


## Licence

Ce projet est sous licence LicenseRef-PanameLicense. Une copie intégrale du texte
de la licence se trouve dans le fichier [LicenseRef-PanameLicense.pdf](LICENSES/LicenseRef-PanameLicense.pdf).

## PANAME Consortium

PANAME est un projet conjoint de l'ANSSI, la CNIL, INRIA (Projet iPoP) et du PEReN.