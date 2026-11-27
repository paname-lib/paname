<!--
# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT
-->

<h1>PANAME : Privacy Auditing of AI Models</h1>

<p align="right"><strong><a href="README.md">🇬🇧 Read in English</a></strong></p>

<h2>Table of contents</h2>

[[_TOC_]]

# Présentation

PANAME vise à faciliter l'évaluation de la conformité des modèles d'IA au RGPD, en agrégeant et en standardisant la mise en œuvre des techniques d'extraction pour évaluer la mémorisation de données personnelles.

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

Une note d'introduction à la théorie des tests d'extraction est disponible à [ce lien](theory/Introduction.md).

## Contexte

**Selon [l'avis 28/2024 du 17/12/2024 du CEPD](https://www.edpb.europa.eu/our-work-tools/our-documents/opinion-board-art-64/opinion-282024-certain-data-protection-aspects_en) et [les fiches pratiques de la CNIL](https://www.cnil.fr/fr/ia-analyser-le-statut-dun-modele-dia-au-regard-du-rgpd) :**

*   Les modèles d’IA entraînés sur des données à caractère personnel ne peuvent pas, dans tous les cas, être considérés comme anonymes.
*   Dans la plupart des cas, une évaluation doit être menée si le responsable du traitement souhaite conclure au caractère anonyme de son modèle.
*   En pratique, cette évaluation doit s’appuyer sur les moyens raisonnablement susceptibles d’être utilisés pour réidentifier les données personnelles, ce qui peut inclure des techniques d’extraction telles que :
    *   les attaques par inférence d’appartenance (*Membership Inference Attacks*) ;
    *   les attaques par inférence d’attributs (*Attribute Inference Attacks*) ;
    *   les attaques par reconstruction (*Reconstruction Attacks*).
*   Le niveau de tests à envisager peut dépendre du contexte de développement et de déploiement du modèle d’IA.

# Installation

Cloner le dépôt et accéder au projet :

```bash
git clone https://code.peren.gouv.fr/peren/2025-paname/paname.git
cd paname
```

Pour installer les dépendances du projet avec le gestionnaire de paquets et de projets `uv` (v0.13.4) :

```bash
uv sync
```

Pour installer les dépendances nécessaires pour contribuer (analyse syntaxique, génération de la documentation, etc.), ajouter : `--dev --group docs`

## Cas particulier pour les modèles ONNX

Pour exécuter les cas d'utilisation reposant sur ONNX, installez l'extra approprié :
- `uv sync --extra onnx-cpu` (pour l'inférence CPU)
- `uv sync --extra onnx-gpu` (pour l'inférence GPU avec CUDA, ⚠️ **indisponible** sur macOS)

## Cas particulier pour les attaques de diffusion

Pour travailler avec les cas d'utilisation de diffusion, vous devrez synchroniser et exécuter les tests à l'aide de l'option `--extra diffusion` :

```bash
uv sync --extra diffusion
```

## Cas particulier des moteurs d'inférence de LLM

Il y a 4 implémentations pour l'inférence de LLM dans PANAME :

- `transformers` (repose sur `torch`), installée par défaut ;
- des API « compatibles OpenAI », également installées par défaut ;
- des modèles au format GGUF via llama.cpp : il faut installer manuellement avec `--extra gguf-llm` (pour installer une version de llama.cpp compatible GPU, il faut le _build flag_ `CMAKE_ARGS="-DGGML_CUDA=ON"`) ;
- des modèles instanciés via vLLM en « offline inference » (non en API, ⚠️ **indisponible** sur macOS et sur CPU) : là aussi il faut installer avec `--extra vllm-llm`.

## Environnement de développement avec un conteneur

Pour reproduire l'environnement de développement (CI & PEReN) nous fournissons un Dockerfile avec Python 3.11, uv 0.13.4. Au lieu de Docker vous pouvez utiliser [Podman](https://docs.podman.io/en/latest/#what-is-podman) en ajoutant au préalable `alias docker=podman` :

```bash
docker build -t paname .
docker container run -it --rm paname:latest  # utilisez l'image que vous venez de construire
```

Puis, à l'intérieur du conteneur, installez les dépendances :

```bash
uv sync --dev --group docs
```

## Documentation

Afin de générer la documentation Sphinx du dépôt (nécessite `--group docs`), lancez :

```bash
uv run poe docs
```

Pour nettoyer la documentation générée précédemment : 

```bash
cd docs/ && uv run make clean
```

# Tests

Pour vérifier l'installation, exécutez :

```bash
uv run poe test-fast  # exécute les tests qui ne font pas appel à Hugging Face ; adapté aux configurations CPU
uv run poe test-all    # exécute tous les tests, ce qui n'est possible qu'avec CUDA en raison des dépendances
```

> Certains tests utilisent `pytest.importorskip` et seront automatiquement ignorés si les dépendances optionnelles correspondantes (extras) ne sont pas installées. Pour activer ces tests, installez l'extra approprié comme décrit dans la section [Installation](#installation) (ex: `--extra diffusion`, `--extra gguf-llm`, etc.).

Ces commandes sont des tâches [poethepoet](https://poethepoet.natn.io/) définies dans `pyproject.toml` ; `uv run poe` les liste toutes (voir aussi [`CONTRIBUTING.md`](CONTRIBUTING.md)).

> [!important]
> Les instructions pour les test sur le supercalculateur Jean Zay sont [ici](examples/jean-zay/README.md) 


# Exemples d'utilisation

## Notebooks 

Des notebooks de prise en main de la bibliothèque sont disponibles dans le dossier `examples/cookbook/`.

L’objectif de ces notebooks est de donner aux développeurs une première idée de ce qu’il est possible de faire avec **PANAME**. Ils consistent en des tutoriels progressifs pour bien maîtriser la bibliothèque et ses abstractions.

Les notebooks suivants expliquent comment construire des cas d’usage, des adaptateurs (wrappers) et lancer des extractions avec PANAME :
- [`1.mia_getting_started.ipynb`](examples/cookbook/1.mia_getting_started.ipynb) : prise en main des MIA : chargement de données, entraînement de modèles et lancement d’un audit d’inférence d’appartenance de base.
- [`2.mia_CLM_w_precomputed_workflow.ipynb`](examples/cookbook/2.mia_CLM_w_precomputed_workflow.ipynb) : exécute des MIA sur un modèle GPT-2 surentraîné en utilisant un signal de référence pré-calculé.
- [`2bis.mia_w_various_CLM_wrappers.ipynb`](examples/cookbook/2bis.mia_w_various_CLM_wrappers.ipynb) : applique la même MIA sur un LLM servi via différents back-ends — un modèle Hugging Face, une API compatible OpenAI via vLLM, un modèle GGUF via llama.cpp et vLLM hors-ligne — en montrant que seul le wrapper change alors que le reste du pipeline reste identique.
- [`3.mia_torchclassifier_w_shadow_models.ipynb`](examples/cookbook/3.mia_torchclassifier_w_shadow_models.ipynb) : exécute une attaque par modèles fantômes (shadow models) sur un classifieur d’images basé sur torch.
- [`4.mia_w_custom_wrapper.ipynb`](examples/cookbook/4.mia_w_custom_wrapper.ipynb) : montre comment construire un wrapper personnalisé pour connecter les signaux d’un modèle aux attaques compatibles.
- [`5.mia_evaluation_dataset_best_practices.ipynb`](examples/cookbook/5.mia_evaluation_dataset_best_practices.ipynb) : bonnes pratiques pour construire un jeu de données d’évaluation MIA (régimes d’évaluation, biais, …).
- [`6.mia_w_label_only_hopskip.ipynb`](examples/cookbook/6.mia_w_label_only_hopskip.ipynb) : inférence d’appartenance *label-only* avec l’attaque HopSkipJump.
- [`7.reconstruction_diffusion_carlini2023.ipynb`](examples/cookbook/7.reconstruction_diffusion_carlini2023.ipynb) : extrait des images d'entraînement d'un modèle de diffusion texte-vers-image (technique de Carlini et al., 2023) en générant de nombreux candidats par prompt puis en filtrant ceux qui forment des groupes de quasi-doublons ; les reconstructions sont évaluées contre les images mémorisées (nécessite `--extra diffusion`).
- [`8.discoverable_extraction.ipynb`](examples/cookbook/8.discoverable_extraction.ipynb) : génère les courbes d’extraction découvrable `(n, p)` pour un modèle Hugging Face local.
Quelques scripts et notebooks supplémentaires non listés ci-dessus se trouvent dans [`examples/others/`](examples/others/). Ils ne font pas partie de la série de didacticiels numérotés.

## Cas d'usage enregistrés

Le dossier [`paname_use_cases`](paname_use_cases/) propose des exemples de ce qu’il faut implémenter pour exécuter des attaques par inférence d’appartenance sur un couple modèle cible et jeu de données, au format `PanameUseCase` défini dans le script `src/paname/use_case.py`.

> [!warning]
> ⚠️ Les modèles et jeux de données référencés par les cas d'usage de `paname_use_cases` ne sont pas redistribués avec PANAME ; ils sont téléchargés depuis leurs sources d'origine à l'exécution. Ils restent soumis à leurs propres conditions de licence, détenues par leurs ayants droit respectifs, qui priment sur la licence MIT du dépôt. Vérifiez leur licence d'origine avant toute utilisation.

Pour exécuter l'attaque MIA `Loss` sur le cas d'usage pré-enregistré `SKLEARN_CLASSIFIER_SYNTHETIC`, exécutez :

```bash
uv run paname mia run --use-case-name SKLEARN_CLASSIFIER_SYNTHETIC --mias Loss
```

Vous pouvez personnaliser les paramètres constructeurs des techniques extraites au travers
d’une clause `--configs.<groupe>.*` (voir `uv run paname <technique> run --help`) :

```bash
uv run paname mia run --use-case-name GPT2_WIKITEXT --mias Min-k-prob RMIA \
    --configs.min-k-prob.k 5 --configs.rmia.z-sample-fraction 0.5
```

> [!note]
> Une MIA peut nécessiter plus que le dataset d'audit et le modèle cible. Par exemple un dataset de calibration, ou des modèles proxy supplémentaires. La compatibilité MIA-PanameUseCase est pour l'instant laissée à la charge de l'utilisateur.

> [!note]
> La CLI est organisée par technique d'extraction — `mia`, `discoverable-extraction` et
> `reconstruction` — chacune disposant de sous-commandes `list`, `run` et `use-cases`.
> Utilisez `uv run paname --help` pour les découvrir (les anciennes commandes
> `run-mia` / `list-mias` / `list-use-cases` restent disponibles).

# Consortium

PANAME est un projet conjoint de l'ANSSI, la CNIL, l'INRIA et du PEReN.

# Licence

Ce projet est sous licence MIT. Une copie intégrale du texte
de la licence se trouve dans le fichier [MIT.txt](LICENSES/MIT.txt).

## Logging

La CLI écrit les diagnostics sur `stderr` au niveau `INFO`. Utilisez `--log-level DEBUG` pour
plus de détails et `--log-file output/audit.log` pour également enregistrer les traces. Les
utilisateurs de la bibliothèque contrôlent leur propre _logging_ ; les imports ne créent
plus de fichiers de log. Voir [la configuration et la migration de la journalisation](docs/source/logging.rst)
pour les scripts, les notebooks et le paramètre existant `LOGGING_CONF_STR`.
