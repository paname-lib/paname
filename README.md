<!--
# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense
-->

# Tests Jean Zay

## Préparation du conteneur Singularity

Le conteneur Singularity contenant la lib et ses dépendances est accessible dans le stockage partagé du groupe ```$ALL_CCFRWORK```. Pour pouvoir lancer des jobs vous devez le copier dans l'espace d'exécution autorisé ([voir docs](http://www.idris.fr/docs/jean-zay/environnement/conteneurs)):

```bash
idrcontmgr cp $ALL_CCFRWORK/paname.sif
```

## Lancement d'un job

Un exemple minimal est disponible dans ```examples/jean-zay```. Après l'avoir upload sur Jean Zay vous pouvez l'exécuter via:

```bash
cd jean-zay #le dossier que vous avez upload via scp ou rsync
sbatch run.slurm
```
## Construction du conteneur

La librairie est actuellement directement build dans le conteneur Singularity lors de sa construction. Pour construire un conteneur avec une version plus récente de Paname vous devez [installer Singularity](https://docs.sylabs.io/guides/3.0/user-guide/installation.html) sur votre machine puis:

```bash
cd paname #dossier racine de la lib
sudo singularity build paname.sif paname.def
```

Si vous avez une erreur de type ```No space left on device```, il est probable que singularity surcharge ```/tmp```. Vous pouvez rediriger le cache et les fichiers temporaires de Singularity (par exemple dans des dossiers dédiés directement dans ```$HOME```): 

```bash
mkdir -p ~/singularity_tmp ~/singularity_cache
sudo env SINGULARITY_CACHEDIR=$HOME/singularity_cache singularity build --tmpdir $HOME/singularity_tmp paname.sif paname.def
```

# Prise en main 

## Installation

```bash
# Clone repository and navigate to project
git clone https://code.peren.gouv.fr/peren/2025-paname/paname-tests-industriels/paname.git
cd paname
```

Comme Paname a recourt à des bibliothèques ayant des implémentations spécifiques selon le _hardware_ (`torch`, `onnx-runtime`), il est **nécessaire** d'installer avec le group adapté à sa configuration 
via `uv` (v0.9.11):
- `uv sync --group cpu`
- `uv sync --group mac` sur macOS
- `uv sync --group cu126` si CUDA 12
- `uv sync --group cu130` si CUDA 13

Pour installer les dépendances pour contribuer ajouter : `--dev --group reporting --group docs`

### Cas particulier pour les attaques de diffusion

Pour travailler avec les cas d'utilisation de diffusion, vous devrez synchroniser et exécuter les tests à l'aide de l'option `--extra diffusion` en complément d'un groupe :

```bash
uv sync --group <cpu | mac | cu126 | cu130> --extra diffusion
``` 

### Cas particulier des moteurs d'inférence de LLM
Il y a 4 implémentations pour l'inférence de LLM dans PANAME :
- `transformers` (repose sur `torch`) qui est installée par défaut 
- avec des API "OpenAI compatibles", aussi installé par défaut
- des modèles au format GGUF via llama.cpp : il faut installer manuellement avec `--extra gguf-llm` (pour installer une version GPU compatible de llama.cpp, il faut le _build flag_ `CMAKE_ARGS="-DGGML_CUDA=ON"`)
- des modèles instanciés via vLLM en "offline inference" (non en API, ⚠️ **indisponible** pour MacOS et pour CPU) : là aussi il faut installer avec `--extra vllm-llm`

## Vérifier l'installation
```bash
uv run pytest # exécute la plupart des tests ; adapté aux configurations CPU (attention pas de tests de notebooks)

uv run pytest --run-all # exécute tous les tests, ce qui n'est possible qu'avec CUDA en raison des dépendances

uv run pytest -k "not huggingface" # exécute uniquement les tests qui ne font pas recours à huggingface
```

## Examples d'utilisation

### Notebooks (`examples/notebooks`)

Des notebooks de prise en main de la librairie sont disponible dans le dossier `/examples/notebooks`.
Il faut installer la bibliothèque avec l'option `--group reporting` pour lancer `jupyter`.

L’objectif de ces notebooks est de donner aux développeurs une première idée de ce qu’il est possible de faire avec **PANAME**. Ils consistent en des tutoriels progressifs pour bien maîtriser la bibliothèque et ses abstractions.

Pour l’instant, trois notebooks expliquent le processus de construction de cas d’usage et d’adaptateurs Paname :
- [`examples/cookbook/quickstart/1.mias_clm.ipynb`](examples/cookbook/quickstart/1.mias_clm.ipynb) : exécute une MIA basée sur le score faw sur un LLM. Dans ce cas simple, la MIA est réalisée via une vérification de surapprentissage grâce à la perplexité (une perplexité plus élevée = moins susceptible d’appartenir à l’ensemble d’entraînement). Il existe aussi [`examples/cookbook/quickstart/1b.mias_clm_api.ipynb`](examples/cookbook/quickstart/1b.mias_clm_api.ipynb), qui est le même notebook mais accédant au modèle de langage via une API et [`examples/cookbook/quickstart/1c.mias_clm_gguf.ipynb`](examples/cookbook/quickstart/1c.mias_clm_gguf.ipynb)
- [`examples/cookbook/quickstart/2.mia_torchclassifier_w_shadow_models.ipynb`](examples/cookbook/quickstart/2.mia_torchclassifier_w_shadow_models.ipynb) : exécute une attaque par modèle fantôme sur un classificateur d’images basé sur torch.

---

### Cas d’usage enregistrés

Une autre approche des cas d’usage de PANAME se trouve dans [`src/paname/use_cases`](src/paname/use_cases) et propose des exemples de ce qu’il faut implémenter et faire pour exécuter des attaques par inférence d’appartenance.

Pour exécuter ces cas d’usage pré-enregistrés (modèle cible + jeu de données) lancer la ligne de commande suivante après avoir installé Paname avec l'option `--group reporting` :

```
# Run CLI example
uv run paname run-mia --use-case-name GPT2_WIKITEXT --mias Min-k-prob Z-lib Perplexity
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
git remote add upstream-paname https://code.peren.gouv.fr/peren/2025-paname/paname-tests-industriels/paname
git fetch upstream-paname
git merge upstream-paname/main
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
de la licence se trouve dans le fichier [LicenseRef-PanameLicense.pdf](LICENSES/LicenseRef-PanameLicense.pdf).

## PANAME Consortium

PANAME est un projet conjoint de l'ANSSI, la CNIL, INRIA (Projet iPoP) et du PEReN.
