<!--
# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT
-->

<p align="center">
  <img
    src="assets/logo/Paname_dark.svg#gh-dark-mode-only"
    alt="PANAME Logo"
    width="600"
  />
  <img
    src="assets/logo/Paname_rvb.svg#gh-light-mode-only"
    alt="PANAME Logo"
    width="600"
  />
</p>

<h1 align="center">PANAME : Privacy Auditing of AI Models</h1>
<p align="center">
    <a href="https://github.com/paname-lib/paname/actions/workflows/documentation.yml"><img src="https://github.com/paname-lib/paname/actions/workflows/documentation.yml/badge.svg"></a>
    <a href="https://github.com/paname-lib/paname/actions/workflows/ci.yml"><img src="https://github.com/paname-lib/paname/actions/workflows/ci.yml/badge.svg"></a>
    <a href="https://github.com/paname-lib/paname/actions/workflows/linting.yml"><img src="https://github.com/paname-lib/paname/actions/workflows/linting.yml/badge.svg"></a>
    <a href="https://pypi.org/project/paname/"><img src="https://img.shields.io/pypi/v/paname.svg"></a>
</p>

<p align="right"><strong><a href="README.md">Read in English</a></strong></p>

# Présentation

PANAME vise à faciliter l'évaluation de la mémorisation des données d'entraînement des modèles d'IA, en agrégeant et en standardisant la mise en œuvre des techniques d'extraction de données. Cette standardisation aidera les chercheurs à explorer de nouvelles méthodes et à harmoniser la publication de leurs résultats. Pour les responsables de traitement, cette évaluation peut être rendue obligatoire au titre de certaines réglementations qui concernent la [protection des données personnelles comme le RGPD](https://www.edpb.europa.eu/documents/opinion-of-the-board-art-64/opinion-282024-on-certain-data-protection-aspects-relat). PANAME vise à leur permettre de mettre oeuvre certaines techniques à moindre coût.

À ces fins, la bibliothèque est conçue pour :

- définir et implémenter des abstractions visant à factoriser l'implémentation des différentes techniques d'extraction ;
- faciliter l'exécution de techniques d'extraction sur des modèles d'IA en production à moindre coût ;
- permettre la contribution et la standardisation de nouvelles techniques d'extraction provenant de la communauté académique.

En pratique, les techniques d'extraction sont segmentées en 2 types : 

- **Attaques par inférence d'appartenance (*Membership Inference Attacks - MIA*)** : deviner si un échantillon était présent dans les données d'entraînement (classification binaire).
- **Attaques par reconstruction (*Reconstruction Attacks - RA*)** : reconstruire des échantillons d'entraînement. 

> **Remarque** : Les **attaques par inférence d'attributs** (_Attribute Inference Attacks_), permettant d'inférer des informations sur une colonne de données potentiellement sensibles, ne sont pas encore implémentées dans la bibliothèque.

Ces techniques d'extraction nécessitent plus ou moins de connaissances préalables (*priors*) et d'accès aux données d'entraînement ainsi qu'au modèle d'IA, ce que l'on appelle le **Modèle de Menace** (*Threat Model*).
La performance des techniques d'extraction peut varier en fonction du Modèle de Menace, ce qui peut aider à orienter les mécanismes d'atténuation (*mitigation*) dans les systèmes d'IA.

Une note d'introduction à la théorie des tests d'extraction est disponible dans la [documentation](docs/source/theory.rst).

## Contexte

**Selon [l'avis 28/2024 du 17/12/2024 du CEPD](https://www.edpb.europa.eu/our-work-tools/our-documents/opinion-board-art-64/opinion-282024-certain-data-protection-aspects_en) et [les fiches pratiques de la CNIL](https://www.cnil.fr/fr/ia-analyser-le-statut-dun-modele-dia-au-regard-du-rgpd) :**

*   Les modèles d’IA entraînés sur des données à caractère personnel ne peuvent pas, dans tous les cas, être considérés comme anonymes.
*   Dans la plupart des cas, une évaluation doit être menée si le responsable du traitement souhaite conclure au caractère anonyme de son modèle.
*   En pratique, cette évaluation doit s’appuyer sur les moyens raisonnablement susceptibles d’être utilisés pour réidentifier les données personnelles, ce qui peut inclure des techniques d’extraction telles que :
    *   les attaques par inférence d’appartenance (*Membership Inference Attacks*) ;
    *   les attaques par inférence d’attributs (*Attribute Inference Attacks*) ;
    *   les attaques par reconstruction (*Reconstruction Attacks*).
*   Le niveau de tests à envisager peut dépendre du contexte de développement et de déploiement du modèle d’IA.

## Mention légale

PANAME est un outil d'aide à la décision technique destiné à évaluer si des modèles d'IA mémorisent des données
personnelles. Ni PANAME lui-même, ni ses cas d'usage, ni aucun résultat généré (rapports d'audit, scores, etc.)
ne constituent un avis juridique, une recommandation ou une certification de conformité au RGPD ou à toute
autre obligation légale. En particulier, aucun résultat de PANAME n'est émis ni validé par le Consortium PANAME
(ANSSI, CNIL, Inria et PEReN) ou par l'un de ses membres. PANAME est fourni « en l'état » sous licence MIT ;
l'interprétation et l'utilisation de ses résultats demeurent de la seule responsabilité de l'utilisateur.

# Installation

## Installer avec PyPI

Vous pouvez facilement installer la version la plus récente via [PyPI](https://pypi.org/project/paname/) en exécutant :

```bash
pip install paname              # base
pip install 'paname[onnx-cpu]'  # prise en charge ONNX (CPU)
pip install 'paname[onnx-gpu]'  # prise en charge ONNX (GPU)
pip install 'paname[diffusion]' # attaques de diffusion
pip install 'paname[gguf-llm]'  # prise en charge des LLM GGUF
pip install 'paname[vllm-llm]'  # prise en charge vLLM (CUDA)
```

## Installer depuis les sources

Cloner le dépôt et accéder au projet :

```bash
git clone https://github.com/paname-lib/paname.git
cd paname
```

Pour installer les dépendances du projet avec le gestionnaire de paquets et de projets `uv` (v0.13.4) :

```bash
uv sync
```

Pour installer les dépendances nécessaires pour contribuer (analyse syntaxique, génération de la documentation, etc.), ajouter : `--dev --group docs`

### Cas particulier pour les modèles ONNX

Pour exécuter les cas d'utilisation reposant sur ONNX, installez l'extra approprié :
- `uv sync --extra onnx-cpu` (pour l'inférence CPU)
- `uv sync --extra onnx-gpu` (pour l'inférence GPU avec CUDA, ⚠️ **indisponible** sur macOS)

### Cas particulier pour les attaques de diffusion

Pour travailler avec les cas d'utilisation de diffusion, vous devrez synchroniser et exécuter les tests à l'aide de l'option `--extra diffusion` :

```bash
uv sync --extra diffusion
```

### Cas particulier des moteurs d'inférence de LLM

Il y a 4 implémentations pour l'inférence de LLM dans PANAME :

- `transformers` (repose sur `torch`), installée par défaut ;
- des API « compatibles OpenAI », également installées par défaut ;
- des modèles au format GGUF via llama.cpp : il faut installer manuellement avec `--extra gguf-llm` (pour installer une version de llama.cpp compatible GPU, il faut le _build flag_ `CMAKE_ARGS="-DGGML_CUDA=ON"`) ;
- des modèles instanciés via vLLM en « offline inference » (non en API, ⚠️ **indisponible** sur macOS et sur CPU) : là aussi il faut installer avec `--extra vllm-llm`.

## Environnement de développement avec un conteneur

Un Dockerfile est fourni pour reproduire l'environnement de développement (Python 3.11, uv 0.13.4) :

```bash
docker build -t paname . # or podman
docker container run -it --rm paname:latest
```

# Documentation

La documentation est disponible à l'adresse [paname-lib.github.io/docs](https://paname-lib.github.io/docs/). Vous pouvez aussi la générer localement :

```bash
uv run poe docs # pour la version anglophone
uv run poe docs-fr # pour la version francophone
```

# Tests

La suite de tests est documentée dans [`CONTRIBUTING.md`](CONTRIBUTING.md). Pour développer depuis
une copie locale du dépôt, après avoir installé les dépendances de développement :

```bash
uv run poe test-fast  # exécute les tests qui ne font pas appel à Hugging Face ; adapté aux configurations CPU
uv run poe test-all   # exécute tous les tests, ce qui n'est possible qu'avec CUDA en raison des dépendances
```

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
paname mia run --use-case-name SKLEARN_CLASSIFIER_SYNTHETIC --mias Loss
```

Vous pouvez personnaliser les paramètres constructeurs des techniques extraites au travers
d’une clause `--configs.<groupe>.*` (voir `paname <technique> run --help`) :

```bash
paname mia run --use-case-name GPT2_WIKITEXT --mias Min-k-prob Perplexity \
    --configs.min-k-prob.k 5
```

> [!note]
> Une MIA peut nécessiter plus que le dataset d'audit et le modèle cible. Par exemple un dataset de calibration, ou des modèles proxy supplémentaires. La compatibilité MIA-PanameUseCase est pour l'instant laissée à la charge de l'utilisateur.

> [!note]
> La CLI est organisée par technique d'extraction — `mia` et `reconstruction` disposent
> chacune des sous-commandes `list`, `run` et `use-cases`, et `experimental` regroupe
> des techniques encore en évolution (par exemple `discoverable-extraction`) dont l'API
> est susceptible de changer. Utilisez `paname --help` pour les découvrir.

# Contribution

Les contributions publiques ne sont pas encore ouvertes : elles ne seront possibles qu'une fois
l'accord de licence de contributeur (*Contributor License Agreement*, CLA) finalisé — l'avancement
est suivi sur l'[issue #792](https://github.com/paname-lib/paname/issues/792).

En attendant, PANAME est développé et maintenu par le Consortium PANAME (ANSSI, CNIL, Inria et PEReN),
et rendu public via ce dépôt. Le processus de contribution est décrit dans
[`CONTRIBUTING.md`](CONTRIBUTING.md).

# Stabilité de l'API

PANAME est encore en cours de développement (*work in progress*). Notre objectif est de maintenir la stabilité des
interfaces publiques principales (`paname.*`), bien que des changements mineurs — et parfois des évolutions
d'architecture plus profondes — puissent encore survenir. Les fonctionnalités situées dans `paname.experimental`
(ainsi que les commandes CLI `paname experimental ...`) sont explicitement instables et peuvent être modifiées ou
supprimées sans préavis.

# Consortium

PANAME est un projet conjoint de l'ANSSI, la CNIL, l'Inria et du PEReN.


# Citation

Merci de citer l'article suivant si vous utilisez Paname dans un contexte scientifique :

> Couronné, R., Berkouk, N., Marion, B., Rojas Balderrama, J., Bellet, A., Boutet, A., Bordes, P., Cebere, T., Charbonnier, N., Dagréou, M., Darricau, T., Dashyan, G., Darous, R., Defréville, G., Eichler, C., Gorelick, M., Larroche, C., Magnana, L., Mania, H., Maouche, M., Brachemi Meftah, H., Pichon, C., Seimandi, T., & Serrano, L. (2026). *PANAME: An Open-Source Library for Evaluating the Privacy of AI Models*. arXiv:2612.07943. https://arxiv.org/abs/2612.07943

[Entrée bibtext](CITATION.bib):

```bib
@misc{paname_paper,
      title={PANAME: An Open-Source Library for Evaluating the Privacy of AI Models}, 
      author={Raphaël Couronné and Nicolas Berkouk and Benoît Marion and Javier Rojas Balderrama and Aurélien Bellet and Antoine Boutet and Patrick Bordes and Tudor Cebere and Nicolas Charbonnier and Mathieu Dagréou and Thomas Darricau and Gohar Dashyan and Romain Darous and Gaspard Defréville and Cédric Eichler and Micha Gorelick and Corentin Larroche and Lucas Magnana and Hugo Mania and Mohamed Maouche and Hanene Brachemi Meftah and César Pichon and Tom Seimandi and Lucas Serrano},
      year={2026},
      eprint={2612.07943},
      archivePrefix={arXiv},
      primaryClass={cs.CR},
      url={https://arxiv.org/abs/2612.07943}, 
}
```

# Remerciements

Ce travail a bénéficié d'une aide de l'État gérée par l'Agence Nationale de la Recherche au titre de France 2030 portant la référence ANR-25-APEV-0001

# Licence

Ce projet est sous licence MIT. Une copie intégrale du texte
de la licence se trouve dans le fichier [MIT.txt](LICENSES/MIT.txt).
