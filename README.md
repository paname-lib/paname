<!--
# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
# SPDX-FileCopyrightText: 2025 Commission nationale de l'informatique et des libertés <>
# SPDX-FileCopyrightText: 2025 Agence nationale de la sécurité des systèmes d'information <>
# SPDX-FileCopyrightText: 2025 Institut national de recherche en sciences et technologies du numérique <>
#
# SPDX-License-Identifier: 
-->

# paname



## Description
Run inference attacks on ML models

## Installation

**TODO[squelette]: Relire et compléter les étapes d'installation.**

```bash
# Récupération du code avec Git
git clone ${GITLAB_URL}
cd paname



# Installation des dépendances et du projet via poetry
# (poetry se chargera également de créer un environnement virtuel pour vous,
#  par défaut il sera dans le cache de poetry mais vous pouvez forcer poetry
#  à l'installer à la racine du dossier avec `POETRY_VIRTUALENVS_IN_PROJECT=1`)
poetry install
```


## Utilisation


## Ressources 

- Up to date MIA paper list : https://github.com/HongshengHu/membership-inference-machine-learning-literature



## Contribution


Avant de contribuer au dépôt, il est nécessaire d'initialiser les _hooks_ de _pre-commit_ :

```bash
poetry run pre-commit install
```



<!--
***** TODO[squelette] ****
Décommenter les lignes suivantes et supprimer ce bloc si vous utilisez la publication
automatique via les jobs `package-publish-project` ou `package-publish-central`
du `.gitlab-ci.yml`.
Le job package-publish-central nécessite que la variable `CENTRAL_REGISTRY_ID`
soit configurée avec l'ID du dépôt central (52).
Cette variable est déjà configurée pour tous les projets au sein du groupe PEReN.
**************************

## Déploiement

La bibliothèque est automatiquement publiée dans les dépôts de paquets lors de la publication d'un tag de version.
Pour être reconnu le tag doit impérativement commencer par le caractère `v`,
puis être un numéro de version valide, par exemple `v1.2.4`.
Le dépôt doit également comporter un fichier `CHANGELOG.md`,
possédant une section formatée comme suit `## v<version> (<date du commit tagué[YYYY-MM-DD]>)`,
et décrivant les changements associés à la nouvelle version.  
Exemple:
```markdown
## v1.2.4 (2024-08-31)
### Features
- PDFs support
### Bug fixes
- Fix a memory leak
```
-->

## Licence

Ce projet est sous licence MIT. Une copie intégrale du texte
de la licence se trouve dans le fichier [`LICENSES/MIT.txt`](LICENSES/MIT.txt).
