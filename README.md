<!--
# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT
-->

# paname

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

These inference attacks require more or less priors and access on training data and the ai model, denoted as the **Threat Model**.
Performance of extraction techniques may vary depending on the Threat Model, which may help oriente defense mechanisms in ai systems.



## Installation

```bash
# Clone repository and navigate to project
git clone [${GITLAB_URL}](https://code.peren.gouv.fr/peren/2025-paname/paname.git)
cd paname

# Dependency installation via Poetry
python -m venv .venv
poetry install
```

## Use

See scripts/ for examples : 
- [scripts/get_loss_huggingface_clm.py](scripts/get_loss_huggingface_clm.py) : Huggingface CLM model
- [scripts/get_loss_huggingface_mlm.py](scripts/get_loss_huggingface_mlm.py) : Huggingface MLM model
- [scripts/get_loss_scikitlearn_regressor.py](scripts/get_loss_scikitlearn_regressor.py) : Scikit-learn Regression
- [scripts/get_loss_torch_image_classifier.py](scripts/get_loss_torch_image_classifier.py) : Torch image classification


## Contributing

- Make sure pre-commit hooks are installed `poetry run pre-commit install`
- Build branch linked to issue <issue_number>-<branch_name> and add contribution
- Merge on main and solve potential conflicts
- Open MR and assign reviewer

More information in [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Licence

Ce projet est sous licence MIT. Une copie intégrale du texte
de la licence se trouve dans le fichier [`LICENSES/MIT.txt`](LICENSES/MIT.txt).

## Funding

Paname is a joint project of ANSSI, CNIL, INRIA and PEReN.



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