# Guide de contribution

Cette page constitue un guide à destination des contributeurs à la librairie Paname.

## Issues

### Création

Pour créer une issue, utiliser un template parmi les templates existant:
* Bug
* Feature

### Assignation des issues

Un membre du PEReN assigne les issues aux contributeurs intéressés.

## Merge requests

Chaque contribution doit se faire via une merge request. Une merge request est systématiquement associée à une issue. La branche correspondante doit avoir pour nom `<issue_number>-<branch_name>` (où `<branch_name>` constitue un résumé simplifié du contenu de la branche).

<details>
  <summary>Création d'une branche</summary>
Pour créer une branche à partir de la branche `origin/main`, utilisez par exemple les commandes

```bash
git fetch origin
git checkout -b <issue_number>-<branch_name> origin/main
```
</details>

Pour créer une merge request, utiliser un template existant, et s'assurer que les divers points mentionnés dans le template sont satisfaits.

<details>
  <summary>Conflits de fusion</summary>
Si il existe des conflits entre des modifications apportées dans votre branche et dans la branche `origin/main`, il faudra les résoudre avant de pouvoir effectuer la fusion. Des éléments sur la manière de résoudre des tels conflits sont données dans [la documentation de Github par exemple](https://docs.github.com/fr/pull-requests/collaborating-with-pull-requests/addressing-merge-conflicts/). Un workflow possible est le suivant:

```bash
# Ensure main us up to date
git checkout main
git pull

# Merge on main & solve potential conflicts
git checkout -b <issue_number>-<branch_name>
git merge main

# Open MR on Gitlab
```
</details>

### Revue de code

Une fois que les changements associés à la merge request sont jugés satisfaisants, il est possible de demander une revue de code en choisissant un **Relecteur** sur l'interface de merge request. Si vos changements sont toujours en construction, mais que vous voulez donner de la visibilité sur votre travail ou avoir des retours en avance, vous pouvez éditer la merge request et cliquer sur le bouton **Marquer comme brouillon**.

Pour qu'une merge request soit acceptée, elle doit passer tous les tests d'intégration continue (voir la section plus bas sur la qualité de code), mais plus généralement le code implémenté doit fonctionner au-delà des tests unitaires. 

La revue de code permet de s'assurer que le code écrit fonctionne correctement, qu'il soit compréhensible par un tiers et qu'il respecte les standards de code de la librairie. A l'issue d'une revue de code, le relecteur peut demander des modifications dans le code. Une fois les modifications apportées, le contributeur doit réassigner le même relecteur une seconde fois.

## Gestion des dépendances

[`poetry`](https://python-poetry.org/) est utilisée pour la gestion de dépendances. Pour installer le projet et ses dépendances dans un environnement virtuel dédié:

```bash
poetry install
```

## Qualité de code

### Ecriture de *commits*

Les commits poussés sur le branche principale du projet doivent être accompagnés de messages aussi précis que possible. Idéalement chaque commit devrait 

**Exemple type d'un bon message de commit:**

```
Objet de la modification

Description sur plusieurs lignes des modifications
effectuées.

Il est possible de faire plusieurs paragraphes pour
détailler au mieux les motivations et raisonnements.

Fix #1 (mentionner les éventuels tickets associés pour le suivi)
```

### Linting

Les outils `black` et `isort` sont utilisés pour le formatting du code. `flake8` et `pylint`, ainsi que `pyright` sont utilisé pour de l'analyse de code complémentaire. Le code est testé avec les linters (ainsi qu'avec `pytest`, voir infra) dans le pipeline d'intégration continue associé au projet, et une *merge request* n'est admissible que lorsque tous les tests passent.

### Test unitaires

La librairie `pytest` est utilisée pour les tests unitaires. Le code contribué à la librairie doit être systématiquement testé, par exemple à l'aide de la commande

```bash
poetry run pytest tests/
```

### `pre-commit`

`pre-commit` permet de mettre en place des *hooks* pour tester le code au moment d'un *commit* ou d'un *push*. Les pre-commits hooks permettent d'effectuer les mêmes tests que ceux effectués dans le pipeline d'intégration continue. Pour initialiser ces hooks, une fois l'utilitaire [installé](https://pre-commit.com/#install):

```bash
poetry run pre-commit install
```

