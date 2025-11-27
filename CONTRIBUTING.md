# Guide de contribution

## Issues

### Création

Pour créer une issue, utiliser un template parmi les templates existant:
* Bug
* Feature

### Assignation des issues

Un membre du PEReN assigne les issues aux contributeurs intéressés.

## Merge requests

Chaque contribution doit se faire via une merge request. Une merge request est systématiquement associée à une issue. Pour créer une merge request, utiliser un template existant, et s'assurer que les divers points mentionnés dans le template sont satisfaits.

Pour qu'une merge request soit acceptée, elle doit nécessairement passer tous les tests d'intégration continue (voir la section plus bas sur la qualité de code).

## Gestion des dépendances

[`poetry`](https://python-poetry.org/) est utilisée pour la gestion de dépendances. Pour installer le projet et ses dépendances dans un environnement virtuel dédié:

```bash
poetry install
```

## Qualité de code

### Linting

Les outils `black` et `isort` sont utilisés pour le formatting du code. `flake8` et `pylint`, ainsi que `pyright` sont utilisé pour de l'analyse de code complémentaire. Le code est testé avec les linters (ainsi qu'avec `pytest`, voir infra) dans le pipeline d'intégration continue associé au projet, et une *merge request* n'est admissible que lorsque tous les tests passent.

### `pre-commit`

`pre-commit` permet de mettre en place des *hooks* pour tester le code au moment d'un *commit* ou d'un *push*. Pour initialiser ces hooks, une fois l'utilitaire [installé](https://pre-commit.com/#install):

```bash
poetry run pre-commit install
```

### Test unitaires

La librairie `pytest` est utilisée pour les tests unitaires. Le code contribué à la librairie doit être systématiquement testé.
