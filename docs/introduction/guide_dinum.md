<!--
# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT
-->

# Proposition de déroulé des tests

## Contexte

L'objectif de cette phase de tests alpha est d'identifier à un stade précoce des soucis dans l'implémentation de la librairie PANAME.
La version actuelle mise à disposition représente un MVP de la librairie, qui n'implémente que des attaques basiques d'inférence par appartenance, voir le [doc d'intro](paname/docs/introduction/Introduction.md) pour plus d'infos.

Pour rappel, PANAME vise à permettre à des entités qui développent des modèles d'IA entraînés sur des données personnelles, de vérifier si ces derniers ont mémorisés des données personnelles, en facilitant la mise en oeuvre de tests d'extraction de données d'entraînement.

Durant toute la durée du test, ne pas hésiter à nous contacter sur tchap pour toute question.

## 1. Installation

* Accéder à la forge PEReN
* Cloner le repo
* Suivre la procédure d'installation décrite dans le [README.md](paname/README.md)

Questions : 

* La documentation d'installation est-elle suffisamment claire ?
* Reporter toute difficulté ou bug d'installation

## 2. Prise en main

Afin de prendre en main la librairie, faire tourner les notebooks du dossier notebooks.

Questions : 

* La documentation des notebooks est-elle suffisamment claire ?
* Reporter toute difficulté ou erreur

## 3. Test attaques avec shadow models

L'objectif est de reproduire les expériences du [notebook shadow models](notebooks/mia_with_shadow_models.ipynb) mais sur un autre cas d'usage généré from scratch. Nous suggérons d'entraîner un ResNet18 sur CIFAR10 avec `n_epochs > 100`.

Critère de succès : avoir réussi à mettre en oeuvre des attaques avec AUC > 0.7 sur un modèle entraîné from scratch.

Questions :

* Reporter toute difficulté à comprendre comment mettre en oeuvre l'attaque
* Reporter toute difficulté à interfacer PANAME avec le modèle
* Reporter toute difficulté à mettre en oeuvre opérationnellement une attaque
* Reporter toute difficulté à obtenir une attaque suffisamment efficace (AUC > 0.7)


## 4. Tests attaques LLM finetuné

Cette phase est celle qui ressemble le plus au cas d'usage cible de la librairie. Etant donné un LLM finetuné sur un dataset $D_{train}$, on vise à évaluer la performance de la meilleure (au sens de l'AUC ou des TPR@FPR=x)  MIA possible.

A ce stade, PANAME n'intègre qu'une MIA basique pour les LLMs, qui utilise la [perplexité du modèle](https://en.wikipedia.org/wiki/Perplexity) sur une séquence comme score :  

<center>

$score_{MIA}((x_i)_1^N,\theta) := \prod_i Logit_\theta (x_i | x_{< i})^{-1/N}$

</center>

* $(x_i)$ est une séquence de tokens
* $Logit_\theta (x_i | x_{< i})$ correspond au Logit que le modèle attribue à $x_i$ étant donné le contexte $x_{<i}$

Pour mettre en oeuvre l'attaque, on pourra suivre la démarche employée dans le [notebook perplexité](notebooks/mia_perplexity.ipynb).

Critères de succès : 

* Réussir à mettre en oeuvre l'attaque
* Obtenir une attaque avec une AUC > 0.6

Questions :

* Reporter toute difficulté à comprendre comment mettre en oeuvre l'attaque
* Reporter toute difficulté à interfacer PANAME avec le modèle
* Reporter toute difficulté à mettre en oeuvre opérationnellement une attaque
* Reporter toute difficulté à obtenir une attaque suffisamment efficace (AUC > 0.6)

