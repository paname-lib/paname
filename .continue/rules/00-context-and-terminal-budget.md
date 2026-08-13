---
name: Contexte et sorties terminal maîtrisés
alwaysApply: true
description: Limite le contexte consommé par les commandes, les logs et l'exploration du dépôt.
---

# Budget de contexte

- Commencer par lire ou rechercher uniquement les fichiers directement utiles à la tâche.
- Ne pas charger un dossier entier, tout le dépôt, un notebook complet, un fichier généré ou un gros fichier quand une recherche ciblée suffit.
- Utiliser `rg` et `rg --files` avec des motifs précis avant d'ouvrir des fichiers.
- Pour les fichiers longs, lire seulement les plages pertinentes.
- Ne jamais inclure automatiquement le contenu complet du terminal dans le contexte.
- Résumer les résultats des outils et ne conserver que les erreurs ou lignes nécessaires à la décision suivante.

# Commandes et logs

- Garder la sortie affichée dans la conversation sous 100 lignes par commande, sauf demande explicite de l'utilisateur.
- Utiliser les modes silencieux ou concis quand ils existent : `pip -q`, `pytest -q`, `--tb=short`, etc.
- Pour une commande potentiellement bavarde, écrire sa sortie complète dans un fichier temporaire sous `/tmp`, puis afficher seulement un résumé.
- En cas de succès, indiquer uniquement le statut et les informations essentielles.
- En cas d'échec, afficher d'abord les 80 dernières lignes du journal. Rechercher ensuite une erreur précise au lieu d'afficher tout le journal.
- Ne pas afficher les barres de progression, listes de téléchargements ou traces de succès répétitives.
- Ne pas lancer plusieurs fois une installation ayant déjà réussi.
- Réutiliser `.venv` lorsqu'il existe et convient au projet.
- Ne pas installer le projet complet uniquement pour obtenir un outil de test. Vérifier d'abord les exécutables et dépendances déjà disponibles.

# Python et tests

- Lancer d'abord le test ou le fichier de test le plus ciblé.
- Pour pytest, utiliser par défaut `pytest -q --tb=short --no-header --log-cli-level=WARNING`.
- N'exécuter toute la suite qu'après les tests ciblés, ou si la tâche l'exige.
- Pour pip, utiliser `--quiet --disable-pip-version-check --no-input` et rediriger la sortie complète vers `/tmp`.
- Si une commande d'installation échoue, montrer uniquement la cause utile et les dernières lignes du journal.

# Réponse

- Ne pas recopier une longue sortie de commande dans la réponse.
- Donner le résultat, les fichiers modifiés, les vérifications effectuées et les éventuelles erreurs pertinentes sous forme concise.
