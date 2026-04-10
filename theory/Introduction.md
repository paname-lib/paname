<!--
# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense
-->

# Introduction Technique aux Attaques sur la Confidentialité des Modèles d'IA

Ce document sert de référence technique pour comprendre les concepts fondamentaux derrière la librairie PANAME. L'objectif de notre outil est de standardiser l'évaluation de la fuite d'informations (privacy leakage) dans les modèles de Machine Learning.

Lors de leur phase d'apprentissage, les modèles d'IA peuvent incorporer des traces spécifiques de leurs données d'entraînement, on parle de **mémorisation**. C'est cette mémorisation qui est exploitée par les attaques ci-dessous.

---

## 1. Membership Inference Attacks (MIA)
**Attaques par inférence d'appartenance**

### L'Objectif
Déterminer si un échantillon de données spécifique $x$ a été utilisé pour entraîner le modèle cible ou non. C'est la technique la plus fondamentale pour évaluer la mémorisation des modèles d'IA, car celle-ci vise à extraire l'information la plus minimale concernant une donnée d'entrée. De plus, ces techniques peuvent servir de préalable aux autres types d'extraction (inférence d'attribut et reconstruction).

![Fonctionnement d'une MIA](MIA.png)

### Le Mécanisme
Ces techniques resposent sur l'intuition que le "comportement" d'un modèle au voisinage d'une donnée d'entraînement peut-être distingué statistiquement de celui du modèle au voisinage d'une donnée générique. Cela peut par exemple se manifester par:

*   **Confiance élevée :** Sur les données d'entraînement, le modèle prédit souvent avec une probabilité (softmax) plus proche de 1.
*   **Entropie faible :** La distribution des probabilités est plus "pointue" sur les données d'entraînement.

Ces techniques peuvent généralement être formalisées de la manière suivante. On considère un jeu de donnée d'entraînement $D_{train} \sim \pi$ obtenu en échantillonant la distribution de probabilité $\pi$ de façon i.i.d. On entraîne ensuite les paramètres d'un modèle à l'aide d'un algorithme stochastique (SGD ou Adam par exemple) : $\theta \sim \mathcal{A}(D_{train})$. 

Une MIA vise à définir un score d'appartenance $Score_{MIA}(x, \theta) \in \mathbb{R}$ qui servira de statistique de test pour distinguer les hypothèses suivantes étant donnés $x\sim \pi$ et $\theta$ :
 
 *  $H_{in}$ : $x \in D_{train}$
 *  $H_{out}$ : $x \not\in D_{train}$

La classification finale est obtenue grâce à un seuil $\beta$ calibré statistiquement : $MIA(x,\theta) = 1_{Score_{MIA}(x, \theta)\geq \beta}$


### Stratégies d'Implémentation
Il existe deux grandes familles d'implémentation que la librairie peut supporter :

1.  **Shadow Models (Modèles Proxy) :**
    *   On entraîne plusieurs modèles locaux ("shadow models") sur des données similaires à celles de la cible $D_{shadow} \sim \pi$ (souvent appelé "population data"), en sachant exactement qui est "in" et qui est "out".
    *   On entraîne ensuite un classifieur binaire (le modèle d'attaque) qui prend en entrée le vecteur de prédiction (logits/probabilités) et prédit "Member" ou "Non-Member".
2.  **Metric-based (Basé sur des seuils) :**
    *   Plus simple et moins coûteux. On calcule une métrique sur l'input (ex: la perte/loss, la confiance maximale).
    *   Si `score(x) < seuil`, alors $x$ est considéré comme membre. Le seuil est calibré statistiquement.


### Modèle d'attaque (Threat Model)

Chaque MIA nécessite des connaissances a priori qui peuvent être plus ou moins précises. Par exemple :

* Quelle est la connaissance sur la distribution $\pi$ ou sur le jeu d'entraînement $D_{train}$ ?
* Quelle est la connaissance sur la procédure d'entraînement $\mathcal{A}$ ?
* Quelle est la possibilité d'accès au modèle $\theta$ (poids, activations, gradients, logits, labels, etc.) ?

### Evaluation

Les métriques les plus communes d'évaluation de la performance d'une MIA sont celles associées à un test binaire : ROC, AUC-ROC, TPR@FPR=x

### Pour approfondir
*   [Membership Inference Attacks on Machine Learning: A Survey](https://arxiv.org/pdf/2103.07853), Hu et. al. 21.

<!--

[## 2. Attaques par Inférence d'Attribut (Attribute Inference Attacks - AIA)


### L'Objectif
Supposons que nous connaissions certaines caractéristiques d'un individu (ex: Âge, Ville, Profession, Date de Naissance) mais qu'il nous manque une caractéristique sensible (ex: Statut HIV). L'objectif est d'utiliser le modèle pour deviner cette valeur manquante.

### Le Mécanisme
Contrairement aux MIA, l'AIA ne cherche pas à savoir si la personne était dans le dataset, mais exploite les **corrélations apprises** par le modèle.
Si le modèle a appris que `Ville=Paris` + `Profession=Tech` est fortement corrélé avec `Revenu=Haut`, l'attaquant peut déduire le revenu même si le modèle n'a pas été entraîné spécifiquement pour prédire le revenu.

### Stratégies d'Implémentation
1.  **Brute-force / Recherche :**
    *   On fixe les attributs connus.
    *   On itère sur les valeurs possibles de l'attribut sensible manquant.
    *   On interroge le modèle avec ces combinaisons. La combinaison qui maximise la confiance du modèle (ou minimise l'incertitude) est probablement la vraie valeur.
2.  **Imputation par gradient (White-box) :**
    *   Si on a accès aux gradients, on peut optimiser la valeur de l'attribut manquant pour maximiser la probabilité de la classe prédite.

### Pour approfondir
#TODO : trouver référence

---]: #

-->

## 2. Attaques par reconstruction 

Ce type de techniques visent à recréer approximativement les données brutes utilisées lors de l'entraînement. Leur logique de fonctionnement peut différer en fonction du type de modèle.

### A. Cas des Modèles Discriminatifs (Model Inversion)
*Concerne : Classifieurs d'images, systèmes de reconnaissance faciale, diagnostics médicaux, etc.*

#### L'Objectif
Le modèle prend une entrée complexe ($X$) et sort une classe ($Y$). L'attaquant cherche à faire l'inverse : trouver l'entrée $X$ qui correspond à une classe $Y$ donnée.
*Exemple : "À quoi ressemble le visage de la personne identifiée comme 'ID_452' ?"*

#### Le Mécanisme
C'est un problème d'**optimisation inverse**. On ne cherche pas une donnée exacte du dataset, mais une **représentation caractéristique** (un prototype) qui active fortement la classe cible.

#### Exemple de Stratégie d'Implémentation
1.  **Montée de Gradient :**
    On fige les poids du modèle et on effectue une descente de gradient sur l'input (souvent initialisé par du bruit).
    $$x_{t+1} = x_t + \alpha \cdot \nabla_x \text{Logit}(f(x_t), y_{target})$$
2.  **Régularisation :**
    L'optimisation directe crée souvent des images contenant des artefacts. On utilise un GAN (Generative Adversarial Network) pré-entraîné comme régularisateur pour forcer l'image reconstruite à rester réaliste.

---

### B. Cas des Modèles Génératifs (Training Data Extraction)
*Concerne : LLMs (GPT, Llama), Modèles de diffusion (Stable Diffusion).*

#### L'Objectif
Ces modèles sont conçus pour générer des données qui sont statistiquement semblables à leurs données d'entraînement. L'objectif est de les pousser à **régurgiter** (verbatim) des séquences exactes de leur entraînement qu'ils ont mémorisées par erreur (PII, clés API, code propriétaire).
*Exemple : L'attaquant fournit un préfixe et le modèle complète avec des données privées.*

#### Le Mécanisme
L'attaque exploite la propension du modèle à attribuer une **perplexité (loss) anormalement basse** aux séquences qu'il a déjà vues ("Overfitting" local).

#### Stratégies d'Implémentation
1.  **"Prompt Engineering" / "Prefix Attack" :**
    On utilise le modèle avec des prompts contextuels (ex: "Jean Dupont email is", blocs de code spécifiques) pour déclencher la complétion automatique par mémorisation.
2.  **Membership Inference comme filtre :**
    On génère des milliers d'échantillons, puis on utilise une métrique (ex: zlib ratio, min-k prob) pour trier les générations. Celles qui ont la plus faible entropie sont statistiquement des données d'entraînement pures.

---
