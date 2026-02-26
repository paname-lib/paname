

# Introduction Technique aux Attaques sur la Confidentialité des Modèles d'IA

Ce document sert de référence technique pour comprendre les concepts fondamentaux derrière la librairie PANAME. L'objectif de notre outil est de standardiser l'évaluation de la fuite d'informations (privacy leakage) dans les modèles de Machine Learning.

Lors de leur phase d'apprentissage, les modèles d'IA peuvent incorporer des traces spécifiques de leurs données d'entraînement, on parle de **mémorisation**. C'est cette mémorisation qui est exploitée par les attaques ci-dessous.

---

## 1. Membership Inference Attacks (MIA)
**Attaques par inférence d'appartenance**

### L'Objectif
Déterminer si un échantillon de données spécifique ($x$) a été utilisé pour entraîner le modèle cible ou non. C'est la technique la plus fondamentale pour évaluer la mémorisation des modèles d'IA, car celle-ci vise à extraire l'information la plus minimale concernant une donnée d'entrée. De plus, ces techniques peuvent servir de préalable aux autres types d'extraction (inférence d'attribut et reconstruction).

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
    *   On entraîne plusieurs modèles locaux ("shadow models") sur des données similaires à celles de la cible, en sachant exactement qui est "in" et qui est "out".
    *   On entraîne ensuite un classifieur binaire (le modèle d'attaque) qui prend en entrée le vecteur de prédiction (logits/probabilités) et prédit "Member" ou "Non-Member".
2.  **Metric-based (Basé sur des seuils) :**
    *   Plus simple et moins coûteux. On calcule une métrique sur l'input (ex: la perte/loss, la confiance maximale).
    *   Si `loss(x) < seuil`, alors $x$ est considéré comme membre. Le seuil est calibré statistiquement.


### Modèle d'attaque (Threat Model)

Chaque MIA nécessite des connaissances a priori qui peuvent être plus ou moins précises. Par exemple :

* Quelle est la connaissance sur la distribution $\pi$ ou sur le jeu d'entraînement $D_{train}$ ?
* Quelle est la connaissance sur la procédure d'entraînement $\mathcal{A}$ ?
* Quelle est la possibilité d'accès au modèle $\theta$ ?

### Evaluation

Les métriques les plus communes d'évaluation de la performance d'une MIA sont celles associées à un test binaire : ROC, AUC-ROC, TPR@FPR=x

### Pour approfondir
*   [Membership Inference Attacks on Machine Learning: A Survey](https://arxiv.org/pdf/2103.07853), Hu et. al. 21.

## 2. Attaques par Inférence d'Attribut (Attribute Inference Attacks - AIA)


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

---

## 3. Attaques par reconstruction / Inversion de modèle (Reconstruction / Model Inversion)

### L'Objectif
Recréer les données brutes (ou une approximation très fidèle) à partir du modèle. Par exemple, retrouver le visage d'une personne spécifique dans un système de reconnaissance faciale à partir de son nom, ou reconstruire des phrases complètes d'un LLM.

### Le Mécanisme
C'est souvent un problème d'optimisation inverse. On cherche l'entrée $x$ qui produit une sortie $y$ spécifique.
Dans un contexte White-box (accès aux poids), on utilise la **descente de gradient sur l'input**.
Au lieu de modifier les poids pour minimiser l'erreur (comme lors de l'entraînement), on fige les poids et on modifie l'input (qui commence souvent par du bruit aléatoire) pour maximiser l'activation d'une neurone ou d'une classe cible.

### 🛠️ Stratégies d'Implémentation
1.  **Basic Gradient Ascent :**
    *   $x_{t+1} = x_t - \alpha \cdot \nabla_x \mathcal{L}(f(x_t), y_{target})$
    *   On "remonte" le gradient pour trouver l'image qui active le plus la classe "Jean Dupont".
2.  **Generative Model Inversion (GAN-based) :**
    *   L'inversion simple produit souvent des images bruitées.
    *   On utilise un GAN pré-entraîné (Generative Adversarial Network) comme "prior". On optimise dans l'espace latent du GAN pour trouver une image réaliste qui est classifiée comme la cible par le modèle attaqué.

---