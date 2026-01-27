<!--
# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT
-->

# Design Doc (summary & updated)

type safety
framework agnosticism
minimal coupling
composability 

## Done

- Data : MIADataset (wrapping a generic arrow dataset from huggingface)
- ModelWrapper : 
    - Adapter Design Pattern for generic mdoel access
    - Mixins for compatibility (attack - wrapper_model) : Capability Detection



## Current challenges

- MIA
    - MIA interface
        - perturbation based MIAs (neighborhood, SPV-MIA) requires raw data instead of processed (e.g. tokenized) data.
            - solution 1 (prefered) : exhaustive argument (dataset + dataloader_builder)
                - implies we type the dataset as a MIADatas
            - solution 2 : rich batching **Maybe consider ?**
        - QUESTION : where is Trainer ? (in model wrapper ? in attack ? And if not needed/provided, just None or different interface ?)
        - pydantic settings
        - output MIAScore object with member/nonmember & indicator ?
    - MIA utils 
        - MIA Registry
    - MIA threat model
        - definition  via pydantic **attack_card**
            - need training **requires_fitting**
            - online vs offline
            - budget (number of training, sample inference)
            - bonus : needs calibration phase (which is done directly in RMIA/LiRA vs simple loss base MIA no ?)
            - training info : 
                - shadow model archi + training hyperparameters yes/no (default)
                - preprocessing yes/no (default)
        - MIA threat model usage
            - detect incompabilities before running attacks (before training shadow models !) vs model auto-derived from Mixin inheritance. Compatibilities : needs to break before training models !!! (e.g. with the ShadowModelPool) --> If close models maybe keep it (close data, model archi ...)
        - ShadowModelPool ?? Est-ce ici que l'on store les infos connues sur le modèle attaqué ou est-ce qu'il peut y avoir d'autres cas où on a pas shadow mais on exploite quand même ces données la ?
- Wrapped Model
    - Wrapped Model signal
        - factorize signals computation : ModelLogits, ModelLoss, ModelRescaledLogits are composable callables as in LeakPro for derived quantities 
        - auto-capabilities for runtime compatibility checks ! (from Mixins)
    - Wrapped Model Training
        - Manage model training : Leakpro approach : ShadowModelPool (singleton + pool) with get_in_indices_mask()
            - built from Pydantic ShadowModelConfig to ensure reproducibility (/!\ Not straighforward : what level of integration ?)
    - Wrapped model framework compatibility : ONNX, API, Non-compatible python environment 

- Utils
    - Attacker Knowledge Data Simulator : e.g. takes 30% of data, 



## MIA Factorisation
    - Perturbation : yes/no
    - Boundary MIA ?
    - LikelihoodBased ? (auto-calibration)
    - SignalBased ?
    - ShadowModelBased ? (= model card ?)

Signals pour gérer les spécificités modèle (model specific --> Tenseur ou Dict de Tenseur)

- Modèles de Langage (LLMs) : Perplexité, overlap de n-grammes, similarité sémantique par jeton.
- Diffusion Model : timesteps de débruitage
- Graphe GNN : structure de voisinage
- Time series : trajectoire de perte
- Multi model : cosine similarity

## Intuitions de quand ça marche

- Plutot finetuning que foundation model (EPOCH=1) (memorisation vs overfitting, SPV-MIA) --> d'ailleurs apriori le futur est le finetunign pour des raisons de couts

- Intuitions sur la robustesse des MIAs
    - "l'accès à la perte suffit à égaler les performances d'une attaque en boîte blanche."[10, 16, 18]
        - White-box vs Black-box: Bayes Optimal Strategies for Membership Inference - Yann Ollivier
        - White-box Membership Inference Attacks against Diffusion Models 
        - ML Privacy Meter — A comprehensive tool to quantify privacy risks of Machine Learning Models 
    - intuitivement plutot quand l'attaquant a la pipeline de preprocessing (est-ce raisonnable en pratique?), mais nuancé par :
        - Scalable Membership Inference Attacks via Quantile Regression : "We ran 32 trials to find the optimal configuration per experiment. After examining the results, we found that a hidden dim of [512,512] and accumulate gradient batches of 2 (Effective batch size 64) were consistently chosen across all experiments. Similarly, epochs were mostly chosen on the 10 − 20 range, learning rates and weight decays were consistently chosen near the middle of the value range. This indicates that hyperparameter tuning may not be especially task sensitive and can be shared across attacks."

- apriori ne marche pas pour de l'HPO https://arxiv.org/html/2502.06374v1

## Plus tard

Attaques : 
    - KL-LiRA
    - Synth-MIA : via synthetic exmaples : https://arxiv.org/pdf/2509.18014

Routines communes en MIA : 
    - Routine d'optimisations
    - Routine de seuillage

Automatiser l'audit de modèles sur huggingface ? (LLM powered ?)

Rapports de risques générés automatiquement ? (LLM powered ?)

Cas d'usages
- Défenses à mettre en place ?
- Comparaison avant/après update ? avant/après finetuning ?
- point atypiques : outliers --> les trouver pour les enlever ?

- Utiliser moins de shadow models : Inférence par Régression de Quantiles
    - Scalable membership inference attacks via quantile regression
    - https://neurips.cc/virtual/2023/80629

Gérer les modèles ombres : Ces composants doivent gérer la parallélisation de l'entraînement, la persistence des modèles sur disque et la mise en cache des prédictions.[27, 45, 49] : ShadowModelPool
    - spring-epfl/mia: A library for running membership inference attacks against ML models
    -  (PDF) PrivacyGuard: A Modular Framework for Privacy Auditing in Machine Learning


Analyse spécifique : segmentation des résultats
    - classe du sample ?
    - succès target modèle + simple que erreurs target model
    - outliers : Optimizing membership inference attacks against low self-influence samples by distilled shadow models and inference models


## Open questions (also scientific)

- Pour le fit, est-ce la calibration (seulement) ?  
    - calibration seuelement : RMIA fit modele dans le init, le fit sert à optim les hyperparams (WHY not en vrai)
    - pas calibration seulement : RMIA fit dans fit, mais non consistence entre RMIA et LOSS alors par ex. Sinon fit et calibrate seraient pas la même chose ? Et en fait calibrate c'est l'équivalent de l'Optuna de LeakPro ?
    A priori : plutot RMIA dans le fit, et un calibrate() pour le thresholding. (Pour optim a voir ?)
- Est-ce que la connaissance du batch/preprocessing est une forme de Data Leakage ? (au moins un forme de whitebox pour sur).  
    - Threat Model dimension !!!
- SignalExtractor entre le Wrapper et les données (batch) ?
- AttackModel (w input data - Strategy Pattern (ex: scikit pipeline)) and/or thresholding on top of mia score ? (une couche additionnelle ?) --> du bonus on verra plus tard
- Analysis Node (mia_score + membership indicator) could be output of MIA, but less simple/scikit-learn style than just a score 
    A priori : bof non, on reste sur du scikit-learn style