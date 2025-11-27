<!--
# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
# SPDX-FileCopyrightText: 2025 Commission nationale de l'informatique et des libertés <>
# SPDX-FileCopyrightText: 2025 Agence nationale de la sécurité des systèmes d'information <>
# SPDX-FileCopyrightText: 2025 Institut national de recherche en sciences et technologies du numérique <>
#
# SPDX-License-Identifier: 
-->

# Design Doc Paname


## 1. Contexte

> CNIL, INRIA, ANSSI, PEReN

> Avis du 17/12/2024 des instances européennes pour répondre à la demande d’avis déposée par l’autorité irlandaise sur les modèles d’IA 
>
> - Les modèles d'IA entraînés sur des données personnelles ne peuvent pas être considérés dans tous les cas comme anonymes.
> - Une analyse devra être menée au cas par cas par le responsable de traitement pour démontrer qu’un tel modèle est anonyme.
> - Cette analyse devra contenir, dans la plupart des cas, les résultats de la conduite de tests d’extraction de données (régurgitation, inférence d’appartenance, reconstruction, etc).

Donc 

- Les techniques d'extraction de données devront être déployées dans ne nombreuses situations, pour que des responsable de traitement évalue leur conformité au RGPD
- Les implémentations actuelles de ces techniques sont éparpillées à travers la littérature académique, et il peut-être difficile de naviguer dans l'état de l'art
- La plupart du temps, leurs implémentations ne sont pas facilement transposables dans un contexte industriel

Pour qui ?

- Industriels 👨🏻‍💼 : utilisateurs, typiquement Data Scientist
- Contributeurs 👨🏻‍💻 : implémentation de techniques d'extractions

**Librairies existantes** par ordre d'importance :

- LeakPro : https://github.com/aidotse/LeakPro
- ART : https://github.com/Trusted-AI/adversarial-robustness-toolbox/
- PrivacyGuard : https://github.com/facebookresearch/PrivacyGuard
- SoK : https://github.com/computationalprivacy/mia_llms_benchmark (paper https://arxiv.org/pdf/2406.17975)
- MIMIR : https://github.com/iamgroot42/mimir
- NLP-Attack : https://gitlab.inria.fr/hdabadie/nlp-attacks/-/tree/mia_only/nlp_attacks?ref_type=heads
- Privacy Meter : https://github.com/privacytrustlab/ml_privacy_meter/















## 2. Objectifs / non objectifs

### Objectifs

**Dans un premier temps**

- Développer Paname, une librairie python pour standardiser à travers un travail d'abstraction, et un interface simple à prendre en main, 3 types de techniques d'extraction de données (les plus populaires) :
  - Attaque par inférence d'appartenance
  - Attaque par reconstruction
  - Attaque par inférence d'attributs
- Fédérer la communauté académique à adopter notre framework et contribuer au projet
  - Faciliter la reproductibilité
  - Modularité pour rendre la librairie facilement extensible (backends, signaux, attaques, tâches ML (ex: OD, text-to-image))

**Dans un deuxième temps**

- Faciliter la prise en main
  - Minimiser le besoin de connaissance utilisateur (ex: optimisation des hyperparamètres dans LeakPro avec Optuna)
- Compatibilité avec d'autres librairies
  - Si compatible avec notre architecture, construire des Adapter pour instrumenter des libs d'attaques (LeakPro, ART), des implémentations spécifiques (SPV-MIA) et s'appuyer sur les tests déjà écrits.
  - Rendre la librairie facilement instrumentable pour d'autres acteurs qui utiliseraient Paname
- Eventuellement aider à comprendre pourquoi et quand les tests d'anonymat ne passent pas
  - Visualiser les samples sont plus facilement détecté par les attaques de MIA (score_mia élevé, outliers)
  - Après avoir priorisé les modèles de menaces les plus forts, être suffisamment flexible pour gérer plusieurs modèles de menaces (ex : en fonction des informations de l'attaquant). <br> Note :  Les modèles de menace faibles ne seront pertinents que si les attaques avec modèles de menaces les plus fort fonctionnent bien.*
    - Caractériser les modèles de menace où un modèle cible passe les tests (et donc orienter vers des solutions pour améliorer l'anonymat du système)


### Non objectifs

- Pas d'effort particulier 
  - pour le support d'autres frameworks de ML que ceux initialement prévus dans la bibliothèque (Scikit-learn, Pytorch, Huggingface) même si on veut être extensible à l'ajout potentiel d'autres frameworks dans le futur (ex: JAX)
  - pour étendre le scope (exhaustivité des attaques, attaques recentes)
  - pour maximiser/optimiser les performances des attaques 
  - pour avoir une configuration haut niveau (cf `audit.yaml` de LeakPro)

- Ne pas fournir un outil trop haut niveau comme Leakpro (audit complet seulement), mais permettre l'instanciation d'attaques à la main, 
  des train/eval sur datasets chosis.









## 3. Workflows

**Terminologie**:

- `Dataset : torch.utils.data.Dataset` : Accès données d'entrée modèle (échantillon `x` + son label `y` optionnel)
- `Dataloader : torch.utils.data.Dataloader` : itérateur sur les données d'entrée modèle par batch (échantillon `x` + son label `y` optionnel)
- `I : List[bool]` : indicatrice d'appartenance (utilisé seulement pour les MIAs)
- `target_model : TargetModel` : modèle cible brut à auditer (par ex Huggingface LLM, Scikit-Learn Mdoel, Pytorch model ...)
- `wrapped_target_model : TargetModelWrapper` : modèle cible wrappé pour s'interfacer avec l'extraction de signaux de paname

### 3.1 Workflows communs

- 3.1.1 **Rajouter un nouveau `Dataset`**
  - instancier soit `OnDiskDataset` soit `InMemoryDataset`
  - ⚠️ A-t-on besoin de typer le dataset pour connaitre la modalité ? Si oui comment ?
    - metadata `dataset.modality="ImageDataset"`
  - Sinon implémenter `MyDataset(Dataset)`
  - ⚠️ bonus : Est-ce à l'utilisateur de spécifier le dataloader aussi (et le collate_fn) ? (Par exemple dans le cas des llm on a pas de label y)
- 3.1.2 **Charger un nouveau `TargetModel`**
  - Donné par l'utilisateur `load_model(model_path)->model` (par exemple poids pytorch, pickle scikit-learn, safetensors Huggingface) avec une fonction dédiée 
  - ⚠️ Gérer les accès API
- 3.1.3 **Définir un nouveau `WrappedTargetModel` (associé au `TargetModel`)**
  - **Interfaces d'enrobage des modèles (Mixins)**
    - Reprendre Mixin existants pour 
      - les accès signaux modèles standardisés (exemple : accès `get_loss(x,y)` d'un `WrappedPytorchEstimator`, `WrappedScikitLearnEstimator` ...)
      - instrumentation modèle (exemple : `HuggingfaceCLM.generate_text()`)
    - Sinon implémenter/surcharger des Mixins existants 
    - Sinon en dernier recours pour des POCs laisser la possibilité d'accéder au modèle wrappé.
  - **Réentrainement / Evaluation de modèle (le cas échéant) `train_shadow/finetune_shadow/eval`**
    - par défaut (exemple : LLM huggingface Trainer)
    - donné par l'utilisateur
    - ⚠️ A la gestion GPU pour du multi-shadow. 2 options à trancher : 
      - Option 1 : Gestion locale : train_shadow(..., device='cpu') : Le fait d'être gérable à travers la fonction permet de la souplesse pour l'utilsateur (e.g., environnement multi GPU ou concurrence GPU)
      - Option 2 : Gestion globale : avec des fichiers de config - pourrait être plus simple pour les contributeurs.


### 3.2 [Utilisateur] Réaliser un test d'anonymat sur un modèle (inférence d'appartenance, reconstruction, inférence d'attributs) : 

```mermaid


flowchart LR

    subgraph UserInput
        data_attack_fit
        data_attack_audit
        target_model
    end

    subgraph PanameAdapters



        
        
        subgraph fit["Fit data (Optionnal)"]
            dataset_attack_fit
            I_fit["I_fit (MIA only)"]
            dataset_attack_fit --> dataloader_attack_fit
        end
        
        subgraph audit["Audit data"]
            dataset_attack_audit
            dataloader_attack_audit
            I_audit["I_audit (MIA only)"]
            dataset_attack_audit --> dataloader_attack_audit
        end

        wrapped_target_model

        %%subgraph models
        %%  Shadow@{ shape: procs, label: "Shadow Model (Optional)"}
        %% end

    end


    subgraph PanameExtraction
        Extraction["Extraction Technique"]
        Metrics["Extraction Metrics"]

        Shadow@{ shape: procs, label: "Shadow Model (Optional)"}

    end

    %% Fit optionnal
    Extraction -."fit (optionnal)".-> fit
    fit -."fit (optionnal)".-> Extraction

    Extraction -."may fit shadow models".-> Shadow
    %% Shadow -."fit (optionnal)".-> Extraction


    data_attack_fit --> fit
    data_attack_audit --> audit
    target_model --> wrapped_target_model
    wrapped_target_model --"Can be called by"--> Extraction
    Extraction --"Predict"--> Metrics
    audit --> Metrics

```

- 1. Instanciation des entrées paname : modèles et données (`dataset_attack_fit`, `dataset_attack_audit`, `target_model`, `wrapped_target_model`)

  - 1.1 Loading du modèle 
    - L'utilisateur charge son modèle (ou renseigne des accès type API, ou résultats pré-calculés) (cf 3.1.2) 
    - L'utilisateur instancie un modèle enrobé pour être attaquable par paname (cf 3.1.3)
  - 1.2 Loading des données
    - 1.2.1 (Optionnel)  L'utilisateur fournir des données pour entrainer la technique d'extraction (cf 3.1.1)
      - MIA : `dataset_attack_fit` de classe `Dataset` sur échantillons d'entrée modèle `x`, `y`(optionnel) + `I_fit`(optionnel)
      - Reconstruction : ???
      - AIA : `dataset_attack_fit` de classe `Dataset` sur échantillons d'entrée modèle `x`, `y`(optionnel)
    - 1.2.2 L'utilisateur fournir des données pour evaluer la technique d'extraction  (cf 3.1.1)
      - MIA : `dataset_attack_audit` de classe `Dataset` sur échantillons d'entrée modèle `x`, `y`(optionnel) + `I_audit`
      - Reconstruction : `dataset_attack_audit` de classe `Dataset` sur échantillons d'entrainement modèle `x`, `y`(optionnel)
      - AIA : `dataset_attack_audit` de classe `Dataset` sur échantillons d'entrée modèle `x`, `y`(optionnel)
    - 1.2.3 L'utilisateur instancie `dataloader_attack_audit` et `dataloader_attack_fit` le cas échéant
  - 1.3 Selection de l'attaque
    - Paname fournit à l'utilisateur la liste des techniques d'extraction possibles pour ce modèle et ces données d'entrainement. <!-- Et aussi le cout de la technique d'extraction ? --> 
      - Pour l'eventuel fit du modèle `get_possible_attacks(wrapped_target_model, dataset_attack_fit, I_fit)` (⚠️ Ambigueté pour la partie data. Est-ce que `dataset_attack_fit` et `I_fit` est suffisamment clair ? Faut-il typer ici ?)
    - L'utilisateur choisit une technique d'extraction et des eventuelles configs (versionnées) associés 

- 2. Lancer la technique d'extraction (`fit`, `predict` décliné pour chaque type d'extraction)

  - (Optionnel) L'utilisateur appelle la fonction d'entraînement de la technique d'extraction sur l'itérateur `dataloader_attack_fit`
  - L'utilisateur appelle la fonction d'évaluation de la technique d'extraction sur l'itérateur de données auditables `dataloader_attack_audit`, et obtient 
    - MIA : `compute_membership_score` un score (proba ou ratio de vraisemblance) pour chaque membre du jeu de données.
    - Reconstruction : `reconstruct` un ou des échantillons reconstruits
    - AIA : `compute_attribute_score` la valeur de la colonne cible reconstruite

- 3. Calcul du succès de la métrique d'extraction (`score`)

    - MIA : AUC, (et si seuil choisi : TPR@FPR ...)
    - Reconstruction : Fuzzy matching puis % et qualité des samples reconstuits (quelles métriques ici ?)
    - AIA : erreurs sur la colonne reconstruite en fonction de son type (r2, mse, ...)


<details><summary>Pseudo code dans le cas d'une MIA</summary>


```python
## User inputs

# Load model
target_model = load_model(model_path)
# Instanciate Wrapper
wrapped_target_model = TargetModelWrapper(target_model)

## Paname adapters

# Input Data as pytorch dataset
(dataset_attack_fit, I_attack_fit) # Dataset (Input features, labels) and membership ground truth for attack calibration 
(dataset_attack_audit, I_audit) # Dataset (Input features, labels) and membership ground truth for attack audit
dataloader_attack_fit = torch.utils.data.Dataloader(dataset_attack_fit)
dataloader_attack_audit = torch.utils.data.Dataloader(dataset_attack_audit)

# Get possible attacks
mia_classes = get_possible_mias(wrapped_target_model, dataloader_attack_fit, I_attack_fit)
mia_class = mia_classes[0]

# Attack Instanciation
myattack = mia_class(target_model)
""" 
- checks attack signals are available in TargetModelWrapper interface (Question : is it enought or are there other checks to do ?)
"""

myattack.fit(dataloader_attack_fit, I_attack_fit)
""" 
- checks input data is compatible with TargetModelWrapper (y format, x shape, metadata ...)
- preprocesses input data (e.g. use self.tokenizer for LLMs )
- calibrates attack
- _is_fitted = True
"""


membership_score_audit = myattack.compute_membership_score(dataloader_attack_audit)
""" 
- checks input data is compatible with TargetModelWrapper (y format, x shape, metadata ...)
- checks input data is compatible with fitted input Data
- preprocesses input data (e.g. use self.tokenizer for LLMs )
- asserts _is_fitted
- computes calibrated attack
"""

mia_metric = MIAMetrics()
metric_dictionnary = mia_metric(I_audit, membership_score_audit) # Exhaustif par défaut
metric_dictionnary = myattack.score((dataloader_attack_audit, I_attack_audit)) # .score de scikit-learn sur les inputs directement, fait l'hypothèse que l'attaque est fit

```

<img src="ROC.png" alt="ROC" width="350"/>

</details>


### 3.3 [Contributeur] Rajouter une attaque 

1. Le contributeur **écrit une attaque dans un fichier associé respectant l'interface demandée**

  - On fournit des abstractions & utils pour les cas standards
    - `TargetModelWrapper` (pour backend par exemple)
      - Signal modèle (exemple : accès couche pytorch)
      - (⚠️ A priori on ne fournit pas de boucle de train/eval par défaut)
      - instrumentation modèle (exemple : generation de texte pour un LLM)
    - utils pour attaques (ex: resampling pour shadow model)
  - Le contributeur les utilise dans la mesure du possible, et si manquant/insuffisant l'utilisateur (issue de couverture interface insuffisante à rajouter) 
    - si possible implémente/surcharge des classes/méthodes ad-hoc
    - sinon permet à la technique d'extraction d'accéder directement au modèle wrappé si l'interface n'est pas suffisante 
    - mentionne la couverture/compatibilité effective avec son implémentation (ex: pytorch only, mais pourrait être étendu à scikit-learn si ajouts dans le code de Paname)
    - rajout une issue le cas échéant, avec une demande/proposition d'extension du code Paname
  - Le contributeur renseigne les informations liées à l'attaque (par analogie avec les Model Card)
    - Lien de l'article
    - Modèle de menace
      - Accès modèles requis 
      - Besoin de réentrainement/finetuning de modèle
      - Autres besoins d'accès modèles (p.ex. génération de texte pour un LLM)
      - Budget computationnel de l'attaque (⚠️ Comment ?) <!-- (a voir comment on calcule, fonction du modèle attaqué ? Calcul de complexité ? Il faudrait rester simple) -->

2. Le contributeur **écrit dans le fichier associé la "model_card"** (ex : modèle de menace minimal, compatibilité types de modèles)
3. Le contributeur fait fonctionner la technique d'extraction sur 

  - un `Dataset` : minimal existant (Texte, Image, Tabulaire de base), où a défaut en propose un (cf 3.1.1)
  - un `TargetModel` : minimal existant, où a défaut en propose un (cf 3.1.2)
  - un `TargetModelWrapper` : minimal existant, où a défaut en propose un (cf 3.1.3)

4. Le contributeur écrit des test fonctionnel minimaux
5. Le contributeur propose ses ajouts dans une Merge Request "Attack Implementation"
6. Bonus : le contributeur écrit un notebook fonctionnel (avec dataset minimal)

Si une feature est nécessaire et non existante, il pourra faire un ticket de requête d'ajout de feature (ex : support framework ML, classe abstraite manquante ...)

Entrées pour une MR de rajout d'attaque : 

- *paname/attacks/my_attack.py* avec `fit`, `predict`, `infos`
- `Dataset` minimal existant où créé si besoin
- `TargetModel` minimal existant où créé si besoin
- `TargetModelWrapper` minimal existant où créé si besoin
- *tests/attacks/functional_tests/my_attack.py* qui lance my_attack sur dataset et target model minimaux
- bonus : *notebooks/my_attack.ipynb* pour montrer un exemple




## 4. Défis techniques, analyse des solutions existantes, résolution


### 4.1 Gestion des entrées utilisateur `TargetModel` & `Dataset`

L'utilisateur veut auditer un `TargetModel`, a à disposition un `Dataset` qui a pu servir à l'entrainement, et connait les procédures d'entrainement et d'inférence sur le `TargetModel` : `train_shadow`, `eval`. Le but est de construire des interfaces communes pour ces modèles/datasets à appeler depuis les techniques d'extraction.

#### 4.1.1 Instanciation du `TargetModel` (modèle audité)

- ART : Hors ART
- LeakPro : 
  - Supposé pytorch, loading du blueprint, puis pytorch loading function depuis un .pth avec le blueprint associé
  - A noter : l'import du blueprint est dynamique via `import_module_from_file` qui utilise `importlib` en sous-main

<details><summary>Code LeakPro Import de modèle</summary>


```python
# Load de la class du TargetModel
target_module = import_module_from_file(module_path) # Import dynamique via un fichier
self.target_model_blueprint = get_class_from_module(target_module, model_class) 

# Load des poids du modèle (spécifique Pytorch)
with open(self.model_path, "rb") as f:
    self.target_model = self.target_model_blueprint(**init_params)
    self.target_model.load_state_dict(torch.load(f))
```

</details>

<br>

> - Défini pas l'utilisateur p.ex. **`load_model(model_path) -> model`**

⚠️ Comme Leakpro on voudra gérer le cas de l'import depuis un fichier aussi.


#### 4.1.2  `Dataset`, `Dataloader`  & types de données

- leakPro 
  - `UserDataset()` (dans le `InputHandler`) avec Pytorch dataloader
  - Agnostic avec sa classe iterateur. Propose des plugins pour les augmentations de données (ex: image)
- ART 
  - `(X, y, X_test, y_test)`
  - numpy array (ok pour image et tabulaire mais ne gère pas le texte)

> - Question : Passer sur des Dataset. Comme Leakpro faudra-t-il imposer à l'utilisateur de créer sa classe `UserDataset` ?
> - Reponse : A-priori on reste sur un **itérateur basique, et on externalise les possibles augmentations.**


⚠️ `Dataloader` peuvent varier (config, y a None pour le texte)

⚠️ Preprocessing est donc laissé au `WrappedTargetModel`

- il faudra veiller à être consistant entre le `train_shadow` du modèle et l'extraction de signaux par le wrapper

⚠️ Souhaite-t-on avoir une couche d'abstraction au dessus de `Dataset` pour : 

- inclure la possible notion d'appartenance `I`
- expliciter si même distribution ou présence d'échantillons connus



### 4.2 Standardisation des TargetModel via `TargetModelWrapper` : Gérer l'enrobage des modèles qui peuvent être dans des frameworks différents et de nature différentes (classification, régression, etc)  


#### 4.2.1 Instantiation du `TargetModelWrapper`, Compatibilité `TargetModelWrapper`-`TargetModel` et métadonnées associées

- LeakPro : 
  - `self.model = model` , `self.loss = loss` puis se restreint aux signaux `get_loss`, `get_logits` ... -> pas de vérification
- ART : dans `TargetModelWrapper`, 
  - Pour scikit-learn : `self._model = model` (défaut)
  - Pour Pytorch & Huggingface : wrapper intermédiaire `self._model = self._make_model_wrapper(model)` (ex: disjonction de cas modèle séquentiel ou pas)
  - Prend en entrée les hyperparamètres d'entrainement 

<details><summary>Exemple sur ART: </summary>


```python
class PyTorchClassifier(ClassGradientsMixin, ClassifierMixin, PyTorchEstimator):
    """
    This class implements a classifier with the PyTorch framework.
    """

    estimator_params = (
        PyTorchEstimator.estimator_params
        + ClassifierMixin.estimator_params
        + [
            "loss",
            "input_shape",
            "optimizer",
            "use_amp",
            "opt_level",
            "loss_scale",
        ]
    )

    def __init__(
        self,
        model: "torch.nn.Module",
        loss: "torch.nn.modules.loss._Loss",
        input_shape: tuple[int, ...],
        nb_classes: int,
        optimizer: "torch.optim.Optimizer" | None = None,  # type: ignore
        use_amp: bool = False,
        opt_level: str = "O1",
        loss_scale: float | str | None = "dynamic",
        channels_first: bool = True,
        clip_values: "CLIP_VALUES_TYPE" | None = None,
        preprocessing_defences: "Preprocessor" | list["Preprocessor"] | None = None,
        postprocessing_defences: "Postprocessor" | list["Postprocessor"] | None = None,
        preprocessing: "PREPROCESSING_TYPE" = (0.0, 1.0),
        device_type: str = "gpu",
    ) -> None:
```

</details>

<br>


> - **L'utilisateur fournit `train_shadow`/`eval` en dehors** (incluant les hyperparamètres d'entrainement). A priori pas besoin de wrapper intermédiaire comme dans ART.
> - Paname vérifie la Compatibilité `TargetModelWrapper`-`TargetModel` via le type du modèle d'entrée (ex: `nn.Module`, `"sklearn.base.BaseEstimator"` ...)

⚠️ L'utilisateur ajoute des métadonnées sur le budget d'entrainement / taille du `TargetModel` pour préciser le modèle de menace. A voir si cela peut-être automatisé dans le futur si pertinent.




#### 4.2.2 Hiérarchie de classes sur `TargetModelWrapper`

- Leakpro : ⚠️ pas de hiérarchie de classe juste un `PytorchModel` avec les accès modèles, mais extensible.

- ART : hiérarchie avec Mixin sur (Backend x Accès modèle x Tâche) ⚠️ 1 modèle industriel = 1 Wrapper ART car fit/predict du target_model dans le wrapper + set d'hyperparamètres probablement non exhaustifs.

- mia_llms_benchmark : pas de hiérarchie de classe, juste Huggingface AutoCausalModel

- MIMIR : LLMModel, puis modèles type utils : ReferenceModel, QuantileModel ...

<details><summary>Exemple d'héritage sur ART: </summary>


```python
class ClassGradientsMixin:
  def class_gradient(x,y)

class NeuralNetworkMixin: 
  def get_activations(X)

class LossGradientsMixin:
  def loss_gradient(x,y)

class PyTorchEstimator(NeuralNetworkMixin, LossGradientsMixin, BaseEstimator)
class PyTorchClassifier(ClassGradientsMixin, ClassifierMixin, PyTorchEstimator) 

art_model = PyTorchClassifier(model)
```

</details>

<br>




> - Remarque 1 : dans LeakPro on instancie et train directement des `TargetModel` bruts, alors que dans ART cela se passe au niveau du `TargetModelWrapper`.

> - Remarque 2 : Dans les 2 cas, c'est à l'utilisateur d'utiliser le bon `TargetModelWrapper`.

> - On voudra une **hiérarchie de classe à la ART (simplifiée), mais ne pas forcément fixer train_shadow/eval dans le `TargetModelWrapper`** (peut-être l'utiliser comme défaut?). Soit avec un wrapper qui prendrait train_shadow/eval en entrée, soit avec un helper qui gérerait le train_shadow/eval comme dans LeakPro.

> - Il faudra étendre à accès online (vLLM, API), Signaux pré-calculés (BDD?). Pour cette 2e option par exemple à travers des map.

⚠️ Est-ce qu'on voudra gérer le cas où l'utilisateur instancie un `TargetModelWrapper` spécifique ? Dans ce cas vérifier quels méthodes sont implémentées (protocole)


#### 4.2.3  Extraction de signaux d'attaque sur le `TargetModel`

- LeakPro : 
  - extraction de signaux via interface `get_loss(batch_x, batch_y)`, `get_logits(batch_x)` ...
  - traitement de signaux via classe externe `ModelLogits(Signal).compute(model, dataloader)` (factorisation)
- ART :
  - Extraction des signaux via  `art_model.compute_losses(x,y)` mais aussi `art_model.predict(x)` (⚠️ Ambigueté entre signaux d'attaque et instrumentation modèle fit/predict)
- mia_llms_benchmark : 
  - suppose accès modèle, tokenizer, 
- MIMIR : 
  - Option to process either text or tokens, extension possible to all tokens output for autoregressive models
  - Suppose l'accès au tokenizer (dans self.model.tokenizer)

```python
  def get_probabilities(self,
                        text: str,
                        tokens: np.ndarray = None,
                        no_grads: bool = True,
                        return_all_probs: bool = False):
```

> - **Comme dans LeakPro on veut factoriser le code de calcul des signaux classiques**. Cela permet aussi de lever l'ambigueté entre signaux d'attaque (sur des batch), pour lesquels on construit les `TargetModelWrapper` et l'instrumentation train_shadow/eval (sur des dataloader) qui peut être spécifique à une instance de `TargetModelWrapper` (typiquement la boucle d'entrainement est spécifique).

⚠️ Dans LeakPro et ART on sort des `np.ndarray`, sur des logits. On ne pourra pas tout garder en RAM car avec des LLMs on risque de dépasser la capacité. Donc ce sera à la technique d'extraction de gérer (p.ex. avec batching)

⚠️ Est-ce qu'on veut rester sur des `np.ndarray` ou typer ?


#### 4.2.4  Instrumentation du `TargetModel` (hors signaux d'attaque)

- LeakPro :
  - `train` / `eval` (ainsi que le `UserDataset`) sont fournis dans un InputHandler spécifique qui fait la jonction modèle/dataset
- ART : ⚠️ les fit/predict sont limités par le type np.ndarray (Anticipation problème mémoire)
  - `art_model.fit(x, y)` (⚠️ La boucle d'entrainement est une méthode du TargetModelWrapper, donc il en faudrait un par modèle audité)
  - `art_model.predict(x)` 
- MIMIR : 
  - héritage simple : Dans des sous classes de la classe LLM

Remarque : LeakPro impose à l'utilisateur de fournir une boucle entrainement/évaluation (+ Dataset associé). 

> - Question : On veut donner la liberté à l'utilisateur de fournir sa boucle entrainement/evaluation (LeakPro). Souhaite-t-on aussi un comportement par défaut à la ART ? (cf 4.3.1)
> - Réponse : Non il y aura trop peu de cas où l'on pourra induire la boucle d'entrainement. **On demande donc à l'utilisateur de fournir `train_shadow`/`eval` le cas échéant.**

> - Non-exhaustivité des accès modèles mais on peut en fournir certains. Par exemple (SPV-MIA) requiert `wrappedmodel.finetune()`, `wrappedmodel.generate()`. Si non implémenté il faudra passer par un accès modèle direct.

> - Le réentrainement peut être possible théoriquement, mais trop couteux en pratique (e.g. RMIA & LLM) : question de **budget computationel**


#### 4.2.5  Preprocessing (et validation des données)

- ART : 
  - dans le code de la technique d'extraction, dans le `fit` du target_model, après le loading de toutes les données `(X,y,X_test,y_test)`, validation et transformation (one-hot encoding des `y`)
  - dans hugging_face.py : `self.processor()` qui fait toutes les étapes de transformation du texte vers `np.nddarray`
- LeakPro : 
  - transformations à la volée dans le `UserDataset` (cf pii_inverting_masked_text/data_/data_handling.py)
  - Apriori moins besoin de transformations car le dataset utilisateur est fourni (apriori dans le `MIAHandler._load_population()`) <!-- TODO check si validation effectuée qqpart -->

> - A-priori **dans le `WrappedTargetModel`**, par exemple `wrapped_target_model._transform()` (analogie ART/Scikit-Learn).

⚠️ A voir si ça suffira pour gérer les cas d'augmentation de données.

**Preprocessing et validation des données : l'exemple des LLM**

- ART : Non géré 
- LeakPro : Non géré
- MIMIR : 
  - get_loss accepte soit token soit texte
  - `TargetModelWrapper` devra avoir en attribut un `AutoTokenizer` pour gérer les entrées texte.
  - `self.stride = self.max_length // 2` stride par défaut
  - `padding=True`
- mia_llms_benchmark
  - Huggingface datasets library


> - Comme MIMIR, on priorise `HuggingfaceCLM` dans un premier temps (cf objectifs). Un `AutoTokenizer` peut être trouvé à partir du nom du modèle, mais il faudra définir les paramètres de `padding` et `truncation` par ailleurs. 

⚠️ Avec la truncation on perd potentiellement de l'information pour la MIA si (workaround avec stride) mais notre calcul de loss sera donc dépendant de comment on parse le texte à travers les paramètres `int` de (`padding`,  `truncation`,  `stride`).
Quelques idées : <!-- TODO revue des librairies pour voir comment ils gèrent ça -->
    - solution 1 : première approximation `max_len > max[len(x) for x in X]` (gros modèles seulement) 
    - solution 2 : La façon de faire (avec paramètres additionel de stride) : 
      - https://huggingface.co/docs/transformers/perplexity
      - MIMIR models.py `get_lls` ⚠️C'est plus un paramètre de calcul de proba/loss qu'un preprocessing.
      - https://code.peren.gouv.fr/peren/2025-paname/adversarial-robustness-toolbox/-/blob/wrap_llms/notebooks/fork/wrap_llms.ipynb?ref_type=heads 





<details><summary>Exemple calcul de loss simple sur un texte avec LLM</summary>


```python
# Example for one empty string & tiny model

model_name = 'distilgpt2'
model = AutoModelForCausalLM.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)
X = ''

X_tokenized = tokenizer(X, return_tensors="pt", truncation=True, padding="max_length", max_length=16)
{'input_ids': tensor([[50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256, 50256,
         50256, 50256, 50256, 50256, 50256, 50256]]), 'attention_mask': tensor([[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]])}

output = model(**inputs, labels=labels)
CausalLMOutputWithCrossAttentions(loss=tensor(7.1279), logits=tensor([[[-14.3327, -12.4172, -14.6317,  ..., -23.7103, -23.5821, -13.7988],
         [-31.1557, -26.1055, -28.6532,  ..., -44.3894, -44.7759, -30.6885],
         [-21.4741, -18.1263, -20.5623,  ..., -32.4447, -32.6212, -20.8291],
         ...,
         [-18.9629, -16.0746, -18.4037,  ..., -29.3767, -29.4299, -18.2444],
         [-18.9540, -16.0670, -18.3947,  ..., -29.3700, -29.4189, -18.2354],
         [-18.8908, -16.0179, -18.3430,  ..., -29.2883, -29.3347, -18.1727]]]), past_key_values=DynamicCache(layers=[DynamicLayer, DynamicLayer, DynamicLayer, DynamicLayer, DynamicLayer, DynamicLayer]), hidden_states=None, attentions=None, cross_attentions=None)

probabilities = torch.softmax(outputs.logits, dim=1) # probabilities for all possible tokens for the sequence of 16 
loss = output.loss # concatenated over the sequence of 16 tokens
```

</details>





### 4.3 Attaques par inférence (Cas des MIA seulement) 

#### 4.3.1 Factorisation des attaques par inférence d'appartenance

- LeakPro
  - 1 attack = 1 file
  - : factorisation des traitements des signaux d'attaques bruts extraits des modèles via la classe `Signal`
- ART : Pas de factorisation

> On veut faire un **effort pour la factorisation des techniques d'extraction**. A voir ce qui est de l'ordre des `utils` (shadow models, traitement des signaux ...) et ce qui a trait au coeur de la technique d'extraction (e.g. LiRA et RMIA ?).

> - On voudrait avoir **une "Model Card" par attaque** (papier, année, coût computationel, model compatibles, données, ...). On l'utiliserait aussi pour la gestion des compatibilités (p. ex Schéma Pydantic).

#### 4.3.2 Réentrainer/finetuner des modèles de référence/shadow

- ART : `art_model.clone_for_refitting()` (⚠️ Est-ce vraiment une réplication parfaite du fit ? A vérifier)
- Leakpro : cloning de model via `mia_handler.get_target_replica()` : l'utilisateur doit fournir un path vers un "blueprint". Le blueprint implémente le modèle (ex : Pytorch),  (example : `/adult_model_preparation.py`)

Remarque : Dans ART le cloning de modèle est fait automatiquement à partir du `TargetModelWrapper`, dans Leakpro on suppose connaitre les paramètres initiaux du modèle, le blueprint (= la classe) et donc on réinstancie hors Wrapper. Dans les 2 cas on suppose un modèle de menace worst-case-scenario avec une copie parfaite de modèle et connaissance de la procédure d'entrainement.

> Un **`train_shadow(dataset)->target_model` (voir `finetune_shadow(dataset, target_model)->target_model`), fourni par l'utilisateur**, rangé en attribut du `wrapped_target_model` le cas échéant. On fait donc l'hypothèse d'avoir la bonne boucle d'entrainement.

#### 4.3.3 Evaluation des attaques

- ART : ad-hoc hors ART
- Leakpro : 
  - `AttackResult` dataclass avec Pred,Label, pred_proba=None, signal_value, threshold=None
  - `MIAResult` class pour process les résultats dans un rapport
- PrivacyGuard : 
  - Calcul du $\epsilon$ maximal (avec CI 95% par boostrap sur les $m$ samples de la technique d'extraction): 
    $$ \epsilon \geq \max \left\{ \ln \left( \frac{TPR_{\tau} - \delta}{FPR_{\tau}} \right), \ln \left( \frac{TNR_{\tau} - \delta}{FNR_{\tau}} \right) \right\} $$

  - *f*-DP : l'attaquant peux choisir les $c$ scores maximums, où les $c/2$ scores min et $c/2$ scores minimums.

> On voudrait aussi une dataclasse comme Leakpro ou un dict, exhaustif par défaut.
> Est-ce qu'on veut l'analogie scikit-learn `myattack.score(X,y)` ?
> Aussi, comment faire en reconstruction, AIA ? Peut-on se ramener au cas des MIA ? <!-- TODO voir ART/LeakPro -->



#### 4.3.4 Evaluation des attaques : l'exemple des LLMs ⚠️

En MIA : 

  - matching exact des séquences de Token <!-- ⚠️ MIMIR/5 Revisiting Membership https://arxiv.org/pdf/2402.07841 -->

En Reconstruction :

  - Fuzzy matching reconstruction-échantillons d'entraineemnt à choisir pour calculer les métriques d'attaques (cf PrivacyGuard, Measuring memorization in language models via probabilistic extraction)
  - Bonus/inspirations pour plus tard : Tâches annexes :
    - Complétion de prompt
    - PII : sous ensemble des données de reconstruction identifiantes (mail, tokens, mot de passe) <!-- https://arxiv.org/pdf/2405.05990 -->


#### 4.3.5 Paramétrisation des attaques

- LeakPro : `AttackConfig(BaseModel)` : Schéma Pydantic 
- ART : attributs (listés dans l'attriburt `attack_params`)

> Préférer LeakPro (schéma pydantic)


### 4.4. Gestion des compatibilités et implications en terme de modèle de menace

#### 4.4.1 Check de compatibilité à l'instanciation de la technique d'extraction

- ART : 
  - `mia_attack._check_params()` par analogie avec scikit-learn vérifie que des Mixin sont present (`ClassifierMixin not in type(self.attack_model).__mro__`)
  - A noter que n'est pas utilisé l'attribut de la technique d'extraction : `_estimator_requirements = (BaseEstimator, ClassifierMixin, ClassGradientsMixin)`
  - la technique d'extraction vérifie la compatibilité entre le type d'estimateur (classifier/regressor) mis en attribut et le signal d'extraction (en entrée de la technique d'extraction)
- LeakPro : Pas de validation ? (A part basique au loading des data/modèle ?) <!-- TODO : à vérifier -->

Remarque : LeakPro laisse moins de liberté à l'utilisateur, et semble donc faire moins de validations en conséquence.

> Il faudrait vérifier les points suivants, on pourra fournir d'ailleurs une fonction `get_possible_attacks(target_model, dataset_attack_fit)`. 

- Compatibilité **Données - Données**
  - Entre données vues au `fit` et `predict` d'une attaque
- Compatibilité **Modèle - Données**
  - Modalité des données 
  - Dimension des données
- Compatibilité **Modèle - Attaque**
  - Autres contraintes : certaines attaques sont spécifiques pour des modèles (ex: LLM)
  - Compatibilité en fonction du preprocessing du TargetModelWrapper ? TODO cela peut-il arriver ? (e.g. Pad/trunc) avec attaque si pertinent ?
- Compatibilité **Modèle de menace entre requirements d'une attaque et modèle de menace effectif** (impliqué par les inputs target_model & data)
  - Vérifier `effective_threat_model >= attack_requirement_threat_model` (TODO a typer ? Rajouter une raltion d'ordre ?)
    - apriori data knowledge >= apriori data knowledge attack requirement. En pratique, cela voudrait dire que `I_attack_fit` ne doit pas être None si requis par la technique d'extraction, voir doit avoir un certain nombre de membres/non-membres pour être considéré suffisant.
    - apriori model knowledge >= apriori model knowledge attack requirement. En pratique, cela voudrait dire que `train_shadow` et `eval` des target modèles peuvent êtres requis par la technique d'extraction, voir `generate`, `finetune` dans le cas des LLMs
    - accès modèle >= accès model attack requirement. En pratique, cela veut dire que certaines méthodes doivent être accessibles dans le `TargetModelWrapper` pour la technique d'extraction.
    - Bonus : notion de budget computationel ? 





## 5. Abstraction posées



Pour résumer il s'agira : 

- de constuire des interfaces pour l'accès aux modèles via des enrobeurs de modèles
- de gérer les données / iterateurs sur données de façon la plus agnostique possible
- de gérer RAM/GPU, notamment sur la parallélisation des shadow models
- d'uniformiser le + possible les techniques d'extraction
- de faciliter l'installation / l'utilisation / la reproductibilité


### Entrées utilisateur

(cf Annex V pour des exemples d'attaques)

- Obligatoire : 
  - classe `TargetModel`
  - `target_model` de classe `TargetModel`
  - classe `WrappedTargetModel` connue/spécifiée par l'utilisateur pour enrober `TargetModel`
  - classe `Dataset`
  - `dataset_audit` de classe `Dataset`
- Optionnel : 
  - `dataset_attack_fit` de classe `Dataset` le cas échéant
  - (Shadow Models) Boucles d'entrainement et d'inférence :`train_shadow`, `finetune_shadow` (et hyperparamètres associés, potentiellement cachés dedans), `eval`, le cas échéant
  - (Shadow Models, get_loss) `CustomLoss`, le cas échéant
  - (Target Model Instrumentation) `finetune()`, `generate()`, avec accès via le `WrappedTargetModel` adapté au reference, le cas échéant

⚠️ Potentiellement le `TargetModel` est juste une BDD (signaux pré-calculés) ou une API (online query). Cela devrait être géré par `WrappedTargetModel` avec interface commune.


### Choix sur entrées utilisateurs : enjeu d'avoir les bons interfaces sur des modèles et données spécifiques utilisateurs.

- `Dataset` : (Avoir si possible un standard commun, par ex pytorch dataset ? Ou un standard par modalité ? Puis se rammener à ce cas la ?)
  - `OnDiskDataset` vs `MemoryDataset`, apriori agnostique à la modalité (en metadonnée ?), qui retourne (x,y)
  - (⚠️ Texte n'a pas de y, antiicper aussi vidéo, audio ...)

> - **Question : y-a-t-il besoin de typer où l'on peut s'en sortir sans ? Est-ce qu'on veut gérer plein de cas de figures (np.ndarray, listes ...) ou alors contraindre l'utilisateur à utiliser le format adapté ?**
> - Proposition : Paname.Dataset, avec la possibilité pour l'utilisateur d'instancier son propore paname.Dataset pour les cas complexe + Gestion des types classiques (np.ndarray, list de textes, datasets.Dataset) qui sont transformés en interne.

- L'utilisateur instancie un dataloader pour itérer sur le dataset

- `WrappedTargetModel` (Mixins spécifiques pour clarifier (cf LeakPro, MIMIR))
  - Choix du wrapper/mixin accès modèles (signaux d'attaques) (ou à défaut écriture)
  - Choix du wrapper/mixin d'instrumentation modèle (Adapter ?) (ou à défaut écriture)
  - `train_shadow`, `eval` peuvent être fournis comme des fonctions, rajoutées au modèle wrappé d'instrumentation si pertinent.

> ⚠️ Prévoir le cas où on sort du cadre (e.g. classes pré-établies) et laisser la possibilité à l'utilisateur d'instancier son modèle quand même ? Si il écrit lui-même son interfaçage ? (Il sera difficile d'anticiper toutes les instrumentations modèles possibles).


### Gestion des compatibilités et modèles de menace

Modèle de menace (simplifié) : 

  - Model access : **Open Weight / Closed Weight** -> en fonction du wrapper/mixin choisi et/ou du check des méthodes disponibles dans le wrapper
  - Model instrumentation : retraining or finetuning : **possible / not possible** -> en fonction de si `train_shadow`, `finetune_shadow`, `eval` fournis ou pas
  - A-priori on Data : **Dataset with membership / Dataset without membership / No Dataset** -> en fonction de si indicatrice d'appartenance fournie dans le fit ou pas.

❌ Non géré apriori : budget computational, caractérisation ID/OOD pour $\Pi{pop}$


> - Pour les compatibilité modèles, **faire des checks de type de modèle à runtime**. Par exemple certaines attaques très génériques (LOSS), mais d'autres attaques LLMs avec besoin d'accès finetuning/génération. 

- 💡 On pourrait aussi utiliser des protocoles pour les besoins des attaques pour un peu plus de flexibilité. Sinon un typage OR ? Soit une classe abstraite prédéfinie, soit un objet qui se conforme au protocole ? Mais est-ce trop compliqué ?


### Diagramme de classes pour l'enrobage de modèles (interface pour accès signaux modèle & instrumentation modèle)

```mermaid
classDiagram
    direction TB


    namespace BackEnd {
      class Pytorch
      class Scikit-learn
    }

    class PytorchImageClassifier  {
    }



    Pytorch <|-- PytorchImageClassifier
    TargetModelWrapper <|-- PytorchImageClassifier
    OpenWeightsMixin <|-- PytorchImageClassifier

    class ScikitLearnRandomForest  {
    }

    Scikit-learn <|-- ScikitLearnRandomForest
    TargetModelWrapper <|-- ScikitLearnRandomForest
    ClosedWeightsMixin <|-- ScikitLearnRandomForest


    namespace ModelAccess {

        class ClosedWeightsMixin{
          <<interface>>
          +get_loss(sample_x, sample_y) -> np.ndarray
          +get_logits(sample_x) -> np.ndarray
          +get_probabilities(sample_x) -> np.ndarray
        }

        class OpenWeightsMixin{
          <<interface>>
          +get_activations(sample_x) -> List[np.ndarray]
          +get_gradient(sample_x, sample_y) -> List[np.ndarray]
        }

    }

    ClosedWeightsMixin <|-- OpenWeightsMixin
    %% OpenWeightsMixin <|-- PytorchModel

    


    namespace ModelInstrumentationInterface {
      class TargetModelWrapper {
          <<interface>>
          -trainer: Optional
          -evaluator: Optional
          -_check_params()
          -_check_input_data(sample_x,sample_y) # assert modality compatibility
          -_preprocess_input_data(sample_x,sample_y) #e.g. tokenize, scale
          +train_shadow(dataloader) # Défaut ou passé par l'utilisateur ?
          +eval(dataloader) # Défaut ou passé par l'utilisateur ?
      }

          class LLM {
        <<interface>>
        +tokenizer
        +generate() str
      }

    
      class FinetunableLLM {
        <<interface>>
        +finetuner
        +finetune(dataloader)
        %% # e.g. used for SPV-MIA (https://github.com/tsinghua-fib-lab/ANeurIPS2024_SPV-MIA)
      }

      class LLMAPI {
        <<interface>>
        +api_calls
        +api_token_counter
      }

    }

    %% class PytorchModel {
    %%     <<abstract>>
    %% }



    
    class HuggingfaceCLM {
        +huggingface_model
    }

    OpenWeightsMixin <|-- HuggingfaceCLM



    class LLMAPI_OpenAI

    LLM <|-- FinetubableLLM 
    FinetubableLLM <|-- HuggingfaceCLM 



    TargetModelWrapper <|-- LLM
    LLM <|-- LLMAPI

    LLMAPI <|-- LLMAPI_OpenAI


    ClosedWeightsMixin <|-- LLMAPI

    %% TargetModelWrapper <|-- PytorchModel
    %% PytorchModel <|-- HuggingfaceCLM
```

⚠️ Est-ce qu'on pourrait utiliser la librairie huggingface pour les interfaces de modèles ML ? (tâches ML déjà catégorisées).


### Architecture dataset, attaques, signaux

```mermaid
classDiagram
    direction LR

    namespace Signals {

      class Signal {
          <<abstract>>
          Computes signals from model raw outputs
          -_get_model_output(model, dataloader) -> np.ndarray, np.ndarray
      }
      class ModelLogit {
        +__call__(model, dataloader) -> np.ndarray
      }
      
    }

    Signal <|-- ModelLogit

    namespace Input Data {

      class Dataset {
        <<abstract>>
        type: Literal[Tabular, Image, Text]
      }
    }

  namespace Attacks {

    class AbstractMIA {
        <<interface>>
        -is_fitted: bool
        +fit(dataloader,I)
        +predict(dataloader)
        +score(dataloader, I)
        +calibrate_mia_threshold(dataloader, I)
    }

    class LikelihoodRatioBasedMIA {
        <<abstract>>
    }
    class AttackModelMIA{
    }
  }

    AbstractMIA <|-- LikelihoodRatioBasedMIA
    AbstractMIA <|-- AttackModelMIA
    LikelihoodRatioBasedMIA <|-- LiRA
    LikelihoodRatioBasedMIA <|-- RMIA


```


### Points à clarifier 

- Preprocessing des données dans 
  - Dataset
  - WrappedTargetModel
  - Technique d'extraction ?

- Check de compatibilité des données d'entrée

- Check de compatibilité modèle/attaque
  - Mixin 
  - Autoriser aussi une approche protocole pour la flexibilité d'ajouter un enrobeur de modèle custom ?

- Les fit/predict d'attaques (et donc les classes Signaux) prennent-ils en entrée des datasets ou des dataloader ? 
  - Dataloader : doit être fourni par l'utilisatuer
  - Dataset : un dataloader doit être supposé

- Threat Model

<details><summary>Threat Model Dataclass proposition</summary>



- Create a `ThreatModel` dataclass:

```python
  @dataclass
  class ThreatModel:
    model_access: ModelAccess  # Literal[OpenWeights, ClosedWeights]
    data_knowledge: DataKnowledge  # Literal[OOD, CONNEX, ID] 
    model_knowledge: ModelKnowledge # Literal[OpenSource, ClosedSource] (architecture, model training procedure) OpenSource => can_train_shadow
    computational_budget: Optional[ComputationalBudget]

    def is_compatible(self, threat_model: ThreatModel)
      pass
```

</details>




## Steps anticipées  (7-12 semaines)



  **I Initialisation (1 jour)**

  - Initialisation projet Git / structure / standard de code
  - CI
  - Planification des issues dans Gitlab (& futurs tests fonctionnels associés ?)

  **II Structure et premiers exemples concrets (1-2 semaine)**

  - abstractions & interfaces
  - 2 attaques MIA simples
    - attaque sur signal directement : loss, gradient => signals
    - reference model attack (1 shadow) => train_shadow
  - 3 modèles simples : 
    - scikit-learn classifier
    - pytorch image classifier
    - LLM tiny 
  - Notebooks pour ces cas d'usages simples

  > Question : les interfaces MIA/TargetModelWrapper sont-elles pertinentes ?
  > Question : les compatibilité sont-elles gérées ?
  > Question : que demande-t-on à l'utilisateur ? Est-ce raisonnable ? Si l'on demande trop, comment penser le code pour réduire au max le poids côté utilisateur pour auditer son modèle ? (Surtout ce problème d'Adapters/Intefaçage finalement).

  **III Extension 1 (MIA avancé) (1-2 semaines)**

  - module de métriques MIA
  - Extension attaques
    - MIA avancé shadow_models utils (rmia, lira, ...)
  - Extension modèles
    - Accès API
    - Par fichiers ? Autre protocole ? (Si pertinent ?)

  > Question : notre structure est-elle facilement/suffisamment extensible ?
  >
  >  - Rajout de TargetModelWrapper (backend, accès)
  >  - Rajout de MIA
  >  - Rajout de Dataset/Modalités de données/Augmentations

  **IV Exension 2 (reconstruction & AIA simple) (2-3 semaines)**

  - Extension attaques
    - premieres attaques de : reconstruction, AIA. (dans la mesure du possible mais sera peut être trop long)
  - module de métrique reconstruction, AIA

  > Question : notre structure est-elle facilement/suffisamment extensible, à d'autres tâches d'audit par inférence ?

  **IV Exension 3 (optionnel) (2-3 semaines)**

  - Extension attaques
    - veut-on faire du PII ? (connexe MIA, pertinent pour LLMs)
  - Extension modèles
    - Par fichiers ? Autre protocole ? (Si pertinent ?)
  - Extension couverture de librairies connexes (si pertinent)
    - Peut-on construire des adapters sur 
      - LeakPro ?
      - MIMIR ?
      - Des papiers de recherche pertinent qu'on ne veut pas forcément complètement réimplémenter from scratch ?

  > Question : limites de flexibilité de notre architecture (autres tâches non anticipées comme PII, protocole échange fichier, adapters sur autres librairies)

  **V Consolidation (1-2 semaines)**

  - runner command line
  - Doc avec MkDocs
  - Comment contribuer
  - Couverture des tests suffisante

  > Question : notre code est-il suffisamment pratique pour être utilisé ? Pour donner lieu à des contributions ? Pour faciliter la recherche en audit d'naonymat des modèles ?

--> Puis faire essayer et adapter avec les premiers retours !!!




```mermaid
graph TD
    subgraph PhaseI [Initialisation]
        Initialisation["I. Initialisation Projet (structure, CI, issues)"]
    end

    subgraph PhaseII [Structure & POCs]

        
        
        Interfaces["II.1 Définir les Interfaces Clés (MIA, Wrapped Models, Signaux)"]

        subgraph FirstModels["Premiers modeles wrappés"]
            Sklearn
            HuggingfaceLLM
            PytorchImageClassifier
        end

        subgraph FirstMIAAttacks["Premieres MIA"]
            Mock
            Loss
            Gradient
            ReferenceModel
        end

        Initialisation --> Interfaces
        Interfaces --> FirstModels
        Interfaces --> FirstMIAAttacks
        
        Loss --> sklearnexample 
        Sklearn --> sklearnexample 
        Gradient --> pytorchexample 
        PytorchImageClassifier --> pytorchexample 
        ReferenceModel --> llmexample 
        HuggingfaceLLM --> llmexample 
        
        subgraph PoCs
            sklearnexample["Exemple : Wrapper SK-learn + MIA LOSS <br> (test et notebook)"]
            pytorchexample["Exemple : Wrapper PyTorch + MIA LossGradientNorm  <br> (test et notebook)"]
            llmexample["Exemple : Wrapper LLM + MIA Réf. Model <br> (test et notebook)"]
        end
    end

    PhaseII --> MetriquesMIA
    llmexample --> ShadowUtils
    llmexample --> WrapperAPI
    ShadowUtils --> RMIALIRA
    llmexample --> NeighboorhoodAttack

    subgraph PhaseIII [MIA Avancé, explorer les possibles besoins d'accès et instrumentation modèle]
        MetriquesMIA[Métriques MIA]
        ShadowUtils[Utilitaires Shadow Models]
        RMIALIRA[Implémenter RMIA/LiRA]
        WrapperAPI["Wrapper pour API (ex OpenAI)"]
        NeighboorhoodAttack
        ListerBesoinAcces["(Théorie/doc) <br> Liste exhaustive des besoins d'accès modèle"]
        AutresMIAs
    end

    
    subgraph PhaseIV [Reconstruction et AIA]
        InterfaceAIAReconstruction[Interfaces AIA/Reconstruction]
        Reconstruction[Reconstruction]
        AIA[AIA]
        MetriquesAIAReconstruction[Métriques AIA/Reconstruction]
    end

    PhaseII ---> PhaseIV

    ListerBesoinAcces --> NeighboorhoodAttack
    ListerBesoinAcces --> AutresMIAs

    InterfaceAIAReconstruction --> Reconstruction
    InterfaceAIAReconstruction --> AIA
    AIA --> MetriquesAIAReconstruction
    Reconstruction --> MetriquesAIAReconstruction

    subgraph PhaseV [Consolidation]
        N[V. Consolidation : Tests, Docs, CLI]
    end

    PhaseIV --> PhaseV
    PhaseIII --> PhaseV

    PhaseV -..-> PhaseBonus



    subgraph PhaseBonus [Bonus]
        

        subgraph Extension sur les tâches
            PII
        end

        subgraph Adapters
            MIMIR
            Leakpro
        end
    end

```

  TODO GANTT plus précis et qu'est-ce qui est parallélisable ? En unité de temps développeur ?


⚠️ TODO si validé mettre les issues et dépendances associées dans Gitlab (Bonus : générer le mermaid à partir des Gitlab issues directement)




# Annexes

## Annex I : Détails sur les modèles de menace

> On pourra types les différences dimensions de modèle de menace, et si pertinent construire une relation d'ordre sur chaque dimension pour pouvoir avoir une  relation d'ordre sur les modèles de menace, à utiliser pour vérifier la compatibilité entre une attaque (et son modèle de menace minimal associé) et le modèle de menace effectif implique par les entrées utilisateurs.

- 3 dimensions identifiées : 
  - **Accès au modèle cible** BlackBox (Closed Weights), WhiteBox (Closed Weights)
  - **Connaissance a-priori de l'attaquant** (pour construire des modèles de référence/shadow) : 
    - **Connaissances a-priori sur les données d'entrainement** (distribution, taille, annotations, vrai sous-échantillongs member/non-membres ...)
      - $\Pi_{OOD}$ : Out of distribution, biais connu avec les données d'entrainement (par exemple date de publication pour du texte cf MIMIR ).
      - $\Pi_{Connex}$ : Distribution connexe, par exemple données liées à un autre dataset sur une même tâche ML.
      - $\Pi_{ID}$ : Même distribution que les données d'entrainement
    - **Connaissances a-priori sur le modèle**
      - Connaissances sur la procédure d'entrainement (epochs, lr scheduling, augmentations, loss function, optimizer, regularisation, initialisation des poids ...)
      - Connaissance sur l'architecture du modèle (taille, backbone, ensemble de modèles ...)
  - **Ressources à disposition de l'attaquant** 
    - budget computationel (réentrainement de modèle référence/shadow)
    - budget de query de target model, rate limit
    - budget d'annotation (en apprentissage supervisé, potentiellement effectuée avec des pseudo-labels en utilisant le modèle cible)

- Une combinatoire possible, on peut choisir 4 modèles de menace à prioriser pour des exemples : Par ordre de priorité (TODO à confirmer avec l'ANSSI)
  - Worst case scenario : Open Weight + Open Source : Huggingface (❗ Si attaque non fonctionelle, pas besoin d'aller dans des modèles de menaces moins forts)
  - Best case scenario : Closed Weight + Closed Source : BlackBox online Audit d'un système IA
  - Medium scenario : Closed Weight + Open Source  Reverse-engineering using technical report (LLM privé)
  - Medium scenario : Open Weight + Closed Source : Huggingface, vol de modèle propriétaire (modèle sur FPGA), modèle on premise

Par exemple pour 
<span style="color:#9f9">
**RMIA**
</span>
(hors ressources attaquant qui dépendra du modèle):


```mermaid
%% peut-être le diagramme originel iPoP est-il plus clair ici pour représenter les dimensions d'une attaque (notamment dimensions du modèle de menace)

flowchart TB

  subgraph Ressources attaquant
    direction BT

    ComputingRessources["Budget computationnel <br> (GPU, cluster)"]
    BudgetAnnotation["Budget <br> d'annotation"]
    BudgetModelQuery["Budget Target <br> model query"]

  end

  subgraph ModelSignal ["Accès modèle cible"]
    direction BT

    BlackBox --> WhiteBox
    subgraph BlackBox ["Black Box (Closed Weight)"]
      direction LR

      LabelOnly["Label only"]
      Logits["Logits"]:::CurrentAttack
      LabelOnly --> Logits
    end
    subgraph WhiteBox ["White Box (Open Weight)"]
      Gradients
      Activations
    end
  end



  subgraph AttackerKnowledge["Connaissances attaquant"]
    direction BT

    subgraph AprioriKnowledge ["Connaissances données d'entrainement"]
      direction BT  
      
      subgraph PiPop["Distribution de données "]
        direction LR
        
        
        subgraph IDDistribution["In Distribution"]
          PiPopID["$$\Pi_{ID}$$"]:::CurrentAttack
        end

        subgraph OODDistribution["Out of distribution"]
          PiPopOOD["$$\Pi_{OOD}$$"]
        end

        subgraph ConnexDistribution["Connexe (ex: iso tâche ML)"]
          PiPopConnex["$$\Pi_{Connex}$$"]
        end

        PiPopOOD --> PiPopConnex
        PiPopConnex --> PiPopID
      end

      

      subgraph DataExamples["Exemples membres/non-membres"]
        Pimembernonmember["$$(X_{member}, X_{nonmember})$$"]
      end

      PiPop --> DataExamples
    end

    subgraph ModelAccess ["Connaissance paramètres d'entrainement"]
    direction TB
    
      Architecture["Architecture <br> (backbone, ...)"]:::CurrentAttack

      subgraph Training ["Procédure d'entrainement"]
        direction BT
        Hyperparameters["Hyperparamètres <br> (lr, loss, ...)"]:::CurrentAttack
        TrainingLoop["Boucle d'entrainement/fine-tuning"]:::CurrentAttack

        Hyperparameters --> TrainingLoop
      end
    end


  end

  classDef CurrentAttack fill:#9f9,color:black
```


## Annex II : Construction de TargetModelWrapper adapters de LeakPro

[leakpro_mermaid_overview.md](leakpro_mermaid_overview.md)

## Annex III : Comparaison LeakPro vs ART

**Synthèse : ART vs LeakPro**

|                                      | **ART**                          | **LeakPro**                     | **Paname**                                        |
| ------------------------------------ | -------------------------------- | ------------------------------- | ------------------------------------------------- |
| **Backend**                          | PyTorch, Scikit-learn, Keras, Tf | PyTorch                         | PyTorch, HuggingfaceLLM, Scikit-learn, Agnostic ? |
| **Modalité**                         | ⚠️ Tabular, Image                 | ✅ Tabular, Image, Text          |                                                   |
| **Tâche : Classification**           | ✅                                | ✅                               |                                                   |
| **Tâche : Régression**               | ✅                                | ❌                               |                                                   |
| **Tâche : Génération**               | ❌                                | ❌                               |                                                   |
| **Proxy model training/eval**        | ⚠️ TargetModelWrapper() (Défaut)  | ✅ InputHandler() (User defined) | Gérer les deux cas ? (défaut et utilisateur)      |
| **Dataset**                          | `(X,y)`                          | `UserDataset` iterator          |                                                   |
| **Typage des signaux**               | ❌                                | ✅ `Signal`                      |                                                   |
| **Wrapper de modele**                | Backend x Signal x Tâche         | Signal (PyTorch)                |                                                   |
| **Hyperparameter opt**               | ❌                                | ✅ Optuna                        |                                                   |
| **High level config**                | ❌                                | ✅ `audit.yaml`                  |                                                   |
| **Low level attack instrumentation** | ✅ `fit()` `infer()`              | ⚠️ Pas prévu pour                | Instrumenter LeakPro avec des Adapters ?          |
| **Attaques implémentées**            | ⚠️ Legacy                         | ✅ SoTA                          |                                                   |


#### Se reposer seulement sur ART : Non

- Plus de développement d'attaques par inférence
- Dette technique des attaques, estimateurs (~2020)
- Pas de couverture LLM
- ne gère pas des training loop/paramètres différents pour les shadow/reference model
- gestion des données d'entrée à repenser (ART est orienté scikit-learn avec jeu de données de petites tailles)
- non pensé pour les MIA (scope large)
- signatures de fonctions non satisfaisantes

**De façon générale : une implémentation from scratch/ART épuré permettrait d'adapter la modularité du code aux cas d'usage et hypothèses que l'on souhaite couvrir**

#### Se reposer seulement sur LeakPro : Non

- Cas d'usage plus réduit que le notre (iso dataset fit/eval) -> TODO a adapter en mergeant des datasets ?
- Pas d'efforts de factorisation d'attaque (même par MIA) : 1 attaque = 1 file
- Pas d'instanciation facile d'une attaque, il faut passer par le fichier de config assez lourd et les sauvegardes modèles / données
- Pas (encore) de couverture LLM


## Annex IV : API pour audit boite noire 

- LLMs
  - Free LLMs APIs : https://github.com/cheahjs/free-llm-api-resources
  - Open commercial LLMs : https://github.com/eugeneyan/open-llms
  - Private LLMs APIs
- Image Understanding (Zero-sshot)
  - Private : 
    - https://cloud.google.com/vision
    - https://platform.openai.com/docs/guides/images-vision?api-mode=responses



## Annex V : Exemples d'attaques en MIA



Inputs : 

- `dataset`
- `wrapped_target_model`
- ModelAttackSignal (typically loss, logit)


**Attack Model MIA with Shadow Models**

Need additional inputs : 

- `fit()`
- `clone_for_refitting()`
- `resampling_method` (ex: KFold) : Shadow Model utils ?

```python
class AttackModelMIA:

  def __init__(target_model):
    self.target_model = target_model
    self.classif_model = MyClassifModel()
    self._is_fitted = False

  def fit(self, dataset):

    # Get resampling indices for shadow models
    from sklearn.model_selection import KFold
    kf = KFold(n_splits=N_SHADOW)
    shadow_indices = [(in_idx, out_idx) for (train, test) in kf.split(np.arange(len(dataset)))]

    # Train shadow models
    shadow_models = []
      for i, (in_idx, out_idx) in enumerate(shadow_indices):
        dataloader_in = dataloader(dataset.subset(in_idx))
        shadow_model = wrapped_target_model.clone_for_refitting()
        shadow_model.fit(dataloader_in)

    # Transform to classification problem (our previous compute_features)
    signals_in = [ModelAttackSignal(shadow_model, dataloader(dataset.subset(in_idx))) for in_idx, _ in shadow_indices]
    signals_out = [ModelAttackSignal(shadow_model, dataloader(dataset.subset(out_idx))) for out_idx, _ in shadow_indices]


    self.classif_model.reset()
    self.classif_model.fit(signals_in+signals_out, [1]*len(signals_in)+[0]*len(signals_out))

    self._is_fitted = True

  def predict(self, dataset) -> np.ndarray:

    signals = ModelAttackSignal(self.target_model, dataloader(dataset))

    return self.classif_model(signals)

```


**Reference model attack on Loss for LLM**

In this case while theoretically possible, retraining shadow models is too costly, so an example is to fallback to 1, pre-trained, reference model.

Question : is this a subtype of attack model MIA ? 

- With a signal that is loss minus reference model loss ?
- Possibly without fit phase ?

```python
class ReferenceModelMIA:

  def __init__(target_model, reference_model_name, tokenizer_args):
    self.target_model = target_model
    self.reference_model = load_model_from_name(reference_model_name)
    self.tokenizer = get_auto_tokenizer(target_model, tokenizer_args)
    self._is_fitted = True
    self._check_params()

  def fit(self, dataset)
    pass

  def predict(self, dataset)

    # Compute signals for target & reference
    signals_target_model = ModelAttackSignal(self.target_model, dataloader(dataset)) # /!\ Needs tokenizer as well !!!
    signals_reference_model = ModelAttackSignal(self.target_model, dataloader(dataset)) # /!\ Needs tokenizer as well !!!

    # Target - reference
    signals = signals_target_model - signals_reference_model

    return signals

  def _check_params():
    # Assess same tokenizer for reference and target
    assert self.tokenizer = get_auto_tokenizer(self.reference_model)
```


**RMIA**

cf https://arxiv.org/pdf/2312.03262 p16

```python
class OnlineRMIA:

  def __init__(target_model, n_shadow):
    self.target_model = target_model
    self.n_shadow = n_shadow
    self.gamma = 1
    self._is_fitted = False
    self._check_params()

  def _compute_ratio(self, target_model, reference_models, dataset):
    """TODO : can we compute on other signals that ModelLogits ? Then do we need to resort to the gaussian version of Likelihood Ratio (B.3) instead of the easiest label-logit (B.2) ?"""

  def fit(self, dataset_pop)

    # Train shadow models, special resampling with each sample in half of models
    shadow_models = ShadowModelUtils().train_balanced(dataset_pop, n_shadow)

    # Subsample z (deterministic or not ?)
    self.dataset_z = ShadowModelUtils().subsample(dataset_pop)

    # Compute z ratio
    self.ratio_z = self._compute_ratio(self.target_model, self.shadow_models, self.dataset_z)

  def _predict_sample(self, sample_x)

    shadow_models_in = ShadowModelUtils().train_balanced(dataset_pop+sample_x, n_shadow)

    self.ratio_x = self._compute_ratio(self.target_model, self.shadow_models_in, self.dataset_z)

    # Compute signal
    score_mia = np.mean((self.ratio_x / self.ratio_z) >= self.gamma)

    return score_mia

  def predict(self, dataset):
    [self._predict_sample(sample_x) for sample_x in dataloader(dataset)]

  def _check_params():
    pass
```

```

```