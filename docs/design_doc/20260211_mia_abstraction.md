<!--
# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT
-->

$\hat{\theta_i}$

# CR 2026-2-11 

Documents : 
- Tableur Attaques & propriétés : https://resana.numerique.gouv.fr/public/perimetre/consulter/1686683?information=46540619

Interface actuelle MIA : (ne devrait pas trop contraindre)
- fit_mia(mia_dataset, dataloader_builder)
- compute_mia_score(mia_dataset, dataloader_builder)
- dataloader_builder : preprocessing + batching

Questions/remarques :

- A priori commencer par des utils pour factoriser entre MIAs le cas échéant
  - Perturbations (e.g. neighbors)

- Souhaite-t-on gérer online ?
  - Pas forcément pour les cas industriels
  - Oui pour les cas académiques

- De façon générale, comment séparer fit & predict pour LiRA/RMIA ?
  - offline -> fit (fit_mia) entraine les shadow models
  - online -> predict (compute_mia_score) entraine les shadow models
    - pourrait-être un fit_predict
    - besoin du dataset de population pour réentrainement (+ trainer) : en attribut

- Remise en cause du preprocessing hors SignalExtractor
  - Prendre plutot en entrées les données brutes, et preprocess/batch dans le SignalExtractor
    - Sample, batch ou dataset ici ?
  - Pour :  
    - La norme pour le texte
    - Plus cohérent avec le cas API
    - Pas besoin des données tokenizés intermédiaires à priori pour l'attaque
  - Contre : 
    - L'utilisateur ne peut pas reprendre son dataloader tel quel le cas échéant



















# Paname Architecture Issues

- Attacks --> Abstract MIA according to interface
  - MIA Signal Decoupling signal aquisition from attack logic
  - Pydantic class for MIA (threat model/metadata, attack settings)
  - Assess compatibilities between attacks & models (via signal requirements ?)
- Signals
  - Signal specific class ? (e.g. for gradient, activations not simple tensors)




## Signals Decoupling

### Overview Data Flow Paname




### Criterias for abstraction : 

- Which Signal ?
  - Model Specific ? (e.g. Perplexity)
  - Shadow Models
    - OFF : full/intermediate/minimal
    - ON : full + dataset at inference too
  - Reference Model
    - Pre-trained
    - Trained/Fine-tuned
  - Perturbation ? : Neighborhood
  - MIA Score
    - probability score (initial threshold 0.5)
    - likelihood_ratio
    - metric / difference of metric
  - HPO / Calibration
    - Shadow Model parameters (n_shadow, N ...)
    - end-of-chain (cheap) parameters : 
      - attack model hyperparameters
      - RMIA ($\alpha$, $\beta$)


### Now that we have signals (TODO) : 

$\bar{x}=P(x)$

- RMIA : $S(\theta, x)$, $S(\hat{\theta}_i, x)$, $S(\theta, Z)$, $S(\hat{\theta}_i, Z)$
- LiRA : $S(\theta, x)$, $S(\hat{\theta}_i, x)$
- SPV-MIA : $S(\theta, x)$, $S(\Phi, x)$, $S(\theta, \bar{x})$, $S(\Phi, \bar{x})$, 



# With LoRA

```mermaid

---
title: Signal computation for MIAs
---

flowchart TD

    

    %% --- STYLING ---
    classDef data fill:#fff3e0,stroke:#e65100,stroke-width:2px;
    classDef perturb fill:#ffcc80,stroke:#e65100,stroke-width:2px,stroke-dasharray: 5 5;
    classDef model fill:#e1bee7,stroke:#4a148c,stroke-width:2px;
    classDef computation fill:#b2dfdb,stroke:#004d40,stroke-width:2px;
    classDef training fill:#ffab91,stroke:#d84315,stroke-width:2px;
    classDef factory fill:#fafafa,stroke:#ccc,stroke-width:1px,stroke-dasharray: 3 3;

    %% --- DATA LOADING ---
    subgraph DataLoader ["Data Loader"]
        direction TB
        
        subgraph Data ["Raw Data Sources"]
            X[("Target Dataset $$X$$")]:::data
            Z[("Population Dataset $$Z$$")]:::data
        end

        Perturbation("Perturbation $$\mathrm{P}(\cdot)$$"):::perturb
        X_perturbed[("Perturbed Data $$\bar{X}$$")]:::data

        %% Logic: X creates neighbors/perturbations
        X -- "Neighbor / RMIA" --> Perturbation
        Perturbation --> X_perturbed
        
        subgraph DataCollator ["Data Collator"]
            Preprocessing["Preprocessing"]:::computation
            Collator["Collator"]:::computation
            Preprocessing --> Collator
        end

        %% Flow: All data goes into the collator
        X --> Preprocessing
        Z --> Preprocessing
        X_perturbed --> Preprocessing
    end

    Batch[("Preprocessed Batch $$B$$")]:::data
    Collator --> Batch

    %% --- MLOPS ---
    subgraph MLOPS ["MLOps part"]
        direction TB
        
        ModelFactory["Model Factory $$M$$"]:::factory
        ModelTrainer["Trainer $$T$$"]:::training
        LoRAAdapterFactory["LoRA Adapter Factory $$L$$"]:::factory

        subgraph Models ["Models"]
            direction TB
            TargetModel["Target Model $$\theta$$"]
            
            subgraph TrainedModels ["Proxy Models"]
                ReferenceModel["Reference Model $$\Phi$$"]
                ShadowModels@{ shape: processes, label: "Shadow Models"}
            end
        end

        %% Factory creates models
        ModelFactory -. "instanciation" .-> TrainedModels
        ModelTrainer -. "training loop" .-> TrainedModels
    end

    %% --- SIGNAL EXTRACTION ---
    subgraph SignalExtractor ["Signal Extractor"]
        direction TB
        OfflineSignalExtractor["Offline Extractor $$S_{off}$$"]:::computation
        OnlineSignalExtractor["Online Extractor $$S_{on}$$<br/>(RMIA-ON)"]:::training
    end

    %% Inputs to Offline Extraction
    TargetModel --> SignalExtractor
    TrainedModels --> SignalExtractor
    Batch --> SignalExtractor

    %% Inputs to Online Extraction (Needs Batch + Adapters + Current Model State)
    %% Batch --> OnlineSignalExtractor

    ModelTrainer -.-> OnlineSignalExtractor
    LoRAAdapterFactory -. "LoRA steps" .-> OnlineSignalExtractor
    ModelFactory -. "RMIA-ON" .-> OnlineSignalExtractor
    %% TargetModel -.-> OnlineSignalExtractor

    %% --- OUTPUT ---
    subgraph Signal ["Signal Output"]
        direction TB
        SignalClass["Signal Wrapper"]:::data
    end

    SignalArray[("np.ndarray<br/>$$S(\theta, P(x))$$")]:::data
    SignalClass --".to_array()"--> SignalArray

    OfflineSignalExtractor --> SignalClass
    OnlineSignalExtractor --> SignalClass

    subgraph Signals
        SignalTargetDatasetTargetModelArray[("<br/>$$S(\theta, X)$$")]:::data
        SignalTargetDatasetReferenceModelArray[("<br/>$$S(\Phi, X)$$")]:::data
        SignalTargetDatasetReferenceModelArray[("<br/>$$S(\Phi, \mathrm{P}(X))$$")]:::data
        SignalTargetDatasetShadowModelArray[("<br/>$$S(\hat{\theta_i}, X)$$")]:::data
        SignalPopDatasetTargetModelArray[("<br/>$$S(\theta, Z)$$")]:::data
        SignalPopDatasetShadowModelArray[("<br/>$$S(\hat{\theta_i}, Z)$$")]:::data
        SignalPerturbedTargetDatasetTargetModelArray[("<br/>$$S(\theta, \mathrm{P}(X))$$")]:::data
    end

    SignalArray --"concat over dataloader"--> Signals
    PrecomputedSignalsShadowModelPool -."get_model_signals()".-> SignalTargetDatasetShadowModelArray
    PrecomputedSignalsShadowModelPool -."get_model_signals()".-> SignalPopDatasetShadowModelArray
```





