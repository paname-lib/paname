<!--
# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT
-->

# Paname Architecture Issues

- Attacks --> Abstract MIA according to interface
  - MIA Signal Decoupling signal aquisition from attack logic
  - Pydantic class for MIA (threat model/metadata, attack settings)
  - Assess compatibilities between attacks & models (via signal requirements ?)
- Signals
  - Signal specific class ? (e.g. for gradient, activations not simple tensors)




## Signals Decoupling

### Overview Data Flow Paname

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
        OnlineSignalExtractor["Online Extractor $$S_{on}$$<br/>(RMIA-ON, LoRA)"]:::training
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


### Now that we have signals (TODO) : 

$\bar{x}=P(x)$

- RMIA : $S(\theta, x)$, $S(\hat{\theta}_i, x)$, $S(\theta, Z)$, $S(\hat{\theta}_i, Z)$
- LiRA : $S(\theta, x)$, $S(\hat{\theta}_i, x)$
- SPV-MIA : $S(\theta, x)$, $S(\Phi, x)$, $S(\theta, \bar{x})$, $S(\Phi, \bar{x})$, 



