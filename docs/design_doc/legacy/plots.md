<!--
# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT
-->

# Overview of Paname components

```mermaid

---
title: Paname - Overview
---

flowchart TB

    ExtractionTechnique

    subgraph ModelAccessAndInstrumentation

        subgraph WrappedTargetModel
            TargetModel
        end

        subgraph ModelSignal
            ModelLogit["ModelLogit.call()"]
            ModelLoss["ModelLoss.call()"]
        end

        subgraph ModelInstrumentation
            trainshadow["train_shadow()"]
            %% generate_text["generate_text()"]
        end

        subgraph WrappedTargetModel
            TargetModel
        end
    end

    subgraph Data
        Dataset
        Dataloader
        Dataset --> Dataloader
    end

    ExtractionTechnique --> WrappedTargetModel
    Dataloader --> ModelLogit
    Dataloader --> ModelLoss
    Dataloader --> trainshadow
    %% Dataloader --> generate_text

    WrappedTargetModel --> ModelLogit
    WrappedTargetModel --> ModelLoss
    WrappedTargetModel --> trainshadow
    %% WrappedTargetModel --> generate_text

    trainshadow -..-> WrappedTargetModel

    ModelLogit --> nparray["np.ndarray"]
    ModelLoss --> nparray["np.ndarray"]
    %% generate_text --> Text

```

- Check de compatibilités : Modèle/Attaque/Données


# Taches Paname

- /!\ Tests fonctionnels à anticiper
  - Accès complet (cas académique)
  - Accès minimal (cas pratique avec industriel)
    - Ex: signaux d'entrée/sortie de modèle seulement
  - Cas intermédiaires

```mermaid

flowchart TB

    Initialisation
    MockMIA
    PoCMIA 

    subgraph MIA
        MIACompatibility["Threat models"]
        MIAInstrumentation["Instrumentation (train_shadow (GPU), ...)"]
        MIAMetrics
    end

    subgraph Coverage
        ModelWrapperCoverage["ModelWrapper Coverage (API, BDD ...)"]
        DatasetCoverage["(Huggingface text, pytorch dataset ...)"]

        subgraph AttackCoverage
            AIA
            Reconstruction
        end

    end


    Initialisation --> MockMIA
    MockMIA --"WorkingAcademicMIA"--> PoCMIA

    


    PoCMIA --> TestMIA
    TestMIA --> MIA
    TestMIA --> AttackCoverage
    TestMIA --> ModelWrapperCoverage
    TestMIA --> DatasetCoverage

```



# Annex : Preprocessing

- Preprocessing : Dataset/ModelWrapper/Attaque ? Comment segmenter une pipeline complète de preprocessing ?

```mermaid

flowchart LR

RawData["Raw data <br> (ex: .png)"]
LoadedData["Loaded data <br> (ex: PIL Image)"]
TransformedData["Transformed data <br> (ex: torch Tensor, resized 256x256)"]
AugmentedData["Augmented data <br> (ex: image rotation)"]
RescaledData["Rescaled Data <br> (ex: 0 mean 1 variance normalization)"]
ModelInput

RawData --> LoadedData
LoadedData --> TransformedData
TransformedData --> AugmentedData
TransformedData --> RescaledData
RescaledData --> ModelInput
AugmentedData --> ModelInput

```