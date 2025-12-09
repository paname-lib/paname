---
title: Paname python lib
author: PEReN
#date: dd/mm/2025  # today by default

transition: fade-out
fonts: # cf. https://sli.dev/custom/fonts.html
  sans: Marianne
  serif: Spectral
theme: frankfurt
mdc: true  # cf. https://sli.dev/features/mdc
drawings:
  persist: false  # cf. https://sli.dev/guide/drawing.html#persist-drawings
# for code blocks
highlighter: shiki
lineNumbers: true

# Gestion du temps --> passer `?time=MIN` en query-string
addons:
  - slidev-addon-rabbit
rabbit:
  slideNum: false

class: text-center
hideInToc: true
---

<style>
  .slidev-page-1 {
    background-image: url();
    background-size: cover;
    background-position: center;
  }
</style>

<!-- 'https://upload.wikimedia.org/wikipedia/commons/thumb/a/a2/Louvre_Courtyard%2C_Looking_West.jpg/2560px-Louvre_Courtyard%2C_Looking_West.jpg' -->

<gouv-logo-tl width=150 />

<br class="mb-2" />

# PANAME

<br /> Assess conformity of ML models to TGPD 

<br /> ANSSI, CNIL, INRIA, PEReN


<!-- [^dev]: Benh LIEU SONG (Flickr) — Louvre Courtyard, Looking West (CC BY-SA 4.0) -->
<!-- <code-repo-br project="2025-paname/paname" /> -->



---
section: Overview
---

---

# Scripts

```mermaid
flowchart LR


RawData
PreprocessedData
Prediction

Preprocessing
MLModel

RawData --> Preprocessing
Preprocessing --> PreprocessedData
PreprocessedData --> MLModel
MLModel --> Prediction


```


---
section: How to contribute
---




- Current limitation : only 1 reviewer at the same time. For PEReN review set "Raphael"


---
section: Next Steps
---

# Next Steps & Dependencies

- Mermaid diagram in docs/design_doc/development_steps.md (TODO in a dedicated branch ?)
- Updated manually every day


---
src: ../design_doc/development_steps.md
---




---

# Step 1 : Repository initialization

```mermaid
flowchart LR

        subgraph RepoInitPriority["Priority"]
            Squelette:::green
            CI:::green
            #12_Doc-Contribute:::green
            #15_Doc-Readme:::orange
            #16_Doc-TemplateMR&Issues:::orange

        end

        subgraph RepoInitNonPriority["Non-Priority"]
            Docker
            Doc_MkDocs
            #13_License
            #23_How_to_contribute_Video:::yellow
        end

        RepoInitPriority --> RepoInitNonPriority


    %% Define styles
    classDef yellow fill:#FFFF00,stroke:#333,color:#000;
    classDef orange fill:#FFA500,stroke:#333,color:#000;
    classDef green fill:#00FF00,stroke:#333,color:#000;
    classDef purple fill:#800080,stroke:#333,color:#fff;

    WIP:::yellow
    OpenMR["Open MR"]:::orange
    Done:::green
    SpecTechnique["Possible besoin validation spec technique"]:::purple
```

<!-- TODO annimation to bottom -->

---

# Step 2 : Model Wrapper Interface

```mermaid
flowchart TB
 subgraph ModelWrapperInterfacePriority["Priority"]


            subgraph InterfaceDataModel["Interface Model & Data"]
                ModelAccessMixin["#14 Model Access Mixin & 3 base use cases"]:::orange
                AddUseCases["#20 Add use cases"]
                UseCase21["#21 Perplexity with sliding window on CLM"]
                UseCase22["#22 Loss on MLM"]

                ModelAccessMixin --> AddUseCases
                AddUseCases --> UseCase21
                AddUseCases --> UseCase22
            end

            

            subgraph MinimalSignalCoverage["Model signal minimal coverage"]
                Logits
                Prediction["#5 Prediction"]:::yellow
                loss["#14 Loss"]:::orange
            end

        end
        subgraph ModelWrapperInterfaceNonPriority["Non-Priority"]
            
            subgraph ExtendSignalCoverage["Model signal extend coverage"]
                gradients
                SignalList["List required signals"]:::purple
            end


            subgraph ModelWrapperCoverage["Wrapped Model Coverage (if relevant)"]
                ClassicalBackendModelCoverage["Handle natively classical Backends (scikit, torch, hf ...)"]
                SpecificEnv["External model env (.venv, docker ...)"]
                APIModelCoverage["API (Rest ...)"]
                BDDModelCoverage["BDD (Precomputed signalx)"]
                ProductionModelCoverage["Production Model Coverage (ONNX, ...)"]

            ClassicalBackendModelCoverage --> SpecificEnv

            end
            


            subgraph DataHandlingCoverage["Dataset/Dalaloader handling coverage"]
                HuggingfaceText["Huggingface text datasets"]
                Pytorch["Pytorch Dataset/Dataloader"]
                Scikit["(X,y)"]
            end

            MinimalSignalCoverage --> ExtendSignalCoverage

        end

    subgraph ModelWrapperInterfacePotentialIssues["Potential Issues"]
            NeedAccessoriginalData["If Attack/Model wrapper need access to original data (before preprocessing)"]
            ModelSignalsAutoregressive["Model signal : autoregressive vs non-autoregressive models"]
    end

        MinimalSignalCoverage --> ModelSignalsAutoregressive
        ModelAccessMixin --> ModelWrapperCoverage
        ModelWrapperInterfacePriority --> ModelWrapperInterfaceNonPriority
    
    
    %% Define styles
    classDef yellow fill:#FFFF00,stroke:#333,color:#000;
    classDef orange fill:#FFA500,stroke:#333,color:#000;
    classDef green fill:#00FF00,stroke:#333,color:#000;
    classDef purple fill:#800080,stroke:#333,color:#fff;
    
```



