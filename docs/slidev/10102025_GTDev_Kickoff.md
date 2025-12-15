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
    background-image: url('');
    background-size: cover;
    background-position: center;
  }
</style>

<!-- 'https://upload.wikimedia.org/wikipedia/commons/thumb/a/a2/Louvre_Courtyard%2C_Looking_West.jpg/2560px-Louvre_Courtyard%2C_Looking_West.jpg' -->

<gouv-logo-tl width=150 />

<br class="mb-2" />




<br /> Privacy Attacks oN Ai ModEls

<br /> Assess conformity of ML models to GDPR 

<br /> ANSSI, CNIL, INRIA, PEReN


<!-- [^dev]: Benh LIEU SONG (Flickr) — Louvre Courtyard, Looking West (CC BY-SA 4.0) -->
<!-- <code-repo-br project="2025-paname/paname" /> -->



---
section: Overview
---

# Paname project tree

<div class="flex justify-center transform scale-75 origin-top mt-5">

```bash
├── CONTRIBUTING.md
├── logs
│   └── scripts.log
├── poetry.lock
├── pyproject.toml
├── README.md
├── REUSE.toml
├── scripts
│   ├── get_loss_huggingface_clm.py
│   ├── get_loss_scikitlearn_regressor.py
│   └── get_loss_torch_image_classifier.py
├── src
│   └── paname
│       ├── config.py
│       ├── estimator
│       │   ├── base.py
│       │   └── torch.py
│       ├── attack
│       │   └── mia
│       │        ├── abstract_mia.py
│       │        └── loss_mia.py
│       ├── __init__.py
│       └── io
│           ├── dataset.py
│           └── __init__.py
└── tests
```

</div> 

---

# Scripts for first use-cases : standardized computation of the loss


  <!-- TODO : Add more information on Paname internals -->

```mermaid
flowchart LR

subgraph PanameAdapters["Paname Adapters"]
  direction LR
  MIADataset
  DataProcessingPaname["Data Processing"]
  ModelWrapper["Model Wrapper"]
end

subgraph UserTraining["User Training Procedure"]
direction LR

  RawData@{ shape: lean-r, label: "Raw Data" }
  Pgreeniction@{ shape: lean-r, label: "Pgreeniction" }

  subgraph DataProcessing["Data Processing"]
    Preprocessing@{ shape: rect, label: "pre-processing" }
    PreprocessedData@{ shape: lean-r, label: "Preprocessed Data" }
    Batch@{ shape: lean-r, label: "Batch"}
    DataLoader@{ shape: rect, label: "DataLoader" }
  end

  
  MLModel@{ shape: rect, label: "inference" }

  RawData --> Preprocessing
  Preprocessing --> PreprocessedData
  PreprocessedData --> DataLoader
  DataLoader --> Batch
  Batch --> MLModel
  MLModel --> Prediction
end




RawData --"With membership information"--> MIADataset
DataProcessing --> DataProcessingPaname
MLModel --> ModelWrapper


  subgraph Paname["Paname"]
    PanameAttacks@{ shape: rect, label: "Paname Attacks" }
    PanameAttacks --"Standardized access to model signal (eg: loss)"--> ModelWrapper
    PanameAttacks --"Coupled with MIADataset <br> yields DataLoader"--> DataProcessingPaname
    PanameAttacks --"Access raw data <br> (eg: neighboors, raw text)"--> MIADataset


  end


```



---
section: How to contribute
---

# Contributing

- Issues 
  - created during meetings  (**lead PEReN for now**)
  - Assigned during meetings or via tchap
  - Templates : `feature-request` (default) or `bug`
- To solve issues in dedicated branch `<issue_number>-<summary>`
  - contribute
  - solve conflicts
  - pass static code analysis (black, isort, pylint, flake8, pyright, licensecheck)
- Merge Requests (MR)
  - Template
  - Draft may be used for visibility
  - pass CI pipeline
  - To ask for review : status::review-ready & choose reviewer
    - (⚠️ Current limitation : only 1 reviewer at the same time (default : automatic assignment to @Raphael))
  - Once approved & CI pass, MR is merged into main

--- 

# Contribution example : add neighboorhood attack

- Choose issue
- Assign youtself on issue
- set label so status::wip



<img src="/public/ticket_list.png" alt="drawing" width="360"/>

--- 

# Build branch

![public/buildbranch.png](/public/buildbranch.png)

--- 

# Implement feature

- `src/paname/attacks/mia/neighborhood_mia.py`

<div class="flex justify-center transform scale-40 origin-top mt-5">

```python

# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from typing import Callable

import numpy as np

from paname.attacks.mia.abstract_mia import AbstractMIA, MIAScore
from paname.estimator.base import LossEstimator
from paname.io.dataset import MIADataset

def build_dummy_neighbor(x: dict[str, str]):
    """Non-batchable for now"""
    x["text"] = "aaa" + x["text"]
    return x


class NeighboorhoodMIA(AbstractMIA):

    def __init__(self, estimator: LossEstimator):
        super().__init__(estimator)

    def fit(self, mia_dataset: MIADataset, dataloader_builder: Callable) -> None:
        raise NotImplementedError

    def predict(self, mia_dataset: MIADataset, dataloader_builder: Callable) -> MIAScore:
        
        # Build neighboorhood dataset
        neighboor_dataset = mia_dataset.map(build_dummy_neighbor, batched=False)

        # Assume user provided dataloader builder from arrow table dataset
        dataloader = dataloader_builder(mia_dataset)
        dataloader_neighboor = dataloader_builder(neighboor_dataset)

        # compute loss for batches
        all_batch_difference_losses = []
        for batch, batch_neighboor in zip(dataloader, dataloader_neighboor):
            all_batch_difference_losses.append(np.array(self.estimator.get_loss(batch)) - np.array(self.estimator.get_loss(batch_neighboor)))

        return [loss for batch_losses in all_batch_difference_losses for loss in batch_losses]
```
</div>


--- 

# Add tests (+optionnaly script)

- `tests/tests_functional/tests_attacks/tests_mia/tests_neighborhood_mia.py`

```python
neighboorhood_mia = NeighboorhoodMIA(custom_wrapped_model)
score_mia = neighboorhood_mia.predict(mia_dataset, lambda dataset: get_dataloader(dataset))
logger.info("Score loss mia : %s", score_mia)
```

---

# Static code analysis

`pre-commit run --all-files (static code analysis)`

![public/static_code_problem.png](/public/static_code_problem.png)

---

# Static code analysis

`black .`

`pre-commit run --all-files (static code analysis)`

![public/static_code_pass.png](/public/static_code_pass.png)


---

# Commit & publish branch

![public/commit.png](/public/commit.png)


---

# Merge Request

- Open MR, fill MR, ask for review, set for review::ready

- Get reviews, comment and perform modifications

- Once approved, MR will be merged






---
section: Roadmap
---

# Roadmap

- Challenge : **standardize model & data** access for Paname attacks to access to
- [Mermaid dependency diagram](https://mermaid.live/edit#pako:eNqdWQGP2rgS_iujrFrtSkAJsJTLPT09Cu0VCbaI3apP7_ZpZZIBrA0OdRJ2uar__cZ2gIQ47PaQ2sYz843H4_HM2P3h-FGAjufci0UYPfkrJhO4-3Av7gXQL07nS8k2K5jhJhoJnvx577gNPQI15Czkf7GER-Le-b-BWGFTySPJkx3B958FgPrdfk8xxCRBz_OWEndF7mBkJV-4rYdh5NcHkUgkn6cV6Av3WovNkAXrKpGuFrnD9SZkCU5mb0dxnGJsl261Hz5HTw9J9OCXpz7KogjOuOUmEjnP0Khe6R0y7RFlifYweaS_49OltB_G3EcRY5FRYdfpLkG9_m-bjQahoaUAmVAYhd_oc4NyJBKUC-YjLarVMCzIeHBg2iPGqqcqfPKeLmg5IIcsYVolQQ_EzKK3oLglT6ufFuj7PsbxhD9zQegLt5PhDB00g5S0Yc5ihJT--PQRk0JryOgdowkNXGlsdTQB_JApfaP-OWg_CL7GOFAzaGxTUQqzljEZoOVqhAtTlJsQn9UWP_FkBXHIAy6WNBBB9ASRgMF4clZTS2tqwTgii0l-ksm_7EIdVLlFvBJx9NhZl2jZw3JfL9oqimaxbT8zxQ3UavT4MxNBSG4cRFuUbImVUTnhgq9ZeMuXgoV7aXKoIcDasMHf67FtxDha8sTii6nEgPsqE6sdus6NTVCFfLlK5mGKZWgYmXCkAFfbei4IFf8PyQKOIjnrOXvesx7uX0iCFX79-JzQfFVuRc0971UjOuaxKnDqH5D4PeXkQ4g1K_PKJlUHqCJ0jZK4nyaRRPJfHPPt0Y4YFpGEIhPWChfDJS5hczibVyUTCyn3rFdzyzeUIEtaewZc8gUtLsQtE8mV1RkDlY64z8IPjGqOCLSCnGId7wiC6v4Ww51JX0oeMgAtKPb5I09qQKv1VzVYLaDRaNinu92gzxfc_yi2pFztpdSnQZuNYguXjS39U4NAl8BqRf3p6NRUIsHlDGk_K1EfhsNTFJHgkg6QH603VNb3MfBsVzCVUZDqk3aq58gpbcKXm5v_1o5GnfQ65zZA552cz07BhZNnDs2pyJs3h9ix5S-y3JSlqhPz5o36-3O6XBJKHeE7OmMqMI6UCsx0pwNC-cZ8Vcjd6vBRZ0d_1ENkUlhkLfnammS102xpopSzzDDnIXtDEpEq1f2aFlGtZ08BQzoYaxakfjeIgakdlN3IUSxUblaNyQL6SUJ7_c6EyVPWKgkCADPVJolgj4JA7c7lHCmhIGwkbmSkZMj1V5Zpz-YmM6GJb_CAFdPTNgZB-ZjZklZuppNdqN6BalNyaFsXYEtxJ5CqnrGEtxWeQmd7klz9R-rMyFXtxn5Q1blq5muuOgfMJy7jxKjXn6oJtLdyJkCInW-uL9we9OdxIpmvobrvzY6fqeEo7EWchI1Go-VB93P5DtQGpEuWLzHBb5F8pGBTthJ8T4UnQ9b9hLbGA1MG6gmbv9PHvc7Xy3erRT2hhFE5VSmDGUtpngVfqhnNmPKTIqRS3z8pYe8CKmncv4J_zSWlSEQYDuudRrtxXV28ycwJ0vXNV3qVzWszgsv-10ENPk1n_7mbzsrV42CjLWamXwZmTzsN9Q2VIWMEfyliMl8wGZT3J6CGxZSb8awqgu5WElmiz8NIUAJZa-_lvGoEsoJV4dS-EPjsnm-J-jH12vGASijNMOehWeCF62YcKLDg8tBwrXMpKTbTRhtlJI13hvtWZ8Bkt8H4dLc7jZfsOucGc0kpW_5iiS00NCtGtymt-04ySoZiqVbeAz2CWLNPs2h102yC5Be6ZLPCGS6pj5W7LK6z3d1TS6BJGib8j-lXu_GaC8TOFgdJxqv29TEv7lNNrr8YqZShbs050wbnGvQLt_lAdeWRWqq5hdt5uEG64MyjVK6iKFDu7kCBBJfj8YSixdtf36npgaxwmls4FdI6LUvEh3B48eY0RqYsUi1jJNKYlGcUYAHbUJ6uyOWzuxyERtXipVA7ePMT5Xzaf_P6pupHNkZQL3r6sqGcy7Qw5TPzyLDi5GNKxLsapAkP4xpgY9nQ0iF_xJBrX6kHDTqInMVX9g0-qfiWoDFltzqo8vBiGtTIUtBXZ9sZ9emCYtp02n2deK8bJ2R4q8LMPNNRlVygROFjFnpx1ePlieLqZyhr4BfxtkujOqXnZcgP50RK4XGsE1RzrDNaGTRNiV7QfbbefaYTMsatSqXH3qTb0HQIFQP4-Ve_sobXFMXBeFQkqDdLqa4NqrlUZ9inq64iwRIFyvJD9emyzMDyHlrVQxbD86VGVGspdIl7XIFoJIunwghaTkopSisly04-XndgiAsuEOJkF-7f5nTGIDrsMAwp5y94GHoXn-jXbNZoxugRvYt2u13zozCS3kWz2fz9BKm7uwOwf_2PgM3mL8xoMlWG7JFAz4pcLBaWKXcHXO_1uEN9yMD94bD3sVttbun4jHGZO2sHcpywJM299H0bTf80NM974puK0vRlg2IyoyOwF5W45fhUp3Ib7Kwt91CXj714EAksvwDm7FNPD3forwT_nqpzrm61YAjqCUixYctCHuRKaL58HFQ5NWeNVGl54HjOD0W7d5IVrml6jz4DushQ-bh37sVPElV30Nud8B2PQh1rjozS5crxFtQj0ijd0HQ45Ixct96LbJj4XxTlh473w3l2vFa30Wu2XLfT6XW7v3Xa7W7N2TleveV2ifOb67rtVs9tXf-sOX9pBa1Gt9Vsd3vX3V6v_d59_75Tc5ZSGZ4ZQ4tSF9NUJI53XXMw4FSLJ-Z_1vR_sP38G_tIbcg) *(for lack of a better support)*



---
src: ../design_doc/development_steps.md
---




---
transition: slide-bottom
---


# Step 1 : Repository initialization

```mermaid
flowchart LR

        subgraph RepoInitPriority["Priority"]
            Squelette:::grey
            CI:::grey
            #12_Doc-Contribute:::grey
            #15_Doc-Readme:::grey
            #16_Doc-TemplateMR&Issues:::grey
            #23_How_to_contribute:::grey

        end
        subgraph RepoInitNonPriority["Non-Priority"]
            Docker
            Doc_MkDocs
            #13_License
            
        end
        RepoInitPriority --> RepoInitNonPriority

    %% Define styles
    classDef yellow fill:#FFFF00,stroke:#333,color:#000;
    classDef lightblue fill:#0000FF,stroke:#333,color:#fff;
    classDef orange fill:#FFA500,stroke:#333,color:#000;
    classDef green fill:#00FF00,stroke:#333,color:#000;
    classDef purple fill:#800080,stroke:#333,color:#fff;
    classDef red fill:#FF0000,stroke:#333,color:#fff;
    classDef lightblue fill:#ADD8E6,stroke:#333,color:#000;
    classDef grey fill:#808080,stroke:#333,color:#fff;

    subgraph Legend
      subgraph status
        WIP[status::wip]:::lightblue
        OpenMR["status::review-ready"]:::green
        Don["status::done"]:::grey
      end
      SpecTechnique["Need Technical Spec validation"]:::purple
    end
    
```

<!-- TODO annimation to bottom & automatic generation of these slides from the main mermaid -->

---
transition: slide-bottom
---

# Step 2 : Model Wrapper Interface

<div class="flex justify-center transform scale-250 origin-top mt-5">

```mermaid
flowchart TB
    
        subgraph ModelWrapperInterfacePriority["Priority"]


            subgraph InterfaceDataModel["Interface Model & Data"]
                ModelAccessMixin["#14 Model Access Mixin & 3 base use cases"]:::grey
                DataAccess["#24 Data class MIA"]:::grey
                AddUseCases["#20 Add use cases"]
                UseCase21["#21 Perplexity with sliding window on CLM"]
                UseCase22["#22 Loss on MLM"]

                ModelAccessMixin --> AddUseCases
                ModelAccessMixin --> DataAccess
                AddUseCases --> UseCase21
                AddUseCases --> UseCase22
            end

            
            DataAccess -->  DataHandlingCoverage

            subgraph MinimalSignalCoverage["Signal minimal coverage"]
                Logits
                Prediction["#5 Prediction"]:::lightblue
                loss["#14 Loss"]:::grey
                LossGradient
            end

        end
        subgraph ModelWrapperInterfaceNonPriority["Non-Priority"]
            
            subgraph ExtendSignalCoverage["Signal extend coverage"]
                SignalList["List required signals"]:::purple
                ModelSignalsAutoregressive["Signals for Autoregressive models (eg perplexity)"]
            end


            subgraph ModelWrapperCoverage["Wrapped Model Coverage (if relevant)"]
                ClassicalBackendModelCoverage["Handle natively classical Backends (scikit, torch, hf ...)"]
                SpecificEnv["External model env (.venv, docker ...)"]
                APIModelCoverage["API (Rest ...)"]
                BDDModelCoverage["BDD (Precomputed signalx)"]
                ProductionModelCoverage["Production Model Coverage (ONNX, ...)"]

            ClassicalBackendModelCoverage --> SpecificEnv

            end
            


            %%subgraph DataHandlingCoverage["Data coverage"]
            %%    HuggingfaceText["Huggingface"]
            %%    Pytorch["Pytorch"]
            %%    Scikit["Scikit-learn"]
            %%end

            MinimalSignalCoverage --> ExtendSignalCoverage

        end

    %%subgraph ModelWrapperInterfacePotentialIssues["Potential Issues"]
    %%        NeedAccessoriginalData["If Attack/Model wrapper need access to original data (before preprocessing)"]
    %%        ModelSignalsAutoregressive["Model signal : autoregressive vs non-autoregressive models"]
    %%end

        MinimalSignalCoverage --> ModelSignalsAutoregressive
        ModelAccessMixin --> ModelWrapperCoverage
        ModelWrapperInterfacePriority --> ModelWrapperInterfaceNonPriority
    
    
    %% Define styles
    classDef lightblue fill:#FFFF00,stroke:#333,color:#000;
    classDef green fill:#FFA500,stroke:#333,color:#000;
    classDef grey fill:#00FF00,stroke:#333,color:#000;
    classDef purple fill:#800080,stroke:#333,color:#fff;
    
```

</div>

---
transition: slide-bottom
---

# Step 3 : LossMIA

```mermaid
flowchart LR
        subgraph MockMIAPriority["Priority"]
            subgraph FirstMIA["First MIAs"]
                AttackMIAInterface["#18 Abstract MIA Inteface"]:::green
                LossMIAAttack["#18_Loss MIA"]:::green
                ConcreteWorkingMIAs["Concrete working loss MIA : scikit-tab/torch-img/hf-text"]:::green
            end
            AttackConfigs["Attack configuration (Pydantic) <br> See DD-4.3.5"]:::purple
            MIAMetrics["MIA metrics (AUC, FPR@TPR ...)"]
        end
    %% Define styles
    classDef lightblue fill:#FFFF00,stroke:#333,color:#000;
    classDef green fill:#FFA500,stroke:#333,color:#000;
    classDef grey fill:#00FF00,stroke:#333,color:#000;
    classDef purple fill:#800080,stroke:#333,color:#fff;
    
```

---
transition: slide-bottom
---

# Step 4 : POCMIA

```mermaid
flowchart LR
     


        subgraph POCMIAPriority["Priority"]
            subgraph AttackCard
                direction LR
                AttackThreatModelInformations["Attack Threat Model (Pydantic) <br> See DD-Annex1"]:::purple
                AssessCompatibility["#11 Assess Compatibility (required model signals <br> optionnaly model&data types) <br> See DD-4.4.1"]:::purple
                AttackThreatModelInformations --> AssessCompatibility
            end
            
            ShadowModelTraining["#8 Train shadow models"]
        end
        subgraph POCMIANonPriority["Non-Priority"]
            AttackRegistry["MIA Attack Registry"]
            MultiGPUShadowModelTraining["Multi GPU Shadow training"]:::purple
            subgraph MIAAttackCoverage["Increase MIA Attack Coverage"]
                #10_MinkProb
                #4_Neighbourhood["#4 Neighbourhood (LLMs) : Access and process Data pre-transformation"]:::lightblue
                LeakPro["Bonus : LeakPro adapters"]
                ART["Bonus : ART adapters"]
            end
            MIAAttackFactorization["Factorize code for MIA attacks (class hierarchy, utils, e.g. for likelihood based mias)"]:::purple
        end

        ShadowModelTraining --> MultiGPUShadowModelTraining

        POCMIAPriority --> POCMIANonPriority
    



    %% Define styles
    classDef lightblue fill:#FFFF00,stroke:#333,color:#000;
    classDef green fill:#FFA500,stroke:#333,color:#000;
    classDef grey fill:#00FF00,stroke:#333,color:#000;
    classDef purple fill:#800080,stroke:#333,color:#fff;
    
```

---
transition: slide-bottom
---

# Step 5&6 : Extend extraction technique type + high level interface

<div class="flex justify-center transform scale-180 origin-top mt-5">

```mermaid
flowchart LR
    subgraph ReconstructionAIA["5. Reconstruction & Attribute Inference Attacks"]
        subgraph ReconstructionAIAPriority["Priority"]

            subgraph Reconstruction
                MockReconstruction
                POCReconstruction
            end
            subgraph AIA
                MockAIA
                POCAIA
            end
        end
    end

    subgraph HighLevelInterface["6. High level interface"]
        subgraph HighLevelInterfacePriority["Priority"]
            CLI
            Report["Automatic report generation"]
        end
    end

    ReconstructionAIA --> HighLevelInterface

    %% Define styles
    classDef lightblue fill:#FFFF00,stroke:#333,color:#000;
    classDef green fill:#FFA500,stroke:#333,color:#000;
    classDef grey fill:#00FF00,stroke:#333,color:#000;
    classDef purple fill:#800080,stroke:#333,color:#fff;
    classDef lightblue fill:#0000FF,stroke:#333,color:#fff;
```

</div>

---
section: Next steps
---

# Next steps

- I : Check if you can use the lib / run the scripts
- II : Add a use-case in `scripts/` or `notebooks/`
  - user-defined custom paname model adapter to wrap target model
  - MIADataset to wrap mia data
  - run (agnostic) compute loss  
- III : Previous experience with inference attack libs ?



---

# I. First interraction with the lib

## Check it runs
- download lib
- install poetry environment
- you should be able to 
  - run existing `scripts/`
  - run tests `tests/`

## Optional : Have a look at current structure (⚠️ WORK IN PROGRESS)
- current code in main branch `attacks`, `io`, `estimator`
  - do you anticipate limitations ?
- current MR (don't hesitate to comment MRs currently under review)


---

# II. First Onboarding issues

- Do you have an **(industrial) use-case in mind ?**
- If so, could you implement Paname adapters as in `scripts/` to access a model signal (e.g. the loss) ?

**To add your script:**

- See issue [#20](https://code.peren.gouv.fr/peren/2025-paname/paname/-/issues/20), 
  - create a dedicated child issue of issue #20 for your use-case
  - set dedicated issue labels : "onboarding" & "status::wip"
- Follow [CONTRIBUTING.md](CONTRIBUTING.md) or [tutorial video]([docs/videos/](https://code.peren.gouv.fr/peren/2025-paname/paname/-/blob/main/docs/videos/Tuto_Collaboration_PANAME_PEReN.mp4?ref_type=heads))
- write your script in `scripts/` (or notebook in `notebooks` of you prefer)
  - build a `MIADataset`
  - build a `get_dataloader(mia_dataset: MIADataset)`
  - build a `ModelWrapper`
  - compute model signal
- handle static code analysis, conflicts, & create MR !

---

# II. First Onboarding issues : give feedback


**Give feedback:**
- contributing to the repository (static code analysis, gitlab ...) : where are the pain points ?
- about Paname Adapters
  - Did you manage to successfully build adapters ?
  - Do you anticipate future issues with these adapters ?
    - Is information paased to Paname enough for attacks ? (detail if not)



---

# III. Previous experience 

- Do you have experience with the other inference attacks library ? 
  - Studied the code
  - Used the lib ? If so,  could you list succintly:
    - **the main issues**
    - **the good things**

---

# Next meeting on 19/12/2025

- Feedbacks on I, II, III
- Current state of MIA interface