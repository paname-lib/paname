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
│       │   └── torch_loss.py
│       ├── __init__.py
│       └── io
│           ├── dataset.py
│           └── __init__.py
└── tests
```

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

- Issues (built only during meetins apriori, **lead PEReN for now**)
  - Templates : `feature-request` (default) or `bug`
  - name dedicated branch `<issue_number>-<summary>`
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
```

--- 

# Part 2

```python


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


--- 

# Add tests (+optionnaly script)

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
section: Next Steps
---

# Next Steps & Dependencies

- Challenge : **standardize model & data** access for Paname attacks to access to
- [Mermaid dependency diagram](https://mermaid.live/edit#pako:eNqdGYtu2kr2V44ctUoloLxCCLtaLYV2iwQpoql6dW9W0WAfzChmTMc2Cbfqv--ZGQN-jEm6SG095zVnznumPx039NAZOPdiFYRP7prJGO4-3It7AfSLkqUv2XYNC9yGE8Hjv-6dVkOvQC05C_jfLOahuHf-a1isbHPJQ8njPbEfPnMM6vf1R4IBxjEOBgNf4j6PHU2s4ItW-2EcuvVRKGLJl0kF90XrSpMtkHmblARFkaanae5wsw1YjLPF20kUJRjZJbY7D5_Dp4c4fHDLe59oUXhn7HIbioxpaFWvNA-p9oiyBHuYPdLfUfEonYcpd1FEmEdU6FV0E9Tr_7LpaDg0aylCZhRHwXf63KKciBjlirlIh2o3DApSHByR9pCxyqmKn_uCD49SjpxjFjMtkliPwFSjt6CwJUurnyYYui5G0Yw_c0HcF61uymfgoBEkpANLFiEk9Melj4gEWkNGe4w2NOxKYrurAeAGTMmbDI-sxeBUv6HnfYtwpLbQzE0FyW1b5kkZ2i3N0YI5ym2Az8rHTzxeQxRwjwufFsILnyAUMJrOzkpqa0ltmIakMtHPUvqXbaijKnOIV3KcTHbWJJr2eNzXk7bzpGlw25Mm70EtRq8_M-EFZMZRuEPJfKwMyxkXfMOCr9wXLDhQk0ENADYGDe5Bjs0R09DnscUWc4ked1UtVh66yqxNVAXcX8fLIMEyaxCaeKQIV26tCuCCbeylzZq_v1HnKiz38Tmm_aoMhxp73m4kx-MobKYzUqY8Uv1N_QMSfyScDAiRRqUm2SYqeyri1giJhkkcSiTjRRHfnVSMYBVKyCNho_giuEQftsfEfFfSPldwzxo8YxkD8dKSdUDAJV_R4QLcMRG_s9pppIoRd1nwgVHHEZ4WkBGsgx1BUNvfYbA3xUvRQ8pAB4pc_sjjGtBp3XUN1itoNBr27b5u0eUr7n4UOxKu3Cx1Kmi1UezgsrGjf2rg6QZYLWg4nxRVJRBcLpD8Wcn1YTwuchEILil73HCzpaZ-iIFnu4C5DL1Ep1lRzglTcsKX29s_aielCqPOOQfoopOxWZE5l5Qmnyojx1a6SG_Tks6l0ufE94lHZfYdpZ4KihPEbqW9DgVlFfNljwUdNipn9Ec9QCZFVTrkEtBWV7WpbHWjVMTM8s2bF4aQkESpkdeMheosBwgY0FHVN28O8m8RPdMuqNyRiVigzKuGkRUM45g8_N4Ex1M6HgliAGYaTBzCgQs85ZXLJVIZQdhK3MpQ0ZDR31m2PVuRzIYmqmEALF-UdhEIKtDMVqoyOxW8UO2BalUy3LbGbytsBZaqObHEb-tEuWm2UFLdR5rGyFSdxmFRNa1q5GvuN0eeT1xGsRGvP9XgZ5_eTIAQOjtQX7T6MFxGsWSuZtWzbmXiqX5OREaS4X7Qo5s5EljqfyhciTF-D-UjRZdSjvgOUHgyYD0z6O0HYKp9PWbL9zq363zjv1-v6jHVBnv2lg9J8lfcVzuZNRUgBUikvl1SPd571LG4-w7-uZRUARFhPK53G53GVXVvJvVmSHczV8lVum7MCi6H30Y1-DRf_Ptuvig3h6OOtuCYfxkZ53Ub6hsqY8MQ_lZopLZg0iv7xaN5xHST6aIqVO7WElmsA38iqFJstPUyVjUEaT-qMOpQCHxunZ94hhHN0dGIOiTtsOSBOeBFq5ViIIeCy-M8tcnUnshsG26VkrTeG-xbXeri_Rajore7jZf0OmcGcwEpa_5iB831qDWjm5KWfScZVT3hq5P3Qa8g0uhiuawel02Q_MZ8bE64QJ_GVLlP4zr17gFaYpolQcz_M_9mV15jgdDp4SBOcdW2PhXAQ23JDBATVSrUlTij2ujcPHHRaj5QA3mkiWlpwXYfbpEuL8swkesw9JS5u5ADweV0OqNoGRzu5jTVQNohzRWbOmadjiWiYzi8eCuaIlMaqYkwFElEwlMIMI9tqSBXFO3FXYaFVtXkpVA7WvMTFXfyv3lbU40iXdNdn5yn7xLKuEwTUz0zLwhrTjamAryvQRLzIKoBNvyGpg74IwZc20q9VlAicha9szu40NotQWP6a3VQZdnzZVBzloK-utouaAwXFNNmkB7qwnvVKIDhrQoz8wZH7XCFEoWLaehFVU-TBcHVb0zWwM_z2-6EKkvP05AdzpGUwuPUJ6jnWHe0ImibEjwn-2y_-0wZMsWdKqWnIaTX0HAIFAL4-Se9soTXNMXRdJIHqAdJqW4HaopUOezSTVaBwEeBsvwMXTyWWVgeO6uGxXx4vjRxaim5cfDAlwMaynxWGEJLppSitJKybOTTvQbGuOICIYr3weHdTVcMgsMeg4Bq_ooHweDiE_2azRrtGD7i4KLT6dTcMAjl4KLZbP6jwKnfKY-Mw6v_i7HZ_I0dTaVKOftE0LdyrlYry5b7I1__9XzH_pAyD8fj_sdetbql9Jmin8m1IziKWZxknqK-T-Z_Gdhg8MS3Fa3pyxbFbEEpcCCVuOP4VKd26-2tj8dj3T4O5F4osPy6l9FPvSzcobsW_Eei8lxdX8EA1AuPQsOOBdzLtNBs-ziKcmrOBqnTcs8ZOD8V7N6J17ih7Qf06dGNhdrHvXMvfhGpumx-3QvXGVCoY82RYeKvncGKZkRaJVvaDseckek2B5ItE3-GYXbpDH46z86g3b5ptJrd_nWnd3XdbveuejVnT-CrVqN7077pXLX6zV6v2-z9qjl_awnNxs3Ndbt_3Wv3es1-v3XdqTm-VJqn2tCp1BU0ETHJabVJIHqc-vHM_N-Z_i-0X_8DSvFkvw) *(for lack of a better support)*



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
            #15_Doc-Readme:::green
            #16_Doc-TemplateMR&Issues:::grey
            #23_How_to_contribute:::grey

        end
        subgraph RepoInitNonPriority["Non-Priority"]
            Docker
            Doc_MkDocs
            #13_License
            Minimize_dependencies
            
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



```mermaid
flowchart LR
    
        subgraph ModelWrapperInterfacePriority["Priority"]


            subgraph InterfaceDataModel["Interface Model & Data"]
                ModelAccessMixin["#14 Model Access Mixin & 3 base use cases"]:::grey
                DataAccess["#24 Data class MIA"]:::green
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
                Pgreeniction["#5 Pgreeniction"]:::lightblue
                loss["#14 Loss"]:::grey
            end

        end
        subgraph ModelWrapperInterfaceNonPriority["Non-Priority"]
            
            subgraph ExtendSignalCoverage["Signal extend coverage"]
                gradients
                SignalList["List requigreen signals"]:::purple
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
            


            subgraph DataHandlingCoverage["Data coverage"]
                HuggingfaceText["Huggingface"]
                Pytorch["Pytorch"]
                Scikit["Scikit-learn"]
            end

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



---
transition: slide-bottom
---

# Step 3 : LossMIA

```mermaid
flowchart LR
subgraph MockMIAPriority["Priority"]
            subgraph FirstMIA["First MIAs"]
                AttackMIAInterface["#18 Abstract MIA Inteface"]
                LossMIAAttack["#18_Loss MIA"] 
                ConcreteWorkingMIAs["Concrete working loss MIA : scikit-tab/torch-img/hf-text"]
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
                AssessCompatibility["#11 Assess Compatibility (requigreen model signals <br> optionnaly model&data types) <br> See DD-4.4.1"]:::purple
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

# Questions  ?

TODO
- Test/Run existing use-cases to onboard
- Implement your own use-case : does the adapter work ?
- Overall review of current minimal interfaces : does it hold for you ?
- Step 1 : (to Onboard)
  - Use-case coverage
  - Model Mixin coverage
  - Signal coverage
- Step 2 : 
  - Implement MIA