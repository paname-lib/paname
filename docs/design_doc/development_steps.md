<!--
# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT
-->


```mermaid
flowchart TB

    subgraph RepoInit["1. Repo Initialization"]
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
            #23_How_to_contribute:::yellow
        end
        RepoInitPriority --> RepoInitNonPriority
    end


    subgraph ModelWrapperInterface["2. Model Wrapper Interface"]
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
    end

    subgraph MockMIA["3. MockMIA"]
        subgraph MockMIAPriority["Priority"]
            subgraph FirstMIA["First MIAs"]
                AttackMIAInterface["Abstract MIA Inteface"]
                LossMIAAttack["#18_Loss MIA"] 
                MockMIAAttack["#18_Mock MIA"]
                ConcreteWorkingMIAs["Concrete working loss MIA : scikit-tab/torch-img/hf-text"]
            end
            AttackConfigs["Attack configuration (Pydantic) <br> See DD-4.3.5"]:::purple
            MIAMetrics["MIA metrics (AUC, FPR@TPR ...)"]
        end
    end

    subgraph POCMIA["4. POC MIA"]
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
                #4_Neighbourhood["#4 Neighbourhood (LLMs) : Access and process Data pre-transformation"]:::yellow
                LeakPro["Bonus : LeakPro adapters"]
                ART["Bonus : ART adapters"]
            end
            MIAAttackFactorization["Factorize code for MIA attacks (class hierarchy, utils, e.g. for likelihood based mias)"]:::purple
        end

        ShadowModelTraining --> MultiGPUShadowModelTraining

        POCMIAPriority --> POCMIANonPriority
    end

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


    RepoInitPriority ---> ModelWrapperInterfacePriority
    ModelWrapperInterfacePriority ---> MockMIAPriority
    MockMIAPriority ---> POCMIAPriority
    POCMIAPriority --> ReconstructionAIA
    POCMIAPriority --> HighLevelInterface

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