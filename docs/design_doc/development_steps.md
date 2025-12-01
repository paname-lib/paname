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
            #12_Doc-Contribute:::orange
            #15_Doc-Readme:::yellow
            #16_Doc-TemplateMR&Issues:::yellow

        end
        subgraph RepoInitNonPriority["Non-Priority"]
            Docker
            Doc-MkDocs
            #13_License
        end
        RepoInitPriority --> RepoInitNonPriority
    end


    subgraph ModelWrapperInterface["2. Model Wrapper Interface"]
        subgraph ModelWrapperInterfacePriority["Priority"]
            ModelAccessProtocol["#14 Model Access Protocole"]:::orange

            subgraph SignalCoverage["Model signal access coverage"]
                Logits
                Prediction["#5 Prediction"]:::yellow
                loss["#14 Loss"]:::orange
                gradients
            end

        end
        subgraph ModelWrapperInterfaceNonPriority["Non-Priority"]
            
            subgraph ModelWrapperCoverage["Wrapped Model Coverage (if relevant)"]
                ClassicalBackendModelCoverage["Classical Backends (scikit, torch, hf ...)"]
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

        end
        ModelWrapperInterfacePriority --> ModelWrapperInterfaceNonPriority
    end

    subgraph MockMIA["3. MockMIA"]
        subgraph MockMIAPriority["Priority"]
            subgraph FirstMIA["First MIAs"]
                AttackMIAInterface["Abstract MIA Inteface"]
                LossMIAAttack["#18_Loss MIA"] 
                MockMIAAttack["#18_Mock MIA"]
            end
            AttackConfigs["Attack configuration (Pydantic)"]
            MIAMetrics["MIA metrics (AUC, FPR@TPR ...)"]
        end
    end

    subgraph POCMIA["4. POC MIA"]
        subgraph POCMIAPriority["Priority"]
            subgraph AttackCard
                direction LR
                AttackThreatModelInformations["Attack Threat Model (Pydantic)"]
                AssessCompatibility["#11 Assess Compatibility (required model signals <br> optionnaly model&data types)"]
                AttackThreatModelInformations --> AssessCompatibility
            end
            
            ShadowModelTraining["#8 Train shadow models"]
        end
        subgraph POCMIANonPriority["Non-Priority"]
            AttackRegistry["MIA Attack Registry"]
            MultiGPUShadowModelTraining["Multi GPU Shadow training"]
            subgraph MIAAttackCoverage["Increase MIA Attack Coverage"]
                #10_MinkProb
                #4_Neighbourhood["#4 Neighbourhood (LLMs)"]
            end
            MIAAttackFactorization["Factorize code for MIA attacks (class hierarchy, utils)"]
        end


        ShadowModelTraining --> MultiGPUShadowModelTraining

        POCMIAPriority --> POCMIANonPriority
    end

    subgraph POCMIA["5. Reconstruction & Attribute Inference Attacks"]
        subgraph Reconstruction
            MockReconstruction
            POCReconstruction
        end
        subgraph AIA
            MockAIA
            POCAIA
        end
    end


    RepoInitPriority ---> ModelWrapperInterfacePriority
    ModelWrapperInterfacePriority ---> MockMIAPriority
    MockMIAPriority ---> POCMIAPriority


    %% Define styles
    classDef yellow fill:#FFFF00,stroke:#333,color:#000;
    classDef orange fill:#FFA500,stroke:#333,color:#000;
    classDef green fill:#00FF00,stroke:#333,color:#000;

    WIP:::yellow
    OpenMR["Open MR"]:::orange
    Done:::green

```