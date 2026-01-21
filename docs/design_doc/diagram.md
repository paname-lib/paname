<!--
# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT
-->


```mermaid
flowchart TD

subgraph UserUseCase
    TargetModel
    ShadowModels
    Data
end

subgraph UserAdapter
    ModelFactory
    ModelSerializer
    TrainingLoop
end


subgraph PanameAdapters

    subgraph ModelAdapters
        Wrapper
        Mixins
    end
    
    subgraph DataAdapters
        MIADataset
        DataloaderFactory
        Dataloader

        MIADataset --> Dataloader
        DataloaderFactory --> Dataloader
    end

    subgraph ShadowModelAdapters
        ShadowModelPoolInfos
        ShadowModelPool
    end
end


subgraph MIA
    Loss-MIA["Training-free: Loss-MIA"]
    Pretrained["Pretrained : Reference model"]
    Offline["Offline: RMIA-Offline"]
    Online["Online: RMIA-Online, LoRA Adapters"]
end
```