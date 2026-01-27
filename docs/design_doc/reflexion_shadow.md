<!--
# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT
-->


# Réunion Shadow


## Réunion GT Dev 2026-01-21


### Details on Shadow Models 

> Trade-off in complexity for the user (thus auditor's trust on the user) between : 
> - enough **MIA understanding** to train shadow models on its own infra
> - **user-defined Paname Adapters** for training loops / datasets to train shadow model via Paname (on own or external infra)

Multiple use-cases
- Auditor/Attacker use-case : 
  - retrain shadow model on another infra than model-provider (native paname ?)
- Self-Conformity check use-case : 
  - user trains shadow models on its own infra, opens data : provides trains shadow models + wrappers
  - user trains shadow models on its own infra, hides data : provides only pre-computed signals

=> Handle : 
- ShadowModelPool from **pre-computed signals** : **full trust**
- ShadowModelPool from **trained shadow model + population dataset** : **partial trust** : inference reproduced
- ShadowModelPool from **code + population dataset** : **no trust** : training+inference reproduced

---

### Details on Threat model in practice + what can the auditor see ?

Realistic Threat Models
- 1. Self-conformity check : Full member Data + Reproducible code
- 2. Audit / Attack : Distribution Data + Grey box code
- 3. BB / API : No Data + No Code

In case 1: what does the user can show to the auditor / to paname code ?
- 1. Full transparency
- 2. Intermediate/grey transparency : Already trained models, subset of data
- 3. No transparency : No code + No Data : pre-computed signals on dataset indexes


---

### Consequences on Paname API

- Decouple in MIAs ?
  - signal extraction
  - attack statistics computation (can work directly from pre-computed signals ?)


# Réunion Shadow

## Shadow Model Integration in Paname in self-conformity checks

> Where to set added value of Paname (e.g. for user, vs PrivacyGuard ?)

- Minimal Paname Overlap : 
  - Shadow trained in user infra
  - provide .csv formatted to Paname


- Intermediate Paname Overlap : 
    - Shadow trained in user infra
      - Provide loading function
      - Provide SignalExtractor
        - Handle python (version) compatibility

> Yields control over the Signals extracted

- Maximal Paname Overlap : 
  - Shadow trained in Paname infra
      - Provide loading/save function
      - Provide SignalExtractor
        - Handle python (version) compatibility


## Shadow Model Integration in Paname in self-conformity checks


```mermaid


flowchart TD

subgraph FullIntegration
    ModelFactory
    Trainer
    PopulationDataset
end

subgraph IntermediateIntegration
    TrainedShadowModels
    PopulationDataset2["Population Dataset"]
    Loader-Saver
end


subgraph MinimalIntegration
    PreComputedSignalsAudit
    PreComputedSignalsPopulation
end


FullIntegration --> IntermediateIntegration --> MinimalIntegration

FullIntegration --> Paname
IntermediateIntegration --> Paname
MinimalIntegration --> Paname

Paname --> RMIA["RMIA : Compute signals on Pop Dataset + Audit Dataset"]
```
