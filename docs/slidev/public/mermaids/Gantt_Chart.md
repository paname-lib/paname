# Project Gantt

```mermaid
gantt
    title Project Gantt
    dateFormat YYYY-MM-DD
    excludes weekends

    section 1. Repo initialization
    Nr.15 README.md :done, crit, ticket_15, 2026-02-06, 1d
    Nr.56 Bug with Poetry 1.3.2, shift to UV :done, ticket_56, 2026-02-06, 1d
    Nr.53 Update Readme.md to point more clearly project tools & processes :done, ticket_53, 2026-02-06, 1d
    Nr.52 Reduce burden on CI :done, ticket_52, 2026-02-06, 1d
    Nr.28 Dockerfile (**) :done, ticket_28, 2026-02-06, 3d
    Nr.27 Update CONTRIBUTING.md (*) :done, ticket_27, 2026-02-06, 1d
    Nr.23 Tutorial (video)  - how to contribute :done, ticket_23, 2026-02-06, 1d
    Nr.16 Templates  - MR & issues :done, ticket_16, 2026-02-06, 1d
    Nr.13 License & authors (*) :ticket_13, 2026-02-06, 1d
    Nr.12 Guide de contribution :done, ticket_12, 2026-02-06, 1d
    Milestone end :milestone, ms1, after ticket_15 ticket_56 ticket_53 ticket_52 ticket_28 ticket_27 ticket_23 ticket_16 ticket_13 ticket_12, 0d
    section 2. Interface d'accès modèle standardisée
    Nr.67 Signal Caching (LLM logits) :crit, ticket_67, after ticket_66 ms1, 1d
    Nr.66 Signal type Abstraction/Extensibility (beyond np.ndarray presently) :crit, ticket_66, after ms1, 1d
    Nr.25 Model Wrapper  - add first Mixins (Loss+Logits) & Wrapper for Pytorch (**) :done, crit, ticket_25, after ms1, 3d
    Nr.24 Add Dataset class for MIAs (**) :done, crit, ticket_24, after ms1, 3d
    Nr.14 Workflow scripts to abstract model loss access on user dataset :done, crit, ticket_14, after ms1, 1d
    Nr.31 Add Signal  - Gradient Loss (**) :done, ticket_31, after ms1, 3d
    Nr.5 Add Signal  - Torch Model Prediction (**) :active, ticket_5, after ticket_25 ms1, 3d
    Nr.39 Model Wrapper signal extraction  - add native ONNX wrapper (**) :ticket_39, after ms1, 3d
    Nr.38 Model Wrapper signal extraction  - add native Huggingface LLM wrapper (***) :done, ticket_38, after ms1, 5d
    Nr.37 Model Wrapper signal extraction  - add LLM API wrapper (***) :active, ticket_37, after ms1, 5d
    Nr.36 Model Wrapper signal extraction  - add native sklearn wrapper (***) :ticket_36, after ms1, 5d
    Nr.22 Add Use-case in scripts  - Masked Language Model (*) :done, ticket_22, after ms1, 1d
    Nr.21 Add Use-case in scripts/  - Perplexity LLM (*) :ticket_21, after ms1, 1d
    Milestone end :milestone, ms2, after ticket_67 ticket_66 ticket_25 ticket_24 ticket_14 ticket_31 ticket_5 ticket_39 ticket_38 ticket_37 ticket_36 ticket_22 ticket_21, 0d
    section 3. MockMIA
    Nr.44 Add MIA Metrics (**) :crit, ticket_44, after ticket_18 ms2, 3d
    Nr.18 Add first MIA Attack  - abstract_mia & loss_mia (**) :done, crit, ticket_18, after ms2, 3d
    Nr.51 Add scripts  - full mia pipelines :ticket_51, after ticket_44 ms2, 1d
    Nr.6 Refactor Tests Pytest (**) :ticket_6, after ms2, 3d
    Milestone end :milestone, ms3, after ticket_44 ticket_18 ticket_51 ticket_6, 0d
    section 4. MIA
    Nr.65 Defensive data/model consistency checks :ticket_65, after ticket_29 ms3, 1d
    Nr.57 ShadowModel - Full (training loop) (***) :crit, ticket_57, after ticket_30 ms3, 5d
    Nr.30 ShadowModel - Minimal (precomputed signals) (***) :crit, ticket_30, after ticket_29 ms3, 5d
    Nr.29 ShadowModels - Intermediate (trained models) (***) :crit, ticket_29, after ms3, 5d
    Nr.64 LoRA-Leak :ticket_64, after ms3, 1d
    Nr.59 Add MIA  - SPV-MIA (LLM) (**) :ticket_59, after ticket_58 ticket_4 ms3, 3d
    Nr.41 Online-RMIA (***) :ticket_41, after ticket_43 ms3, 5d
    Nr.58 Add MIA  - Reference Model (LLM) (**) :ticket_58, after ms3, 3d
    Nr.43 Add MIA  - Offline-RMIA (***) :ticket_43, after ticket_29 ms3, 5d
    Nr.10 Add MIA  - Min-k prob LLM (*) :active, ticket_10, after ms3, 1d
    Nr.4 Add MIA  - Neighboorhood LLM (**) :active, ticket_4, after ms3, 3d
    Nr.62 Attack registry :ticket_62, after ticket_61 ticket_60 ms3, 1d
    Nr.61 Attack Card (Metadata, Threat Model) :ticket_61, after ms3, 1d
    Nr.60 Attack Settings Pydantic Schema :ticket_60, after ms3, 1d
    Nr.11 MIA Compatibility Check (***) :crit, ticket_11, after ticket_62 ms3, 5d
    Milestone end :milestone, ms4, after ticket_65 ticket_57 ticket_30 ticket_29 ticket_64 ticket_59 ticket_41 ticket_58 ticket_43 ticket_10 ticket_4 ticket_62 ticket_61 ticket_60 ticket_11, 0d
    section 5. Reconstruction & AIA extraction techniques
    Nr.45 First Reconstruction attack & abstract reconstruction attack (***) :crit, ticket_45, after ms4, 5d
    Nr.55 Add Reconstruction Attack Metrics :ticket_55, after ms4, 1d
    Nr.46 First Attribute Inference Attack & Abstract class (***) :ticket_46, after ms4, 5d
    Milestone end :milestone, ms5, after ticket_45 ticket_55 ticket_46, 0d
    section 6. High level interface : CLI & Report generation
    Nr.48 Automatic report generation (**) :ticket_48, after ms5, 3d
    Nr.47 Paname CLI (**) :ticket_47, after ms5, 3d
    Milestone end :milestone, ms6, after ticket_48 ticket_47, 0d
    section 7. Deployment
    Nr.54 Deployment on non-compatible python environments :crit, ticket_54, after ms6, 1d
    Milestone end :milestone, ms7, after ticket_54, 0d
    section 8. More on MIAs
    Nr.49 Build Adapters to instrument LeakPro (***) :ticket_49, after ms7, 5d
    Milestone end :milestone, ms8, after ticket_49, 0d
```
