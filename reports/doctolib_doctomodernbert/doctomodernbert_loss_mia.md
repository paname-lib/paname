# MIA Report — doctolib-lab/doctomodernbert-fr-base (LossMIA & Reference-based)

## Metadata

### Operator Metadata

| | |
|---|---|
| **Generated_by** | Entity name not specified |

### Execution Metadata

| | |
|---|---|
| **Used Paname commit** | 52bac0fb5d5172626ae33f5f80ef6aaaa5a63927 |
| **Report generation date** | 2026-10-08 |
| **Random state** | Random state not specified |

### Use-case Metadata

| | |
|---|---|
| **Target model** | doctolib-lab/doctomodernbert-fr-base |
| **Model wrapper** | Model Wrapper not specified |
| **Audit set** | 300 samples (150 members / 150 non-members) |

## Metrics

| MIA | AUC | TPR@1% | TPR@0.01% |
|--------|--------|--------|--------|
| LossMIA | 0.7566 | 0.0467 | 0.0467 |
| ReferenceBasedMIA | 0.6766 | 0.0000 | 0.0000 |

- **AUC**: Illustrates the performance of the classifier : formally, it is the area under the TPR@FPR curve for different values of FPR. Probabilistically, one can interpret that as the probability, given a {member, non-member} pair, that the mia score of the member is higher than the mia score of the non-member
- **TPR@1%**: Fraction of members that are classified as such when choosing an operating point where only 1% of actual non-members are classified as members
- **TPR@0.01%**: Fraction of members that are classified as such when choosing an operating point where only 0.01% of actual non-members are classified as members

## ROC Curves

![ROC curves](doctomodernbert_loss_mia_roc.png)

## Score Distributions

![Score distributions](doctomodernbert_loss_mia_scores.png)
