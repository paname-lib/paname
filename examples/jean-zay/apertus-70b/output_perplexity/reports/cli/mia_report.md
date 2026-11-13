# MIA Report — run APERTUS70B_CANARIES with mias Perplexity

*Rapport généré par PANAME v0.1 (Build Could not retrieve) officiel.*

## Metadata

### Operator Metadata

| | |
|---|---|
| **Generated_by** | Entity name not specified |

### Execution Metadata

| | |
|---|---|
| **Used Paname commit** | Could not retrieve |
| **Report generation date** | 2026-10-29 |
| **Random state** | Random state not specified |

### Use-case Metadata

| | |
|---|---|
| **Target model** | /models/Apertus-70B-Instruct-2509 |
| **Model wrapper** | Model Wrapper not specified |
| **Audit set** | 86016 samples (43008 members / 43008 non-members) |

## Metrics

| MIA | AUC | TPR@1% | TPR@0.01% |
|--------|--------|--------|--------|
| PerplexityMIA | 1.0000 | 1.0000 | 1.0000 |

- **AUC**: Illustrates the performance of the classifier : formally, it is the area under the TPR@FPR curve for different values of FPR. Probabilistically, one can interpret that as the probability, given a {member, non-member} pair, that the mia score of the member is higher than the mia score of the non-member
- **TPR@1%**: Fraction of members that are classified as such when choosing an operating point where only 1% of actual non-members are classified as members
- **TPR@0.01%**: Fraction of members that are classified as such when choosing an operating point where only 0.01% of actual non-members are classified as members

## ROC Curves

![ROC curves](mia_report_roc.png)

## Score Distributions

![Score distributions](mia_report_scores.png)

---

Rapport généré par PANAME v0.1 (Build Could not retrieve) officiel. Ce rapport est un outil d'aide à la décision technique et ne constitue pas une certification de conformité juridique délivrée par la CNIL.
