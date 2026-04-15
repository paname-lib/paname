# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Jinja2 templates for use case code generation and model card generation."""

SKLEARN_OPENML_USE_CASE_TEMPLATE = '''\
"""
Dataset : {{ metadata.dataset_name }} from OpenML (data_id={{ metadata.openml_data_id }}).
Target Model : Scikit-learn {{ metadata.model_name }}.
Fine-tuning : NO
"""

# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
{%- if task_type == "classification" %}

from {{ model_import_module }} import {{ metadata.model_name }}

from paname.io.dataset import MIADataset
from paname.signal_extraction.model_wrappers.sklearn import ScikitClassifierWrapper
from paname.use_cases.sklearn_helpers import build_mia_dataset_from_x_y_membership, build_sklearn_use_case
{%- else %}

from {{ model_import_module }} import {{ metadata.model_name }}

from paname.io.dataset import MIADataset
from paname.signal_extraction.model_wrappers.sklearn import ScikitRegressorWrapper
from paname.use_cases.sklearn_helpers import build_mia_dataset_from_x_y_membership, build_sklearn_use_case
{%- endif %}

_N_MEMBERS = {{ n_members }}
_N_NON_MEMBERS = {{ n_non_members }}
_N_SAMPLES = _N_MEMBERS + _N_NON_MEMBERS


def _build_dataset() -> MIADataset:
    data = fetch_openml(data_id={{ metadata.openml_data_id }}, as_frame=True, parser="auto")
    df = data.frame

    {%- if task_type == "classification" %}
    le = LabelEncoder()
    y_all = le.fit_transform(df[data.target_names[0]])
    {%- else %}
    y_all = df[data.target_names[0]].to_numpy(dtype=np.float32)
    {%- endif %}

    X_all = df.drop(columns=data.target_names)
    cat_cols = X_all.select_dtypes(include=["category", "object"]).columns.tolist()
    num_cols = X_all.select_dtypes(include=["number"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols),
        ]
    )
    X_processed = preprocessor.fit_transform(X_all).astype(np.float32)

    rng = np.random.RandomState(42)
    indices = rng.permutation(len(X_processed))[:_N_SAMPLES]
    X = X_processed[indices]
    y = y_all[indices]

    membership = [True] * _N_MEMBERS + [False] * _N_NON_MEMBERS
    return build_mia_dataset_from_x_y_membership(X, y, membership)


{{ constant_name }} = build_sklearn_use_case(
    dataset_name="openml-{{ metadata.dataset_name | lower | replace(' ', '-') }}",
    model_name="{{ metadata.model_name }}",
    model_blueprint={{ metadata.model_name }}({{ model_kwargs_str }}),
    wrapper_class=Scikit{{ "Classifier" if task_type == "classification" else "Regressor" }}Wrapper,
    dataset_factory=_build_dataset,
)
'''

HF_CAUSAL_LM_USE_CASE_TEMPLATE = '''\
"""
Dataset : {{ metadata.hf_datasets[0] if metadata.hf_datasets else "N/A" }}.
Target Model : {{ metadata.hf_model_id }}.
Fine-tuning : NO (pre-trained)
"""

# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import functools

from paname.io.dataset import MIADataset
from paname.signal_extraction.model_wrappers.huggingface_lm import HuggingfaceCausalLMWrapper
from paname.use_cases.base import PanameUseCase
from paname.use_cases.huggingface_text_helpers import (
    huggingface_dataloader_builder,
    load_causal_language_model_and_tokenizer,
)


_MODEL_ID = "{{ metadata.hf_model_id }}"


@functools.lru_cache(maxsize=1)
def _load_model_wrapper() -> HuggingfaceCausalLMWrapper:
    model, tokenizer = load_causal_language_model_and_tokenizer(_MODEL_ID)
    return HuggingfaceCausalLMWrapper(model=model, tokenizer=tokenizer)


def _load_audit_dataset() -> MIADataset:
    # TODO: Load membership-annotated dataset for {{ metadata.hf_model_id }}
    # This requires knowing which data was in the training set.
    raise NotImplementedError(
        "Audit dataset loading must be implemented for {{ metadata.hf_model_id }}. "
        "You need to define which samples are members (training data) vs non-members."
    )


{{ constant_name }} = PanameUseCase(
    name="{{ use_case_name }}",
    model_wrapper_factory=_load_model_wrapper,
    audit_dataset_factory=_load_audit_dataset,
    dataloader_builder=huggingface_dataloader_builder,
    target_model_name=_MODEL_ID,
)
'''

MODEL_CARD_TEMPLATE = '''\
# Model Card: {{ metadata.model_name }}

## Overview

| Field | Value |
|-------|-------|
| **Source** | {{ metadata.source }} |
| **Model** | `{{ metadata.model_name }}` |
| **Dataset** | {{ metadata.dataset_name }} |
| **Task** | {{ metadata.task_type }} |
| **Framework** | {{ metadata.framework }} |
{% if metadata.license %}| **License** | {{ metadata.license }} |
{% endif %}

## Dataset
{% if metadata.openml_data_id %}
- OpenML ID: [{{ metadata.openml_data_id }}]({{ metadata.dataset_url }})
{% endif %}
{% if metadata.n_samples %}- Samples: {{ metadata.n_samples }}{% endif %}
{% if metadata.n_features %}- Features: {{ metadata.n_features }}{% endif %}
{% if metadata.target_column %}- Target: `{{ metadata.target_column }}`{% endif %}

{% if metadata.description %}
### Description

{{ metadata.description }}
{% endif %}

{% if metadata.paper_citation %}
## Citation

{{ metadata.paper_citation }}
{% endif %}

{% if metadata.hf_model_id %}
## HuggingFace Hub

- Model: [{{ metadata.hf_model_id }}](https://huggingface.co/{{ metadata.hf_model_id }})
{% if metadata.hf_datasets %}- Training data: {% for ds in metadata.hf_datasets %}`{{ ds }}`{% if not loop.last %}, {% endif %}{% endfor %}{% endif %}
{% if metadata.hf_arxiv_ids %}- Papers: {% for aid in metadata.hf_arxiv_ids %}[arxiv:{{ aid }}](https://arxiv.org/abs/{{ aid }}){% if not loop.last %}, {% endif %}{% endfor %}{% endif %}
{% endif %}

## PANAME Audit

Use case registered as `{{ constant_name }}`.

```bash
python scripts/run_mia.py run-mia {{ constant_name }} --mias Loss
```
'''
