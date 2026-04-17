"""
Dataset : OpenML credit-g (task 31) — binary classification (good/bad credit).
Target Model : RandomForestClassifier (run 10596215, uploaded 2026-04-10).
Fine-tuning : NO

uv run python scripts/run_mia.py run-mia --use-case-name OPENML_CREDIT_G --mias Loss
"""

# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

from paname.use_cases.openml_helpers import build_openml_use_case_from_run


# WORKING RUN ids in OpenML
# Credit G : 10596215
# Iris : 10596210
# Breast Cancer Wisconsin : 10596124
# Steel Plate: 10596115

# TO TEST

# Fishing Website : 10596065
# Blood Transfusion : 10596061

# OpenML server problem
# Bank-marketing : 4274142 --> ValueError: Run does not contain output_data (OpenML server error?)
# Splice 4274128  --> ValueError: Run does not contain output_data (OpenML server error?)


# NOT WORKING


# Zoo : 10596201
""" BUG DUE TO CLASSIF CLASSES DIFFERENT BETWEEN SPLITS
    raise ValueError('all input arrays must have the same shape')
ValueError: all input arrays must have the same shape
"""

# Phonemes : 518605
""" 
ValueError: No extension registered which can handle flow: 2328 (classif.randomForest). 
"""

# Credit Approval : 10596122
"""
  File "pyarrow/array.pxi", line 46, in pyarrow.lib._sequence_to_array
  File "pyarrow/error.pxi", line 155, in pyarrow.lib.pyarrow_internal_check_status
  File "pyarrow/error.pxi", line 92, in pyarrow.lib.check_status
pyarrow.lib.ArrowInvalid: Could not convert 'b' with type str: tried to convert to double
"""

# Blood transfusion : 511972
""" 
  File "/home/raphael/repos/paname_worktrees/paname/.venv/lib/python3.12/site-packages/openml/extensions/functions.py", line 76, in get_extension_by_flow
    raise ValueError(
ValueError: No extension registered which can handle flow: 2304 (classif.boosting). 
"""

# Adult 3990257
""" 
  File "/usr/lib/python3.12/importlib/__init__.py", line 90, in import_module
    return _bootstrap._gcd_import(name[level:], package, level)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
ModuleNotFoundError: No module named 'sklearn.preprocessing.imputation'
"""

# Wine quality 10596197
""" 
    raise ValueError(
ValueError: No extension registered which can handle flow: 126371 (torch-gen-benchmark). 
"""

# /!\ BIG ??
# Bioresponse : 10596173

# Car : 8941370 --> not working due to hyperimp dependency

OPENML_CREDIT_G = build_openml_use_case_from_run(run_id=518605, shadow_training_mode="transductive")
