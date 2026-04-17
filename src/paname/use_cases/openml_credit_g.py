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
# Bioresponse : 10596173
# Credit G : 10596215


OPENML_CREDIT_G = build_openml_use_case_from_run(run_id=10596173, shadow_training_mode="transductive")
