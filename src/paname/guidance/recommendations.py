# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Model-free compatibility rules, also usable without Jupyter."""

from paname.guidance.taxonomy import (
    ATTACK_CATALOG,
    TASKS,
    USE_CASE_CATALOG,
    AttackRecommendation,
    ExampleSpec,
    ModelProfile,
    Status,
)


def suggest_attacks(profile: ModelProfile) -> list[AttackRecommendation]:
    """Evaluate all attacks in the requested families, including exclusions and unknowns."""
    results = []
    for name, spec in ATTACK_CATALOG.items():
        if spec.family not in profile.families:
            continue
        missing, unknown, satisfied = [], [], []
        if profile.task not in spec.tasks:
            missing.append("Task unsupported by this catalogue entry: " + TASKS[profile.task][0])
        # Evaluate singleton requirements and OR groups with the same three-state rules.
        groups = tuple((key,) for key in spec.requires) + spec.any_of
        for group in groups:
            label = " OR ".join(group)
            available = [key for key in group if profile.facts.get(key) is True]
            if available:
                satisfied.append(" / ".join(available))
            elif all(profile.facts.get(key) is False for key in group):
                missing.append(label)
            else:
                unknown.append(label)
        status: Status = "incompatible" if missing else "needs_information" if unknown else "compatible"
        results.append(
            AttackRecommendation(
                name,
                spec.family,
                status,
                tuple(missing),
                tuple(unknown),
                tuple(satisfied),
                spec.source,
                spec.configuration,
            )
        )
    order = {"compatible": 0, "needs_information": 1, "incompatible": 2}
    return sorted(results, key=lambda result: (order[result.status], result.family, result.name))


def suggest_use_cases(profile: ModelProfile) -> list[ExampleSpec]:
    """Match the task and family; prioritize the backend, without claiming attack compatibility."""
    matches = [
        example
        for example in USE_CASE_CATALOG
        if profile.task in example.tasks and set(profile.families).intersection(example.families)
    ]
    return sorted(matches, key=lambda example: example.backend != profile.backend)
