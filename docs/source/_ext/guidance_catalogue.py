# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Load and validate the documentation catalogue without importing PANAME or Sphinx."""

import tomllib
from pathlib import Path
from typing import Any


CATALOGUE_PATH = Path(__file__).resolve().parents[2] / "guidance/taxonomy.toml"
FAMILIES = {"mia", "reconstruction", "discoverable_extraction"}


def load_catalogue(path: Path = CATALOGUE_PATH) -> dict[str, Any]:
    """Read documentation data and reject dangling references before publishing."""
    with path.open("rb") as stream:
        catalogue = tomllib.load(stream)
    tasks, backends, facts = (catalogue[key] for key in ("tasks", "backends", "facts"))

    def references(values: list[str], known: dict[str, Any], context: str) -> None:
        if not values or set(values) - known.keys():
            raise ValueError(f"{context}: expected nonempty references to {', '.join(known)}")

    if set(catalogue["taskLabels"]) != set(tasks):
        raise ValueError("taskLabels must describe every task")
    for key, fact in facts.items():
        if fact["group"] not in {"resources", "signals"} or not fact["label"] or not fact["help"]:
            raise ValueError(f"Invalid questionnaire fact: {key}")
        if fact["group"] == "signals" and not fact.get("wrapperMethods"):
            raise ValueError(f"Signal facts must identify their wrapper methods: {key}")
        if fact["related"]:
            references(fact["related"], facts, f"facts.{key}.related")
        if parent := fact.get("showIf"):
            references([parent], facts, f"facts.{key}.showIf")
            if parent == key or facts[parent].get("showIf"):
                raise ValueError(f"Question visibility must use an unconditional parent: {key}")
    for name, attack in catalogue["attacks"].items():
        references(attack["tasks"], tasks, f"attacks.{name}.tasks")
        if parent := attack.get("showIf"):
            references([parent], facts, f"attacks.{name}.showIf")
            if parent not in attack["requires"]:
                raise ValueError(f"Attack visibility must use a mandatory prerequisite: {name}")
        if (
            attack.get("approach") not in {"signal_mia", "learned_mia", "extraction"}
            or type(attack.get("cost")) is not int
            or attack["cost"] not in range(6)
            or not attack.get("computation")
        ):
            raise ValueError(f"Invalid recommendation cost or approach: {name}")
        if attack["family"] not in FAMILIES or not attack["brief"] or not attack["apiReference"]:
            raise ValueError(f"Invalid attack: {name}")
        for group in [[key] for key in attack["requires"]] + attack["any_of"]:
            references(group, facts, f"attacks.{name} prerequisites")
        for key, dependencies in attack.get("conditionalRequires", {}).items():
            references([key], facts, f"attacks.{name} conditional prerequisite")
            references(dependencies, facts, f"attacks.{name}.{key} dependencies")
    for section in ("examples", "wrappers"):
        for entry in catalogue[section]:
            references(entry["tasks"], tasks, f"{section} tasks")
            references([entry["backend"]], backends, f"{section} backend")
            if section == "examples":
                references(entry["families"], dict.fromkeys(FAMILIES), "example families")
            else:
                references(entry["signals"], facts, f"wrappers.{entry['name']}.signals")
                if any(not facts[key].get("wrapperMethods") for key in entry["signals"]):
                    raise ValueError(f"Wrapper signals must identify their methods: {entry['name']}")
    return catalogue
