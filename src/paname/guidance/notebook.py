# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Jupyter questionnaire and HTML view for attack guidance.

No models or datasets are imported or loaded. File links are relative to the
repository-root notebook. The widget dependency is confined to this module.
"""

from html import escape
from typing import cast

import ipywidgets as widgets
from IPython.display import display

from paname.guidance.recommendations import suggest_attacks, suggest_use_cases
from paname.guidance.taxonomy import (
    ATTACK_CATALOG,
    BACKENDS,
    FACTS,
    TASKS,
    AttackRecommendation,
    Family,
    ModelProfile,
    ProfileInput,
)


Answer = str | tuple[Family, ...] | bool | None


def render_results(profile: ModelProfile) -> str:
    """Build escaped HTML with file links relative to this root-level notebook."""
    rows = []
    labels = {
        "compatible": "Compatible with declared capabilities",
        "needs_information": "Needs information",
        "incompatible": "Not applicable with declared capabilities",
    }
    for result in suggest_attacks(profile):
        details = []
        for prefix, values in (("Available", result.satisfied), ("Missing", result.missing), ("Check", result.unknown)):
            if values:
                details.append(f"<b>{prefix}:</b> {escape('; '.join(values))}")
        details.append(escape(result.configuration))
        rows.append(
            f"<tr><td><a href='{escape(result.source, quote=True)}'>{escape(result.name)}</a>"
            f"<br>{result.family}</td><td>{labels[result.status]}</td><td>{'<br>'.join(details)}</td></tr>"
        )
    examples = []
    for example in suggest_use_cases(profile):
        backend_note = "same backend" if example.backend == profile.backend else "adapt backend"
        examples.append(
            f"<li><a href='{escape(example.path, quote=True)}'>{escape(example.path)}</a> — "
            f"{escape(example.purpose)} ({backend_note})</li>"
        )
    return (
        "<h3>Attack compatibility</h3><p>Compatibility is conditional on the declared facts and correct wrapper/data "
        "implementations. Configure the attack before running it; this is not a performance ranking. "
        "Fact identifiers are documented in paname.guidance.taxonomy.FACTS.</p>"
        "<table><thead><tr><th>Attack / family</th><th>Status</th><th>Reasons and configuration</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table><h3>Starting points to adapt</h3>"
        + (
            f"<ul>{''.join(examples)}</ul>"
            if examples
            else "<p>No exact task example is catalogued. Start with "
            "<a href='examples/cookbook/quickstart/3.custom_model.ipynb'>the custom model notebook</a>.</p>"
        )
        + "<p>Examples are templates, not guarantees of compatibility or validated training membership. "
        "For MIA evaluation, use a membership-labelled audit dataset. Reconstruction candidates need independent "
        "validation against training data when available.</p>"
    )


class GuidanceWizard:
    """Clickable questionnaire; updates the supplied profile dictionary as answers change.

    Completed recommendations are available as ``profile`` and ``results``.
    Revising answers invalidates those results until completion.
    """

    def __init__(self, profile: ProfileInput | None = None) -> None:
        self.profile: ModelProfile | None = None
        self.results: list[AttackRecommendation] = []
        self.model = profile if profile is not None else {}
        # Validate supplied values without selecting defaults for unanswered questions.
        initial = ModelProfile(
            task=self.model.get("task") or "causal_lm",
            backend=self.model.get("backend") or "other",
            families=self.model.get("families", ("mia", "reconstruction")),
            facts=self.model.get("facts", {}).copy(),
        )
        self.answers: dict[str, Answer] = dict(initial.facts)
        for key in ("families", "task", "backend"):
            value = self.model.get(key)
            if value is not None:
                self.answers[key] = value
        self.step = 0
        self.panel = widgets.VBox()
        self.back = widgets.Button(description="Back", icon="arrow-left")
        self.next = widgets.Button(description="Next", icon="arrow-right", button_style="primary")
        self.restart = widgets.Button(description="Start again", icon="refresh")
        self.back.on_click(self.go_back)
        self.next.on_click(self.advance)
        self.restart.on_click(self.reset)
        self.view = widgets.VBox([self.panel, widgets.HBox([self.back, self.next, self.restart])])
        self.render()

    def question_keys(self) -> list[str]:
        keys = ["families", "task", "backend"]
        task = self.answers.get("task")
        families = cast(tuple[Family, ...], self.answers.get("families") or ("mia", "reconstruction"))
        relevant = [spec for spec in ATTACK_CATALOG.values() if spec.family in families and task in spec.tasks]
        required = {key for spec in relevant for key in spec.requires}
        required.update(key for spec in relevant for group in spec.any_of for key in group)
        return keys + [key for key in FACTS if key in required]

    def invalidate(self, change: dict) -> None:
        key = self.question_keys()[self.step]
        if key in {"families", "task"}:
            self.answers = {
                name: value for name, value in self.answers.items() if name in {"families", "task", "backend"}
            }
        self.answers[key] = change["new"]
        self.sync_profile()
        self.profile = None
        self.results = []
        self.next.disabled = change["new"] is None if key in {"families", "task", "backend"} else False

    def render(self) -> None:
        keys = self.question_keys()
        key = keys[self.step]
        self.back.disabled = self.step == 0
        self.next.layout.display = ""
        self.next.description = "Show results" if self.step == len(keys) - 1 and self.step >= 2 else "Next"
        if key == "families":
            title, help_text = "Which attacks would you like to explore?", "Both families are supported."
            options = [
                ("Choose…", None),
                ("Membership inference", ("mia",)),
                ("Reconstruction", ("reconstruction",)),
                ("Both", ("mia", "reconstruction")),
            ]
        elif key == "task":
            title, help_text = "What does your model do?", "Choose the task, not only the input modality."
            options = [("Choose…", None)] + [(label, name) for name, (label, _) in TASKS.items()]
        elif key == "backend":
            title, help_text = (
                "Which backend do you use?",
                "Used to prioritize examples; it does not imply any capability.",
            )
            options = [("Choose…", None)] + [(label, name) for name, label in BACKENDS.items()]
        else:
            title, help_text = FACTS[key]
            options = [("I don't know", None), ("Yes", True), ("No", False)]
        self.choice = widgets.RadioButtons(
            options=options, value=self.answers.get(key), layout=widgets.Layout(width="100%")
        )
        self.choice.observe(self.invalidate, names="value")
        self.next.disabled = key in {"families", "task", "backend"} and self.choice.value is None
        self.panel.children = (
            widgets.HTML(f"<p>Question {self.step + 1} · {escape(key)}</p><h3>{escape(title)}</h3>"),
            widgets.HTML(f"<p>{escape(help_text)}</p>"),
            self.choice,
        )

    def advance(self, _button: widgets.Button) -> None:
        key = self.question_keys()[self.step]
        self.answers[key] = self.choice.value
        self.sync_profile()
        if self.step < len(self.question_keys()) - 1:
            self.step += 1
            self.render()
            return
        self.profile = ModelProfile(
            task=cast(str, self.answers["task"]),
            backend=cast(str, self.answers["backend"]),
            families=cast(tuple[Family, ...], self.answers["families"]),
            facts={key: cast(bool | None, value) for key, value in self.answers.items() if key in FACTS},
        )
        self.results = suggest_attacks(self.profile)
        self.panel.children = (widgets.HTML(render_results(self.profile)),)
        self.next.layout.display = "none"
        self.back.disabled = False

    def go_back(self, _button: widgets.Button) -> None:
        # From the result page return to the final question; otherwise go one step back.
        if self.profile is None:
            self.step = max(0, self.step - 1)
        self.profile = None
        self.results = []
        self.render()

    def reset(self, _button: widgets.Button) -> None:
        self.answers.clear()
        self.sync_profile()
        self.step = 0
        self.profile = None
        self.results = []
        self.render()

    def sync_profile(self) -> None:
        """Keep the notebook's editable dictionary in sync with the current answers."""
        self.model.update(
            task=cast(str | None, self.answers.get("task")),
            backend=cast(str | None, self.answers.get("backend")),
            families=cast(tuple[Family, ...], self.answers.get("families") or ("mia", "reconstruction")),
            facts={key: cast(bool | None, value) for key, value in self.answers.items() if key in FACTS},
        )

    def display(self) -> None:
        display(self.view)
