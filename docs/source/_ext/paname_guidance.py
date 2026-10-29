# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Expose the existing guidance catalogue to a standalone Sphinx questionnaire."""

import json
from dataclasses import asdict
from pathlib import Path

from docutils import nodes
from sphinx.application import Sphinx
from sphinx.util.docutils import SphinxDirective

from paname.guidance import taxonomy
from paname.guidance.taxonomy import ATTACK_CATALOG, BACKENDS, TASKS, USE_CASE_CATALOG


REPOSITORY_BLOB_URL = "https://code.peren.gouv.fr/peren/2025-paname/paname/-/blob/sprintv2/"
CUSTOM_NOTEBOOK = "examples/cookbook/quickstart/3.custom_model.ipynb"


class GuidanceDirective(SphinxDirective):
    """Embed data at build time: the questionnaire needs neither Python nor a server."""

    def run(self) -> list[nodes.Node]:
        self.env.note_dependency(str(Path(taxonomy.__file__).resolve()))
        payload = {
            "tasks": {key: value[0] for key, value in TASKS.items()},
            "backends": BACKENDS,
            "attacks": {name: asdict(spec) for name, spec in ATTACK_CATALOG.items()},
            "examples": [asdict(example) for example in USE_CASE_CATALOG],
            "customNotebook": CUSTOM_NOTEBOOK,
            "repositoryBlobUrl": REPOSITORY_BLOB_URL,
        }
        # JSON is embedded as text, never interpreted as HTML or executable code.
        data = json.dumps(payload).replace("<", "\\u003c")
        markup = (
            '<div id="paname-guidance" class="paname-guidance"></div>'
            f'<script id="paname-guidance-data" type="application/json">{data}</script>'
        )
        return [nodes.raw("", markup, format="html")]


def setup(app: Sphinx) -> dict[str, bool | int]:
    app.add_directive("paname-guidance", GuidanceDirective)
    app.add_css_file("guidance.css")
    app.add_js_file("guidance.js", loading_method="defer")
    return {"parallel_read_safe": True, "parallel_write_safe": True, "env_version": 1}
