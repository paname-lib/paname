# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Expose the existing guidance catalogue to a standalone Sphinx questionnaire."""

import json

from docutils import nodes
from sphinx.application import Sphinx
from sphinx.util.docutils import SphinxDirective

from docs.questionnaire.generate import OUTPUT_DIRECTORY, generate
from docs.source._ext.guidance_catalogue import CATALOGUE_PATH, load_catalogue


class GuidanceDirective(SphinxDirective):
    """Embed data at build time: the questionnaire needs neither Python nor a server."""

    def run(self) -> list[nodes.Node]:
        self.env.note_dependency(str(CATALOGUE_PATH))
        payload = load_catalogue()
        # JSON is embedded as text, never interpreted as HTML or executable code.
        data = json.dumps(payload).replace("<", "\\u003c")
        markup = (
            '<div id="paname-guidance" class="paname-guidance"></div>'
            f'<script id="paname-guidance-data" type="application/json">{data}</script>'
        )
        return [nodes.raw("", markup, format="html")]


def build_questionnaire(app: Sphinx) -> None:
    """Build the PDF before Sphinx resolves downloads and reads the questionnaire."""
    if app.builder.format == "html":
        generate(CATALOGUE_PATH, OUTPUT_DIRECTORY)


def setup(app: Sphinx) -> dict[str, bool | int]:
    app.connect("builder-inited", build_questionnaire)
    app.add_directive("paname-guidance", GuidanceDirective)
    app.add_js_file("guidance.js", loading_method="defer")
    return {"parallel_read_safe": True, "parallel_write_safe": True, "env_version": 2}
