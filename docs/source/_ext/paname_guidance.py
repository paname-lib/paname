# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Expose the existing guidance catalogue to a standalone Sphinx questionnaire."""

import json

from docutils import nodes
from sphinx.application import Sphinx
from sphinx.util.docutils import SphinxDirective

from docs.source._ext.guidance_catalogue import CATALOGUE_FR_PATH, CATALOGUE_PATH, load_catalogue, load_catalogue_fr


class GuidanceDirective(SphinxDirective):
    """Embed data at build time: the questionnaire needs neither Python nor a server."""

    def run(self) -> list[nodes.Node]:
        self.env.note_dependency(str(CATALOGUE_PATH))
        self.env.note_dependency(str(CATALOGUE_FR_PATH))
        # guidance.js picks the catalogue by <html lang>; EN is the fallback.
        payload = {"en": load_catalogue(), "fr": load_catalogue_fr()}
        # JSON is embedded as text, never interpreted as HTML or executable code.
        data = json.dumps(payload).replace("<", "\\u003c")
        markup = (
            '<div id="paname-guidance" class="paname-guidance"></div>'
            f'<script id="paname-guidance-data" type="application/json">{data}</script>'
        )
        return [nodes.raw("", markup, format="html")]


def setup(app: Sphinx) -> dict[str, bool | int]:
    app.add_directive("paname-guidance", GuidanceDirective)
    app.add_js_file("guidance.js", loading_method="defer")
    return {"parallel_read_safe": True, "parallel_write_safe": True, "env_version": 2}
