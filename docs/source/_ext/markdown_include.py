# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Minimal Sphinx directive to embed a Markdown file as HTML without extra dependencies."""

import re
from pathlib import Path

import markdown
from docutils import nodes
from docutils.parsers.rst import directives
from sphinx.application import Sphinx
from sphinx.util.docutils import SphinxDirective


_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_LEADING_H1_RE = re.compile(r"^\s*#\s+[^\n]+\n?")


class MarkdownIncludeDirective(SphinxDirective):
    """Render a Markdown file (relative to Sphinx srcdir) as raw HTML."""

    required_arguments = 1
    option_spec = {
        "strip-title": directives.flag,
    }

    def run(self) -> list[nodes.Node]:
        target = (Path(self.env.srcdir) / self.arguments[0]).resolve()
        self.env.note_dependency(str(target))
        text = target.read_text(encoding="utf-8")
        text = _HTML_COMMENT_RE.sub("", text).strip()
        if "strip-title" in self.options:
            text = _LEADING_H1_RE.sub("", text, count=1).strip()
        if not text:
            return []
        html = markdown.markdown(text, extensions=["fenced_code", "tables"])
        return [nodes.raw("", html, format="html")]


def setup(app: Sphinx) -> dict[str, bool | int]:
    app.add_directive("markdown-include", MarkdownIncludeDirective)
    return {"parallel_read_safe": True, "parallel_write_safe": True, "env_version": 1}
