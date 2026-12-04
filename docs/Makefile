# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

# Minimal makefile for Sphinx documentation
#

# You can set these variables from the command line, and also
# from the environment for the first two.
SPHINXOPTS    ?=
SPHINXBUILD   ?= sphinx-build
SOURCEDIR     = source
BUILDDIR      = build

# Put it first so that "make" without argument is like "make help".
help:
	@$(SPHINXBUILD) -M help "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

# Remove build output and generated autosummary stubs. Stale stubs for
# renamed/removed modules would otherwise be rebuilt and warn on every build.
clean:
	rm -rf "$(BUILDDIR)" "$(SOURCEDIR)/generated"
	@$(RM_MO)

# Plain "make html" rebuilds from scratch: unchanged pages would otherwise
# keep their old HTML (old theme/styles) in $(BUILDDIR), producing a site
# whose pages do not match.
html: clean
	@$(SPHINXBUILD) -M html "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)
	@$(RM_MO)

# French build: same source tree, PANAME_DOCS_LANG=fr selects the translations
# from $(SOURCEDIR)/locale. The site is written INSIDE the English output dir,
# under fr/, so the local tree ($(BUILDDIR)/html + $(BUILDDIR)/html/fr) has the
# exact layout of the deployed site (/docs/ + /docs/fr/) and the language
# switcher links work in both. Note: "make html" cleans first and removes the
# French site; run "make html-fr" again afterwards.
html-fr: clean-fr
	@PANAME_DOCS_LANG=fr $(SPHINXBUILD) -b html "$(SOURCEDIR)" "$(BUILDDIR)/html/fr" $(SPHINXOPTS) $(O)
	@$(RM_MO)

# sphinx-build compiles .po -> .mo in place under the source locale dir; the
# compiled files are build artifacts (gitignored), so remove them after a build.
RM_MO = if [ -d "$(SOURCEDIR)/locale" ]; then find "$(SOURCEDIR)/locale" -name '*.mo' -delete; fi

clean-fr:
	rm -rf "$(BUILDDIR)/html/fr"

.PHONY: help Makefile clean clean-fr html html-fr

# Catch-all target: route all unknown targets to Sphinx using the new
# "make mode" option.  $(O) is meant as a shortcut for $(SPHINXOPTS).
%: Makefile
	@$(SPHINXBUILD) -M $@ "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)
