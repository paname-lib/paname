<!--
# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT
-->

# Contributing

> **Public contributions are not open yet.** They will be possible only once the Contributor License
> Agreement (CLA) is finalized — track the progress on
> [issue #792](https://github.com/paname-lib/paname/issues/792).
> In the meantime, PANAME is developed and maintained by the PANAME Consortium
> (ANSSI, CNIL, Inria and PEReN) and is made public through this repository.
> The contribution process described in this guide will apply once public contributions are opened.

Welcome! This page is a guide for all contributors to the PANAME library.

## Summary

1. Install: `uv sync --dev --group docs`, then `uv run pre-commit install`.
2. Pick or open an issue (templates: `Bug`, `Feature`) — every PR needs one.
3. Branch from `origin/main` as `<issue_number>-<summary>`.
4. Add your code contribution.
5. Add tests.
6. Run `uv run poe check` (format, lint, typecheck, fast tests) before committing.
7. Commit with a purpose line, a description, `Fix #<issue_number>`, and `Assisted-by:` if AI-assisted.
8. Open a PR using a template, then request a reviewer once CI is green.

Details for each step are below.

## Documentation

To build the repository's Sphinx documentation (requires `--group docs`), run:

```bash
uv run poe docs
```

To clean previously generated documentation:

```bash
cd docs/ && uv run make clean
```

### French documentation

The French site is the same RST source tree rendered with the translations from
`docs/source/locale/fr` (gettext catalogs; untranslated strings fall back to English).
Notebooks and the API reference stay in English in both versions.

To build the French documentation:

```bash
uv run poe docs-fr
```

**Whenever you change an English RST page, refresh the French catalogs and commit
the result** — CI fails the docs i18n check when `docs/source/locale/fr` is stale:

```bash
uv run poe docs-i18n
```

Translate the new or modified `msgid` entries in `docs/source/locale/fr/LC_MESSAGES/*.po`
(the `#: file:line` comments point back to the English source). Leave the API reference
(`generated.po`) and notebook catalogs untranslated.

To check drift without regenerating anything, regenerate only the templates
(`cd docs && uv run --no-sync sphinx-build -q -b gettext source build/pot`) and run
`uv run --no-sync python docs/check_po_sync.py`, which reports per catalog any
`msgid` or flag mismatch.

The `find_your_start` questionnaire is data-driven: its French labels live in
`docs/guidance/taxonomy.fr.toml`, which must stay structurally identical to
`docs/guidance/taxonomy.toml` (validated by `tests/unit/test_guidance.py`).

## Interface stability & deprecation

PANAME is still a work in progress, so minor changes—and occasionally deeper architectural changes—may occur.
However, our goal is to keep core public interfaces (`paname.*`) as stable as possible:

- **Use `paname.experimental` for unsettled APIs**: features whose interface is not yet finalized belong under `paname.experimental` (and `paname experimental ...` CLI commands), which are explicitly unstable.
- **Prefer retro-compatible changes**: when modifying a core public interface, keep the previous signature or symbol working whenever possible and emit a `DeprecationWarning` specifying what replaces it and the target version for removal.
- **Schedule removals**: document the planned removal version in the issue/PR (and release notes/changelog) so deprecated interfaces are cleaned up on schedule.

## Undergoing development

### Communications

- Mailing list : paname-user-group@inria.fr

### Visualize ongoing development

- [Issue tracker](https://github.com/paname-lib/paname/issues).

## Issues

### Creating an issue

To create an issue, use one of the existing templates: `Bug` or `Feature` (Default).


### Issue labels

Issues may have one or multiple labels, to provide a raw visual classification of the underlying task and status.

 <details><summary>Issue labels classification</summary>


<br>

#### Issue template

**issue type**

- <span class="label" style="background-color: #9400d3; color: white;">type::feature-request</span> : discuss in meeting. Automatically set to issues with `Feature` (default) template.
- <span class="label" style="background-color: #c21e56; color: white;">type::bug</span> : can be added by any contributor encountering a bug. Automatically set to issues with `Bug` template.
- <span class="label" style="background-color: #c21e56; color: white;">type::bug::install</span> : installation-related bug
- <span class="label" style="background-color: #c21e56; color: white;">type::bug::dataset-io</span> : dataset I/O related bug
- <span class="label" style="background-color: #c813ec; color: white;">type::refactoring</span> : refactor or small fix


**issue priority labels**

- <span class="label" style="background-color: #ff7800; color: white;">priority::high</span>
- <span class="label" style="background-color: #ffa348; color: #1F1E24;">priority::medium</span> 
- <span class="label" style="background-color: #ffbe6f; color: #1F1E24;">priority::low</span>
- <span class="label" style="background-color: #ffbe6f; color: #1F1E24;">priority::on-hold</span>


**issue work task labels**

- <span class="label" style="background-color: #000000; color: white;">task::dev-scientific</span> : e.g. extraction technique implementation or helpers/utils
- <span class="label" style="background-color: #000000; color: white;">task::dev</span> : non-ml related development
- <span class="label" style="background-color: #6699cc; color: white;">task::architecture</span> : architecture design
- <span class="label" style="background-color: #e6e6fa; color: #1F1E24;">task::documentation</span> : Sphinx-style documentation
- <span class="label" style="background-color: #e6e6fa; color: #1F1E24;">task::documentation-tutorial</span> : tutorials
- <span class="label" style="background-color: #330066; color: white;">task::meeting</span> : meetings

**issue work advancement status labels**

- <span class="label" style="background-color: #8ff0a4; color: #1F1E24;">status::wip</span> : issues currently being worked on
- <span class="label" style="background-color: #57e389; color: #1F1E24;">status::review-welcome</span> : PR related to issue is open to optional review
- <span class="label" style="background-color: #009966; color: white;">status::review-ready</span> : PR related to issue is currently under / asking for review

</details>

## Pull requests

Each contribution must be made via a pull request. Each pull request must be associated to an existing issue.

PRs that affect the main interfaces are critical, please scope a limited PR to the proposed interface changed.

Our current convention for branch names is the following: `<issue_number>-<summary>`, where `<summary>` simplified summary of the contents of the git branch. For example: `git checkout -b 28-add-dockerfile`

Keep your branch on your personal fork of the project and request a merge off of that branch. Pull requests should be in Draft until they are ready for review. While in draft mode, you can ask for feedback, however you will still need to go through the code review process before your code is merged.

<details> <summary>Creating a branch</summary>

From `origin/main`, you could run the following:

```bash
git fetch origin
git checkout -b <issue_number>-<summary> origin/main
```

</details>

When creating a pull request, abide by an existing PR template and make sure to follow its guidelines (i.e., acceptance checklist).

<details> <summary>Pull conflicts</summary>

If there are conflicts with `origin/main`, you will need to resolve them before you can perform the merge.

One possible workflow could be as follows:

1. Ensure the branch is up to date
```bash
git checkout main
git pull
```

2. Pull on main and solve potential conflicts.
```bash
git checkout -b my_current_branch
git merge main
```

3. Open a pull request.

</details>

### Code review

Once the changes associated with the pull request are deemed satisfactory, you can remove the Draft setting for your PR and request a code review by selecting a **Reviewer** on the pull request interface. If you are looking for a reviewer, you can ping the @paname-lib/team-merge team. Review can be done by anyone in the @paname-lib/core-dev team, but only team-merge can do the final merge.

For a pull request to be accepted, it must pass all continuous integration tests (see the section below on code quality), but more generally, the implemented code must work beyond unit tests.

Code review ensures that the code written works correctly, is understandable to a third party, and complies with the library's code standards. At the end of a code review, the reviewer may request changes to the code. Once the changes have been made, the contributor must request another review from the same reviewer.

When reviewing code, make sure to use the "Start Review" functionality of github, as opposed to giving one-off comments. This way, once all comments are taken care of, there is a clear approval of the code to make merging easy.

### AI-assisted contributions

Contributions produced with the help of AI coding assistants are welcome, under the same review standards as any other code. The contributor remains responsible for every line submitted.

- Add the following trailer to every commit where AI generated or substantially edited content, and state in the PR description which parts were AI-assisted:

  ```git
  Assisted-by: <tool / model name>
  ```
- Coding agents are given project-specific instructions in [`AGENTS.md`](AGENTS.md) (commands, core interfaces, testing rules). Keep it up to date when you change tooling or core interfaces.

### Notebook documentation

When adding a notebook under `examples/cookbook/`, add a matching `.nblink`
file under `docs/source/examples/`. Its JSON `path` must point to the notebook
relative to the `.nblink` file; see
[`1.mia_getting_started.nblink`](docs/source/examples/1.mia_getting_started.nblink)
for an example. Add the notebook to the Examples toctree in
[`docs/source/examples/index.rst`](docs/source/examples/index.rst).

Run `uv run poe docs` to check the documentation. Notebooks are rendered with their saved outputs and are not executed during the build.

## Code quality

### Commit messages

Commits added to main should have precise messages. Ideally, each commit should take the following form:

```git
Purpose of the change

Description of the changes made, over several lines.

You can use several paragraphs to
explain your motivations and reasoning in detail.

Fix #<issue_number> (mention associated tickets for follow-up)
Assisted-by: <tool / model name> (only if AI-assisted, see above)
```

### Linting

The code is tested with linters (as well as `pytest`, see below) in the continuous integration pipeline associated with the project, and a pull request is only accepted when all tests pass. The CI configuration uses:

- `ruff` for code formatting, import sorting and linting,
- `pylint` for code analysis,
- `pyright` for type checking.


Development commands are defined once, as [poethepoet](https://poethepoet.natn.io/) tasks in the `[tool.poe.tasks]` section of `pyproject.toml`. Run `uv run poe` to list them; extra arguments are forwarded to the underlying tool (e.g. `uv run poe test-fast -k lira`). If a command changes, update it there rather than in the docs.

To run the static analysis tools (checkers and fix), use:

```bash
uv run poe check      # everything required before a commit: format, lint, typecheck, test-fast
uv run poe format     # ruff format
uv run poe lint       # ruff check --fix, then pylint (code analysis & scoring)
uv run poe typecheck  # pyright. Use # type: ignore to ignore a specific line
```

### Deprecation warnings

Follow the same convention as scikit-learn when marking functionality as deprecated:

- Use `FutureWarning` for an API whose signature is **going to change** (the old code is still
  the active path). `FutureWarning` is visible to end users at the default warning level.
- Use `DeprecationWarning` only once the **new API is in place** and the old code is being
  prepared for removal. `DeprecationWarning` is suppressed by default except under `__main__`
  or `-W`, which is appropriate for developer-facing removal notices.

### Tests

The `pytest` library is used for testing. Code contributed to the library must be systematically tested with an extensive coverage. To test locally:

```bash
uv run poe test-fast  # fast subset, without Hugging Face downloads
uv run poe test-all   # all tests
```

> Some tests use `pytest.importorskip` and will be automatically skipped if the corresponding optional dependencies (extras) are not installed. To enable these tests, install the appropriate extra (e.g., `--extra diffusion`, `--extra gguf-llm`, etc.) as described in the installation section of the README.


Other configurations are also possible running directly with the `pytest` native options:

```bash
uv run pytest -m "huggingface" # run all Hugging Face usecases on CPU
uv run pytest -m "notebook"                       # run only notebooks exported as tests
```

There is also an extensive option to execute tests on different versions of Python by mimicking `tox`. Run it as follows:

```bash
uv run poe test-py-all      # isolated tests for py311, py312, py313, and py314 sequentially
```


### `pre-commit`

[`pre-commit`](https://pre-commit.com/) runs our custom hooks on every commit and push to automatically point out issues in code. These hooks run the same linting and licensing tests as the CI pipeline (see `.pre-commit-config.yaml`) hence help keeping clean and efficient PRs.

> [!NOTE]
> The `pre-commit` hooks are configured to run in **check-only** mode. They will not modify your code automatically. You must run the formatters manually (`uv run poe format`, see above) if the hooks fail.
> Also note that `pylint`, `reuse`, and `licensecheck` are configured to run only on `pre-push` to save time during local development.

To initialize pre-commit, please run:

```bash
uv run pre-commit install
```

To manually run the hooks on all files:

```bash
uv run poe hooks
```

To temporarily bypass commit or push hooks, you can add the `--no-verify` flag:

```bash
git commit --no-verify
git push --no-verify
```

As this project uses also Git LFS you may encounter conflicts with pre-push hooks if you configure Git LFS after `pre-commit`. Remove hooks (by deleting the folder `.git/hooks`), then re-install Git LFS and finally run `pre-commit install`.
