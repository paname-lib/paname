<!--
# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense
-->

<h1>Contributing</h1>

Welcome! This page is a guide for all contributors to the PANAME library.

<h2>Summary</h2>

1. Install: `uv sync --group <cpu|mac|cu126|cu130> --dev --group docs`, then `uv run pre-commit install`.
2. Pick or open an issue (templates: `Bug`, `Feature`, `Refactoring`) — every MR needs one.
3. Branch from `origin/main` as `<issue_number>-<summary>`.
4. Add your code contribution.
5. Add tests.
6. Run `uv run poe check` (format, lint, typecheck, fast tests) before committing.
7. Commit with a purpose line, a description, `Fix #<issue_number>`, and `Assisted-by:` if AI-assisted.
8. Open an MR using a template, then request a reviewer once CI is green.

Details for each step are below.

<h2>Table of contents</h2>

[[_TOC_]]

## Undergoing development

### Internal Communications

- Dev Meeting (GT-Dev) : every week wednesday 15h-16h
- Tchap : PANAME space, [GTDev channel](https://tchap.gouv.fr/#/room/!wAHQtktWGPFbLpmroS:agent.tchap.gouv.fr?via=agent.tchap.gouv.fr&via=agent.education.tchap.gouv.fr&via=agent.finances.tchap.gouv.fr)
- Mailing list : paname-developpement@inria.fr
- [Resana shared file storage](https://resana.numerique.gouv.fr/public/perimetre/consulter/1686683)

### Visualize ongoing development

- [Raw ticket list](https://code.peren.gouv.fr/peren/2025-paname/paname/-/issues/?sort=milestone_due_desc&state=opened&first_page_size=50).
- [Gitlab's Board of issues](https://code.peren.gouv.fr/peren/2025-paname/paname/-/boards) 

## Issues

### Creating an issue

To create an issue, use one of the existing templates : `Bug`, `Feature` (Default) or `Refactoring`.

### Assignees

- `Bug` : any contributor may open.
- `Feature` : PEReN team assigns issues.
- `Refactoring` : PEReN team assigns issues.


### Issue labels

Issues may have one or multiple labels, to provide a raw visual classification of the underlying task and status.


 <details><summary>Issue labels classification</summary>


<br>

#### Issue template

**issue type**

- <span class="label" style="background-color: #9400d3; color: white;">type::feature-request</span> : discuss in meeting/tchap, issue created by PEReN. Automatically set to issues with `Feature` (default) template.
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
- <span class="label" style="background-color: #57e389; color: #1F1E24;">status::review-welcome</span> : MR related to issue is open to optional review
- <span class="label" style="background-color: #009966; color: white;">status::review-ready</span> : MR related to issue is currently under / asking for review

**sprint labels**

- <span class="label" style="background-color: #eb8100; color: white;">sprint::before</span> : planned to prepare the upcoming sprint
- <span class="label" style="background-color: #f8b768; color: #1F1E24;">sprint::during</span> : in the current sprint (dates in the GitLab milestone)

**industrial labels**

- <span class="label" style="background-color: #cc338b; color: white;">indus::feedback</span> : industrial feedback
- <span class="label" style="background-color: #cc338b; color: white;">indus::MR</span> : industrial MR

</details>

## Merge requests

Each contribution must be made via a merge request. Each merge request must be associated to an existing issue.

MRs that affect the main interfaces are critical, please scope a limited MR to the proposed interface changed.

Our current convention for branch names is the following: `<issue_number>-<summary>`, where `<summary>` simplified summary of the contents of the git branch. For example: `git checkout -b 28-add-dockerfile`

<details> <summary>Creating a branch</summary>

From `origin/main`, you could run the following:

```bash
git fetch origin
git checkout -b <issue_number>-<summary> origin/main
```

</details>

When creating a merge request, abide by an existing MR template and make sure to follow its guidelines (i.e., acceptance checklist).

<details> <summary>Merge conflicts</summary>

If there are conflicts with `origin/main`, you will need to resolve them before you can perform the merge (see [the GitLab documentation](https://docs.gitlab.com/user/project/merge_requests/conflicts/) for details).

One possible workflow could be as follows:

1. Ensure the branch is up to date
```bash
git checkout main
git pull
```

2. Merge on main and solve potential conflicts.
```bash
git checkout -b my_current_branch
git merge main
```

3. Open a merge request on Gitlab.

</details>

### Code review

Once the changes associated with the merge request are deemed satisfactory, you can request a code review by selecting a **Reviewer** on the merge request interface. If your changes are still in progress, but you want to give visibility to your work or get feedback in advance, you can edit the merge request and click the **Mark as draft** button.

For a merge request to be accepted, it must pass all continuous integration tests (see the section below on code quality), but more generally, the implemented code must work beyond unit tests.

Code review ensures that the code written works correctly, is understandable to a third party, and complies with the library's code standards. At the end of a code review, the reviewer may request changes to the code. Once the changes have been made, the contributor must request another review from the same reviewer.

### AI-assisted contributions

Contributions produced with the help of AI coding assistants are welcome, under the same review standards as any other code. The contributor remains responsible for every line submitted.

- Add the following trailer to every commit where AI generated or substantially edited content, and state in the MR description which parts were AI-assisted:

  ```git
  Assisted-by: <tool / model name>
  ```
- Coding agents are given project-specific instructions in [`AGENTS.md`](AGENTS.md) (commands, core interfaces, testing rules). Keep it up to date when you change tooling or core interfaces.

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

The code is tested with linters (as well as `pytest`, see below) in the continuous integration pipeline associated with the project, and a merge request is only accepted when all tests pass. The CI configuration uses:

- `ruff` for code formatting, import sorting and linting,
- `pylint` for code analysis,
- `pyright` for type checking.


Development commands are defined once, as [poethepoet](https://poethepoet.natn.io/) tasks in the `[tool.poe.tasks]` section of `pyproject.toml`. Run `uv run poe` to list them; extra arguments are forwarded to the underlying tool (e.g. `uv run poe test -k lira`). If a command changes, update it there rather than in the docs.

To run the static analysis tools (checkers and fix), use:

```bash
uv run poe check      # everything required before a commit: format, lint, typecheck, test-fast
uv run poe format     # ruff format
uv run poe lint       # ruff check --fix, then pylint (code analysis & scoring)
uv run poe typecheck  # pyright. Use # type: ignore to ignore a specific line
```

### Tests

The `pytest` library is used for testing. Code contributed to the library must be systematically tested with an extensive coverage. To test locally:

```bash
uv run poe test       # most tests; works on CPU 
uv run poe test-unit  # isolated unit tests; network access is blocked
uv run poe test-integration # model/backend and dataset integrations; may download from Hugging Face
uv run poe test-functional # attack × wrapper audits and use-case regressions, excluding CUDA/notebooks
uv run poe test-fast  # fast subset, without Hugging Face downloads
uv run poe test-all   # all tests; requires CUDA because of some dependencies
```

Tests are divided by the boundary they exercise:

- `tests/unit/` checks individual components with hand-built arrays, test doubles and tiny
  local layers. Attack scoring tests call `compute_mia_score_from_signals` without a model,
  dataset or dataloader. Shared scoring cases cover output shape, expected values, determinism
  and preservation of input signals; attack-specific tests cover the mathematics and edge cases.
  Calculate expected values independently of production helpers. Network access is blocked.
- `tests/integration/` checks wrappers against pretrained models and remote dataset loaders.
  Mark Hugging Face downloads with `huggingface` so offline selections exclude them.
- `tests/functional/` checks complete audits against registered use cases and cookbook workflows.

The functional MIA matrix collects every attack × concrete wrapper pair. Unsupported signal
combinations are skipped with a reason before any resources are loaded. Compatible pairs use
small real backend variants of the synthetic, IMDB and WNUT use cases, including trained shadow
models; existing AUC regressions retain their original use-case settings. LiRA and RMIA also
exercise the online/transductive workflow. The matrix checks scores, membership alignment and
metrics; its coverage check requires new attacks and wrappers to be declared explicitly.

GGUF requires the `gguf-llm` extra. vLLM requires `vllm-llm`, CUDA and `--run-all` (use
`uv run poe test-all tests/functional/test_mia_matrix.py`). API cases skip unless both
`PANAME_TEST_API_URL` and `PANAME_TEST_API_MODEL` are configured; `PANAME_TEST_API_KEY` is optional.
The server must support prompt log-probabilities and echo. Once configured, backend errors are
test failures. The two known tabular HopSkipJump failures are strict expected failures pending
a separate input-contract fix, so a future unexpected success requires updating the tests.

`test-fast` selects tests by their download marker across all three directories; use `test-unit`
when you specifically want isolated unit tests.

Other configurations are also possible running directly with the `pytest` native options:

```bash
uv run pytest -m "huggingface and not accelerate" # run all Hugging Face usecases on CPU
uv run pytest -m "notebook"                       # run only notebooks exported as tests
```

There is also an extensive option to execute tests on different versions of Python by mimicking `tox`. Run it as follows:

```bash
uv run poe test-py-all      # isolated tests for py311, py312, py313, and py314 secuentially
uv run poe test-py-gpu      # isolated tests with cu130
uv run poe test-py-cpu-gpu  # isolated tests on CPU and GPU in parallel
```


### `pre-commit`

[`pre-commit`](https://pre-commit.com/) runs our custom hooks on every commit and push to automatically point out issues in code. These hooks run the same linting and licensing tests as the CI pipeline (see `.pre-commit-config.yaml`) hence help keeping clean and efficient MRs.

> [!NOTE]
> The `pre-commit` hooks are configured to run in **check-only** mode. They will not modify your code automatically. You must run the formatters manually (`uv run poe format`, see above) if the hooks fail.
> Also note that `pylint` and `reuse` (license check) are configured to run only on `pre-push` to save time during local development.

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
