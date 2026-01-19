<!--
# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT
-->

<style> .label { padding: 0.2em 0.4em; border-radius: 3px; } </style>

# Contributing

**Welcome !**

This page is a guide for all contributors to the Paname library.


## Undergoing development

### Internal Communications

- Meetings
  - Development groupe - every 2 weeks wednesday 15h-16h
  - Technical Specifications - at least a month
- Instant Messaging in Tchap : Paname space, [GTDev channel](https://tchap.gouv.fr/#/room/!wAHQtktWGPFbLpmroS:agent.tchap.gouv.fr?via=agent.tchap.gouv.fr&via=agent.education.tchap.gouv.fr&via=agent.finances.tchap.gouv.fr)
- Mailing list : paname-developpement@inria.fr
- [Docs on Resana](https://resana.numerique.gouv.fr/public/perimetre/consulter/1686683)

### Visualize ongoing development

Since all identified tasks have been reported to issues. Issues can be viewed in : 

- [raw ticket list](https://code.peren.gouv.fr/peren/2025-paname/paname/-/issues/?sort=milestone_due_desc&state=opened&first_page_size=50).
- [Gitlab's Board of issues](https://code.peren.gouv.fr/peren/2025-paname/paname/-/boards) kanban.We propose to order tickets for chronological view from left to right : Open / <span class="label" style="background-color: lightblue; color: white;">status::ready_to_contribute</span> / <span class="label" style="background-color: blue; color: white;">status::wip</span> / <span class="label" style="background-color: green; color: white;">review::ready</span> / Closed
- [GANTT](https://resana.numerique.gouv.fr/public/perimetre/consulter/1686683?information=44078943) based on tickets & identified dependencies is available in Resana, and provide an estimate of the development schedule.
- [mermaid dependency diagram](https://code.peren.gouv.fr/peren/2025-paname/paname/-/blob/slidev/docs/slidev/public/mermaids/Overall_Roadmap.md?ref_type=heads) automatically generated from the tickets, and segmented by milestones in [latest pdf slides (slides 5-11)](https://code.peren.gouv.fr/peren/2025-paname/paname/-/blob/slidev/docs/slidev/GTDev-latest.pdf?ref_type=heads). Note that Mermaid code can also be copied in https://mermaid.live for easier visualization.


## Issues

### Creating an issue

To create an issue, use one of the existing templates : `Bug` or `Feature` (Default).

### Assignees

- For `Bug` issues : any contributor may add one using the dedicated template.
- For `Feature` issues : a member of the PEReN team assigns issues to interested contributors. These issues can be discussed in the [Tchap GTDev canal](https://tchap.gouv.fr/#/room/!wAHQtktWGPFbLpmroS:agent.tchap.gouv.fr?via=agent.tchap.gouv.fr&via=agent.finances.tchap.gouv.fr&via=agent.education.tchap.gouv.fr).


### Issue labels

Issues may have one or multiple labels, to provide a raw visual classification of the underlying task and status.


 <details><summary>Issue labels classification</summary>


<br>

#### issue template

- <span class="label" style="background-color: purple; color: white;">feature-request</span> : discuss in meeting/tchap, issue created by PEReN. Automatically set to issues with `Feature` (default) template.
- <span class="label" style="background-color: #c21e56; color: white;">bug</span> : can be added by any contributor encountering a bug. Automatically set to issues with `Bug` template.


**issue priority labels**

- <span class="label" style="background-color: red; color: white;">priority::high</span> : core library elements


**issue work task labels**

- <span class="label" style="background-color: black; color: white;">task::dev-scientific</span> : e.g. attack implementation, attack helpers/utils
- <span class="label" style="background-color: #3d3846; color: white;">task::ml-ops</span> : e.g. interface, adapters, coverage
- <span class="label" style="background-color: #36454f; color: white;">task::dev</span> : non-ml related development
- <span class="label" style="background-color: grey; color: white;">task::tests</span> 
- <span class="label" style="background-color: white; color: black;">task::documentation</span> : Sphinx-style documentation

**issue work status labels**

- <span class="label" style="background-color: lightblue; color: white;">status::ready_to_contribute</span> : issues that can be taken immediately
- <span class="label" style="background-color: blue; color: white;">status::wip</span> : issues currently being worked on
- <span class="label" style="background-color: lightgreen; color: white;">status::review-welcome</span> : MR related to issue is open to optional review
- <span class="label" style="background-color: green; color: white;">status::review-ready</span> : MR related to issue is currently under / asking for review

</details>

## Merge requests

Each contribution must be made via a merge request. Each merge request must be associated to an existing issue.

Our current convention for branch names is the following: `<issue_number>-<summary>` (where `<summary>` simplified summary of the contents of the git branch), e.g. `git checkout -b 28-add-dockerfile`

<details> <summary>Creating a branch</summary>

From `origin/main`, you could run the following:

```bash
git fetch origin
git checkout -b <issue_number>-<summary> origin/main
```

</details>

When creating a merge request, abide by an existing MR template and make sure to follow its guidelines (e.g. acceptance checklist).

<details> <summary>Merge conflicts</summary>

If there are conflicts between changes made in your branch and in the `origin/main` branch, you will need to resolve them before you can perform the merge.  
Information on how to resolve such conflicts can be found in [the GitLab documentation](https://docs.gitlab.com/user/project/merge_requests/conflicts/). One possible workflow could be as follows:

```bash
# Ensure main is up to date
git checkout main
git pull

# Merge on main & solve potential conflicts
git checkout -b <issue_number>-<branch_name>
git merge main

# Open MR on Gitlab
```

</details>

### Code review

Once the changes associated with the merge request are deemed satisfactory, you can request a code review by selecting a **Reviewer** on the merge request interface. If your changes are still in progress, but you want to give visibility to your work or get feedback in advance, you can edit the merge request and click the **Mark as draft** button.

For a merge request to be accepted, it must pass all continuous integration tests (see the section below on code quality), but more generally, the implemented code must work beyond unit tests.

Code review ensures that the code written works correctly, is understandable to a third party, and complies with the library's code standards. At the end of a code review, the reviewer may request changes to the code. Once the changes have been made, the contributor must request another review from the same reviewer.

## Dependencies

This project uses [`poetry`](https://python-poetry.org/) (version 1.3.2, debian oldstable version). Poetry may be installed in the system (e.g. in `/usr/bin/poetry` on debian) or via pipx (e.g. `pipx install poetry==1.3.2`). To setup the project and install its dependencies:

```bash
poetry install
```

### Dockerfile

At PEReN we use oldstable version of Debian.
We provide a Dockerfile to mimick this environment we also use in CI (python 3.11, poetry v1.3.2).

To run interactively in a container:

```bash
# uncomment the following line to use podman instead of docker
# https://docs.podman.io/en/latest/#what-is-podman
# alias docker=podman
docker build -t paname .
# use the image you built
docker container run -it --rm paname:latest
# and run `poetry install` inside the container
```

## Code quality

### Commit messages

Commits added to main should have precise messages. Ideally, each commit should take the following form:

```git
Purpose of the change

Description of the changes made, over several lines.

You can use several paragraphs to
explain your motivations and reasoning in detail.

Fix #<issue_number> (mention associated tickets for follow-up)
```

### Linting

The code is tested with linters (as well as `pytest`, see below) in the continuous integration pipeline associated with the project, and a merge request is only accepted when all tests pass. The CI configuration uses:

- `black` and `isort` for code formatting,
- `flake8`, `pylint` and `pyright` for additional code analysis.

To automatically format the code and fix import sorting, you can run:

```bash
poetry run black . # formats the code
poetry run isort . # fixes import sorting
```

To run the static analysis tools (checkers), use:

```bash
poetry run flake8 . # runs flake8 for code style checking
poetry run pylint . # runs pylint for code analysis & scoring
poetry run pyright . # runs pyright for type checking. Use # type: ignore to ignore a specific line
```

### Unit tests

The `pytest` library is used for unit testing. Code contributed to the library must be systematically tested with an extensive coverage. To test locally:

```bash
poetry run pytest tests/
```

### `pre-commit`

[`pre-commit`](https://pre-commit.com/) runs our custom hooks on every commit and push to automatically point out issues in code. These hooks run the same linting and licensing tests as the CI pipeline (see `.pre-commit-config.yaml`) hence help keeping clean and efficient MRs.

> [!NOTE]
> The `pre-commit` hooks are configured to run in **check-only** mode. They will not modify your code automatically. You must run the formatters manually (see above) if the hooks fail.
> Also note that `pylint` and `reuse` (license check) are configured to run only on `pre-push` to save time during local development.

To initialize pre-commit, please run:

```bash
poetry run pre-commit install
```

To manually run the hooks on all files:

```bash
poetry run pre-commit run --all-files
```

To temporarily bypass commit or push hooks, you can add the `--no-verify` flag:

```bash
git commit --no-verify
git push --no-verify
```

As this project uses also Git LFS you may encounter conflicts with pre-push hooks if you configure Git LFS after `pre-commit`. Remove hooks (by deleting the folder `.git/hooks`), then re-install Git LFS and finally run `pre-commit install`.





