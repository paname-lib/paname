# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

FROM python:3.11-bookworm

ENV POETRY_VERSION="1.3.2" \
    POETRY="/root/.local/bin/poetry" \
    APP_DIR="/app" \
    POETRY_VIRTUALENVS_IN_PROJECT=true

WORKDIR $APP_DIR

COPY . .

RUN pip install pipx && \
    pipx ensurepath && \
    pipx install poetry==$POETRY_VERSION

ENTRYPOINT ["/bin/bash"]
