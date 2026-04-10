# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

FROM python:3.11-bookworm

ENV UV_VERSION="0.9.11" \
    UV="/root/.local/bin/uv" \
    APP_DIR="/app" \
    UV_VIRTUALENVS_IN_PROJECT=true

WORKDIR $APP_DIR

COPY . .

RUN pip install pipx && \
    pipx ensurepath && \
    pipx install uv==$UV_VERSION

ENTRYPOINT ["/bin/bash"]
