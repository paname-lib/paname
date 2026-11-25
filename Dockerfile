# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

FROM python:3.11-bookworm

ENV UV_VERSION="0.13.4" \
    UV="/root/.local/bin/uv" \
    APP_DIR="/app" \
    UV_VIRTUALENVS_IN_PROJECT=true

WORKDIR $APP_DIR

COPY . .

RUN pip install pipx && \
    pipx ensurepath && \
    pipx install uv==$UV_VERSION

ENTRYPOINT ["/bin/bash"]
