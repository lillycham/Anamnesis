#!/usr/bin/env bash
set -euo pipefail

# Package tracked files (skipping .venv) and run anamnesis.train on the active Colab session.
trap 'rm -f anamnesis.zip' EXIT

git archive --format=zip -o anamnesis.zip HEAD
colab upload anamnesis.zip anamnesis.zip

ARGS="${*:-"--mode anamnesis --inner-loss predictive --steps 300"}"
colab exec --timeout 0 <<EOF
!unzip -qo anamnesis.zip -d Anamnesis && pip install -q --no-deps -e Anamnesis && python -m anamnesis.train ${ARGS}
EOF
