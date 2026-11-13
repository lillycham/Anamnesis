#!/usr/bin/env bash
set -euo pipefail

# Package tracked files (skipping .venv) and run anamnesis.train on the active Colab session.
trap 'rm -f anamnesis.zip' EXIT

git archive --format=zip -o anamnesis.zip HEAD
colab upload anamnesis.zip /content/anamnesis.zip

ARGS="${*:-"--mode anamnesis --inner-loss predictive --steps 300"}"
colab exec --timeout 0 <<EOF
!unzip -qo /content/anamnesis.zip -d /content/Anamnesis && pip uninstall -y -q torchao && pip install -q --no-deps -e /content/Anamnesis && python -m anamnesis.train ${ARGS}
EOF
