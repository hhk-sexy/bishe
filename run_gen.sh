#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1


python -m scripts.gen_async --config config.yaml
