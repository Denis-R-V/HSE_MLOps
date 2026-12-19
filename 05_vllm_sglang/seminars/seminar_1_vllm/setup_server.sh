#!/usr/bin/env bash
set -euo pipefail
# Run before class; never install both server stacks into one environment.
ENGINE="${1:?Usage: bash setup_server.sh vllm|sglang}"
case "$ENGINE" in
  vllm) PACKAGE=vllm ;;
  sglang) PACKAGE='sglang[all]' ;;
  *) echo 'Choose vllm or sglang'; exit 2 ;;
esac
python3.11 -m venv ".venv-$ENGINE"
".venv-$ENGINE/bin/python" -m pip install --upgrade pip
".venv-$ENGINE/bin/python" -m pip install "$PACKAGE"
".venv-$ENGINE/bin/python" -m pip freeze > "server-$ENGINE.freeze.txt"
echo "Activate .venv-$ENGINE and run prepare_model.py. Verify GPU compatibility before class."
