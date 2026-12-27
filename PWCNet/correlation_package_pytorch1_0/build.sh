#!/usr/bin/env bash
set -euo pipefail

echo "Need pytorch>=1.0.0"
python -c "import torch; print('PyTorch', torch.__version__)"

export PYTHONPATH="${PYTHONPATH:-}:$(pwd)/../../my_package"

rm -rf build ./*.egg-info dist
python setup.py install
