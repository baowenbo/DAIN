#!/usr/bin/env bash
set -euo pipefail

echo "Need pytorch>=1.0.0"
python ../../my_package/check_cuda_build.py

export PYTHONPATH="${PYTHONPATH:-}:$(pwd)/../../my_package"

rm -rf build ./*.egg-info dist
python setup.py install
