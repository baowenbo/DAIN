#!/usr/bin/env bash
set -euo pipefail

echo "Need pytorch>=1.0.0"
python -c "import torch; print('PyTorch', torch.__version__)"

export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"

build_ext() {
  local pkg="$1"
  cd "$pkg"
  rm -rf build ./*.egg-info dist
  python setup.py install
  cd ..
}

build_ext MinDepthFlowProjection
build_ext FlowProjection
build_ext SeparableConv
build_ext InterpolationCh
build_ext DepthFlowProjection
build_ext Interpolation
build_ext SeparableConvFlow
build_ext FilterInterpolation
