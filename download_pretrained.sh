#!/usr/bin/env bash
# Download DAIN pretrained weights into the locations expected by demo/train scripts.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

BEST_PTH_ID="1HNbL8oMF3LUn-RHpZYKgTUFQy9EGXkH2"
BEST_PTH_URL="https://drive.google.com/uc?export=download&id=${BEST_PTH_ID}"
BEST_PTH_FALLBACK_URL="https://huggingface.co/Anthonyg5005/DAIN-backup/resolve/main/checkpoints/best.pth"
MEGADEPTH_URL="https://huggingface.co/Anthonyg5005/DAIN-backup/resolve/main/checkpoints/best_generalization_net_G.pth"
PWCNET_URL="https://huggingface.co/Anthonyg5005/DAIN-backup/resolve/main/checkpoints/pwc_net.pth.tar"

fetch() {
  local url="$1"
  local dest="$2"
  if command -v curl >/dev/null 2>&1; then
    curl -L --fail --retry 3 --connect-timeout 20 -o "$dest" "$url"
  elif command -v wget >/dev/null 2>&1; then
    wget -O "$dest" "$url"
  else
    echo "Need curl or wget to download $url" >&2
    return 1
  fi
}

download() {
  local dest="$1"
  shift
  mkdir -p "$(dirname "$dest")"
  if [[ -f "$dest" ]]; then
    echo "Already exists: $dest"
    return
  fi
  local url
  for url in "$@"; do
    echo "Downloading $dest"
    echo "  from $url"
    if fetch "$url" "$dest"; then
      return
    fi
    echo "Download failed: $url" >&2
    rm -f "$dest"
  done
  echo "Unable to download $dest" >&2
  exit 1
}

download "$ROOT/model_weights/best.pth" "$BEST_PTH_URL" "$BEST_PTH_FALLBACK_URL"
download "$ROOT/MegaDepth/checkpoints/test_local/best_generalization_net_G.pth" "$MEGADEPTH_URL"
download "$ROOT/PWCNet/pwc_net.pth.tar" "$PWCNET_URL"

echo "Pretrained weights are ready."
echo "  $ROOT/model_weights/best.pth"
echo "  $ROOT/MegaDepth/checkpoints/test_local/best_generalization_net_G.pth"
echo "  $ROOT/PWCNet/pwc_net.pth.tar"
