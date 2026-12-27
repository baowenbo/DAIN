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

BEST_PTH_SHA256="4362bf96e8fb2b2dd4297161d3f9f8d1b0410c274c99d96f02a98bb04d61f4c0"
MEGADEPTH_SHA256="54cfe4b5fc7b2763aae047a8477cad5d23e3ab9230d64b088c879a69ea4b6e59"
PWCNET_SHA256="862f65ab73f1074e3f1bd7bfdcdc0eddb9b3fe5ed98dd8f2acb01b1122b37acc"
BEST_PTH_SIZE=96319643
MEGADEPTH_SIZE=21564742
PWCNET_SIZE=37512100
UNOFFICIAL=0

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    echo "Need sha256sum or shasum to verify $1" >&2
    return 1
  fi
}

verify_checksum() {
  local dest="$1"
  local expected="$2"
  local actual
  actual="$(sha256_of "$dest")"
  if [[ "$actual" != "$expected" ]]; then
    echo "Checksum mismatch for $dest" >&2
    echo "  expected $expected" >&2
    echo "  got      $actual" >&2
    return 1
  fi
}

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

file_size() {
  wc -c < "$1" | tr -d ' '
}

download() {
  local dest="$1"
  local expected="$2"
  local expected_size="$3"
  shift 3
  mkdir -p "$(dirname "$dest")"
  if [[ -f "$dest" ]]; then
    if verify_checksum "$dest" "$expected"; then
      echo "Already exists: $dest"
      return
    fi
    local size
    size="$(file_size "$dest")"
    if [[ "$size" -eq "$expected_size" ]]; then
      echo "Keeping existing $dest because it does not match the official pretrained checksum." >&2
      echo "Move it aside and re-run this script if you want the official weights." >&2
      UNOFFICIAL=1
      return
    fi
    echo "Existing $dest is not the official size ($size != $expected_size); downloading a replacement." >&2
  fi
  local tmp="${dest}.download"
  local url
  rm -f "$tmp"
  for url in "$@"; do
    echo "Downloading $dest"
    echo "  from $url"
    if fetch "$url" "$tmp" && verify_checksum "$tmp" "$expected"; then
      mv "$tmp" "$dest"
      return
    fi
    echo "Download failed: $url" >&2
    rm -f "$tmp"
  done
  echo "Unable to download $dest" >&2
  exit 1
}

download "$ROOT/model_weights/best.pth" "$BEST_PTH_SHA256" "$BEST_PTH_SIZE" "$BEST_PTH_URL" "$BEST_PTH_FALLBACK_URL"
download "$ROOT/MegaDepth/checkpoints/test_local/best_generalization_net_G.pth" "$MEGADEPTH_SHA256" "$MEGADEPTH_SIZE" "$MEGADEPTH_URL"
download "$ROOT/PWCNet/pwc_net.pth.tar" "$PWCNET_SHA256" "$PWCNET_SIZE" "$PWCNET_URL"

if [[ "$UNOFFICIAL" -ne 0 ]]; then
  echo "Official pretrained weights are not ready. One or more existing files were kept because they are not the official checkpoints." >&2
  exit 1
fi

echo "Pretrained weights are ready."
echo "  $ROOT/model_weights/best.pth"
echo "  $ROOT/MegaDepth/checkpoints/test_local/best_generalization_net_G.pth"
echo "  $ROOT/PWCNet/pwc_net.pth.tar"
