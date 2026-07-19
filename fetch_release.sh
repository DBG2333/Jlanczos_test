#!/usr/bin/env bash
# Download full runtime+matrix asset from GitHub Releases into this tree.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${JLANCEZOS_TEST_REPO:-DBG2333/Jlanczos_test}"
TAG="${JLANCEZOS_TEST_TAG:-latest}"
ASSET="${JLANCEZOS_TEST_ASSET:-patch_all-full.tar.gz}"
TMP="$(mktemp -d)"
cleanup() { rm -rf "$TMP"; }
trap cleanup EXIT

if command -v gh >/dev/null 2>&1; then
  if [[ "$TAG" == "latest" ]]; then
    gh release download -R "$REPO" -p "$ASSET" -D "$TMP"
  else
    gh release download -R "$REPO" "$TAG" -p "$ASSET" -D "$TMP"
  fi
else
  if [[ "$TAG" == "latest" ]]; then
    URL="https://github.com/${REPO}/releases/latest/download/${ASSET}"
  else
    URL="https://github.com/${REPO}/releases/download/${TAG}/${ASSET}"
  fi
  curl -fsSL -o "${TMP}/${ASSET}" "$URL"
fi

tar -xzf "${TMP}/${ASSET}" -C "$ROOT"
echo "OK: extracted ${ASSET} into ${ROOT}"
echo "Next: ./run.sh --preflight-only && ./run.sh --smoke"
