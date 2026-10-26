#!/usr/bin/env bash
# Install SAM 2 at the commit used for the manuscript and fetch the SAM 2.1
# Hiera-Large checkpoint. Run inside the SAM 2 environment (envs/sam2.lock.txt).
#
#   bash sam2_baseline/setup_sam2.sh
#
# SAM 2 is installed WITHOUT its optional CUDA extension (SAM2_BUILD_CUDA=0),
# as in the published run. Without the extension SAM 2 skips a hole-filling
# step on the low-resolution mask logits (it prints a warning); building the
# extension enables that step, so the masks may differ from the published ones.
set -euo pipefail

SAM2_REPO="https://github.com/facebookresearch/sam2.git"
SAM2_COMMIT="2b90b9f5ceec907a1c18123530e92e794ad901a4"
CKPT_URL="https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt"
CKPT_SHA256="2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="$HERE/third_party/sam2"
CKPT="$HERE/checkpoints/sam2.1_hiera_large.pt"

if [ ! -d "$SRC_DIR/.git" ]; then
    git clone --quiet "$SAM2_REPO" "$SRC_DIR"
fi
git -C "$SRC_DIR" fetch --quiet origin "$SAM2_COMMIT" 2>/dev/null || true
git -C "$SRC_DIR" checkout --quiet "$SAM2_COMMIT"
echo "SAM 2 source at $(git -C "$SRC_DIR" rev-parse --short HEAD)"

SAM2_BUILD_CUDA=0 python -m pip install --no-deps --no-build-isolation -e "$SRC_DIR"

mkdir -p "$(dirname "$CKPT")"
if [ ! -f "$CKPT" ] || ! echo "$CKPT_SHA256  $CKPT" | sha256sum --check --status; then
    echo "Downloading $(basename "$CKPT") (~900 MB)..."
    curl -L --fail -o "$CKPT" "$CKPT_URL"
fi
echo "$CKPT_SHA256  $CKPT" | sha256sum --check
