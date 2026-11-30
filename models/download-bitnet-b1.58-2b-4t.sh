#!/usr/bin/env bash
# Packed BitNet b1.58 2B chat (microsoft/bitnet-b1.58-2B-4T). MIT, not gated.
# The file is about 1.2 GB. Loading expands the ternary matrices to float32, so give the JVM
# about 12 GB of heap.
set -euo pipefail

MODELS_ROOT="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=./_curl_resume.sh
. "$MODELS_ROOT/_curl_resume.sh"
DEST="$MODELS_ROOT/bitnet-b1.58-2B-4T"
BASE="https://huggingface.co/microsoft/bitnet-b1.58-2B-4T/resolve/main"

mkdir -p "$DEST"
cd "$DEST"

for f in config.json generation_config.json tokenizer.json tokenizer_config.json special_tokens_map.json; do
  echo "Downloading $f ..."
  curl_resume "$f" "$BASE/$f"
done

echo "Downloading model.safetensors (~1.2GB) ..."
curl_resume model.safetensors "$BASE/model.safetensors"

echo "Installed to $DEST"
ls -lh
du -sh .
echo "Chat checkpoint. Unpacked float weights need about 12 GB of heap."
