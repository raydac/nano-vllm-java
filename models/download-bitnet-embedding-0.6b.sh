#!/usr/bin/env bash
# BitNet embedding 0.6B I2_S GGUF (microsoft/bitnet-embedding-0.6b). MIT, not gated.
# Qwen3 backbone, last-token pooling, about 410 MB.
set -euo pipefail

MODELS_ROOT="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=./_curl_resume.sh
. "$MODELS_ROOT/_curl_resume.sh"
FILE="bitnet-embeddings-0.6b-bf16-i2_s.gguf"
DEST="$MODELS_ROOT/$FILE"
BASE="https://huggingface.co/microsoft/bitnet-embedding-0.6b/resolve/main"

echo "Downloading $FILE (~410MB) into $MODELS_ROOT ..."
curl_resume "$DEST" "$BASE/$FILE"

echo "Installed to $DEST"
ls -lh "$DEST"
echo "Embedding model. Put the task prefix on the text yourself. The library appends the end-of-sequence token and returns one L2-normalized vector."
