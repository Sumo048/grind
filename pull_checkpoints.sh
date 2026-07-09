#!/usr/bin/env bash
# Pull visual_grind_grading checkpoints + embedding caches from Hugging Face.
# These files are gitignored (weights/data live on HF, not in git). Run once
# after cloning to hydrate approaches/visual_grind_grading/{outputs,cache}.
#
#   ./pull_checkpoints.sh
#
# Public model, no auth needed. Override the interpreter with PYTHON=... if
# python3 lacks huggingface_hub and you cannot pip-install into it.
set -euo pipefail

REPO="Soumojit048/grind-visual-grading"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST="$ROOT/approaches/visual_grind_grading"
PY="${PYTHON:-python3}"

if ! "$PY" -c "import huggingface_hub" 2>/dev/null; then
  echo "huggingface_hub not found — installing into $PY ..."
  "$PY" -m pip install -q -U huggingface_hub
fi

echo "Pulling $REPO -> $DEST"
"$PY" - "$REPO" "$DEST" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, dest = sys.argv[1], sys.argv[2]
snapshot_download(
    repo_id=repo,
    repo_type="model",
    local_dir=dest,
    allow_patterns=["outputs/**", "cache/**"],
)
PY

echo "Done."
echo "  RNC grader  -> approaches/visual_grind_grading/outputs/rnc_grader/rnc_sandpaper_grader.pt"
echo "  ROI CNN     -> approaches/visual_grind_grading/outputs/roi_cnn/roi_cnn.pt"
echo "  embeddings  -> approaches/visual_grind_grading/cache/*.npz"
