#!/bin/sh
# Container entrypoint: build the knowledge-base index if it is absent, then serve the UI.
# The index folder is GOVASSIST_CHROMA_DIR (default ./.chroma). A fresh Docker volume is
# an existing but empty folder, so "absent" means missing or empty.
set -e
cd "$(dirname "$0")"

CHROMA_DIR="${GOVASSIST_CHROMA_DIR:-.chroma}"
export GOVASSIST_CHROMA_DIR="$CHROMA_DIR"

if [ -d "$CHROMA_DIR" ] && [ -n "$(ls -A "$CHROMA_DIR" 2>/dev/null)" ]; then
    echo "start.sh: reusing the index at $CHROMA_DIR"
else
    echo "start.sh: no index at $CHROMA_DIR, building it from data/kb"
    python -m govassist.ingest
fi

exec streamlit run govassist/ui/app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true "$@"
