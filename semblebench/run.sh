#!/usr/bin/env bash
# Run inkentry over the semble code-search benchmark (github.com/MinishLab/semble).
#
# Checks semble out at the pinned commit below (for its repos.json and query
# annotations only), materializes each benchmark repository's root at its
# pinned revision, indexes it fresh with embeddings, and scores every query
# with semble's NDCG@10 rules. Needs a local inkentry-server whose version
# matches the inkentry under test: the server picks the embedding runtime.
#
# Usage:
#   bash semblebench/run.sh [--repo NAME ...] [--language LANG ...]
#                           [--cache-dir DIR] [--out FILE] [--reuse-index]
#
#   --repo, --language   limit the run (repeatable); default is all 63 repos
#   --out FILE           result JSON; an existing file written by the same
#                        inkentry binary is resumed, repo by repo
#   --reuse-index        score the existing index instead of re-indexing
#
# A full run indexes every repository, which takes a while on a laptop GPU;
# limit it with --language while iterating.

set -euo pipefail

SEMBLE_URL="https://github.com/MinishLab/semble.git"
SEMBLE_COMMIT="9e4271eeeffb2073b7177105444f28aee8f4c121"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

INKENTRY_BIN="${INKENTRY_BIN:-inkentry}"
export INKENTRY_BIN

CACHE_DIR="${HOME}/.cache/inkentry-bench/semble"
OUT=""
ARGS=()

usage() {
    grep '^#' "$0" | grep -v '#!/' | sed 's/^#[[:space:]]\{0,1\}//'
    exit 1
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo|--language) ARGS+=("$1" "$2"); shift 2 ;;
        --cache-dir) CACHE_DIR="$2"; shift 2 ;;
        --out) OUT="$2"; shift 2 ;;
        --reuse-index) ARGS+=(--reuse-index); shift ;;
        -h|--help) usage ;;
        *) echo "unknown argument: $1" >&2; usage ;;
    esac
done

if ! command -v "$INKENTRY_BIN" >/dev/null 2>&1; then
    echo "inkentry not found in PATH (set INKENTRY_BIN to override)" >&2
    exit 1
fi

SEMBLE_DIR="${CACHE_DIR}/semble-${SEMBLE_COMMIT:0:12}"
if [[ ! -d "${SEMBLE_DIR}/benchmarks/annotations" ]]; then
    echo "==> fetching semble @ ${SEMBLE_COMMIT:0:12}"
    mkdir -p "$SEMBLE_DIR"
    git -C "$SEMBLE_DIR" init -q
    git -C "$SEMBLE_DIR" fetch -q --depth 1 "$SEMBLE_URL" "$SEMBLE_COMMIT"
    git -C "$SEMBLE_DIR" checkout -q --detach FETCH_HEAD
fi

if [[ -z "$OUT" ]]; then
    OUT="${REPO_DIR}/results/semble-hybrid-$(date -u +%Y%m%dT%H%M%SZ).json"
fi

PY=(python3)
if command -v uv >/dev/null 2>&1; then
    PY=(uv run --quiet --with-requirements "${REPO_DIR}/requirements.txt" python3)
fi

"${PY[@]}" "${SCRIPT_DIR}/evaluate.py" --semble-dir "$SEMBLE_DIR" --cache-dir "$CACHE_DIR" \
    --out "$OUT" ${ARGS[@]+"${ARGS[@]}"}
