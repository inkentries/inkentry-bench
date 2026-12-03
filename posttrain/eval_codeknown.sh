#!/usr/bin/env bash
# Run a codeknown set in hybrid mode with a candidate embedder GGUF, end to end
# through the real product: indexer, inkentry-server, sqlite-vec, fusion.
#
#   bash posttrain/eval_codeknown.sh --gguf runs/f2llm-pr-v1/f2llm-pr-v1-q8_0.gguf \
#       --set code-knownitem-lago/v1 --label f2llm-pr-v1 [--reuse-corpus]
#
# How the model is swapped without touching the product or your install:
# inkentry-server loads `<data_local_dir>/inkentry/models/f2llm-v2-330m-llama-q8_0.gguf`
# and fetches only if that file is missing (embed_hub/mod.rs). This script points
# data_local_dir at a sandbox holding the candidate under that name, so your real
# model cache is never read or written:
#   - Linux: XDG_DATA_HOME=<sandbox>
#   - macOS: HOME=<sandbox> (dirs::data_local_dir is ~/Library/Application Support)
# INKENTRY_STATE_DIR is sandboxed too, and the script starts its own server
# there (codeknown's hybrid mode expects one running), so a server already
# running on the production model is never reused. The server log must name
# the sandboxed file as the model it loaded, or the run is refused.
#
# Run the same command with --gguf pointing at the production GGUF for the
# "before" number, then pair the two with codeknown/compare.py.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
MODEL_FILE="f2llm-v2-330m-llama-q8_0.gguf"

GGUF="" SET="" LABEL="" PASS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --gguf) GGUF="$2"; shift 2 ;;
        --set) SET="$2"; shift 2 ;;
        --label) LABEL="$2"; shift 2 ;;
        --reuse-corpus|--repo-dir|--corpus-dir|--cache-dir)
            if [[ "$1" == --reuse-corpus ]]; then PASS+=("$1"); shift; else PASS+=("$1" "$2"); shift 2; fi ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
[[ -n "$GGUF" && -n "$SET" && -n "$LABEL" ]] || { echo "--gguf, --set and --label are required" >&2; exit 2; }
[[ -f "$GGUF" ]] || { echo "no GGUF at $GGUF" >&2; exit 2; }
GGUF="$(cd "$(dirname "$GGUF")" && pwd)/$(basename "$GGUF")"
INKENTRY_BIN="${INKENTRY_BIN:-inkentry}"
command -v "$INKENTRY_BIN" >/dev/null || { echo "inkentry not found (set INKENTRY_BIN)" >&2; exit 2; }

SANDBOX="$(mktemp -d "${TMPDIR:-/tmp}/ie-posttrain-XXXXXX")"
case "$(uname -s)" in
    Darwin) MODELS="$SANDBOX/Library/Application Support/inkentry/models"
            export UV_CACHE_DIR="${UV_CACHE_DIR:-$HOME/.cache/uv}"
            export HOME="$SANDBOX" ;;
    *)      MODELS="$SANDBOX/data/inkentry/models"
            export XDG_DATA_HOME="$SANDBOX/data" ;;
esac
mkdir -p "$MODELS" "$SANDBOX/state"
ln -s "$GGUF" "$MODELS/$MODEL_FILE"
export INKENTRY_STATE_DIR="$SANDBOX/state"
export INKENTRY_SECRET_STORE=file

cleanup() {
    "$INKENTRY_BIN" server stop >/dev/null 2>&1 || true
    rm -rf "$SANDBOX"
}
trap cleanup EXIT

"$INKENTRY_BIN" server start
LOG="$SANDBOX/state/server.log"
for _ in $(seq 1 120); do
    grep -q "embedding model loaded" "$LOG" 2>/dev/null && break
    sleep 1
done
grep -q "embedding model loaded" "$LOG" || { echo "server did not load a model in 120 s; see $LOG" >&2; tail -20 "$LOG" >&2; exit 1; }
# The loader logs the path it opened (embedder_llama: "loading ... (<path>)").
grep -qF "($MODELS/$MODEL_FILE)" "$LOG" || { echo "server did not load the sandboxed candidate:" >&2; grep -i loading "$LOG" | head -3 >&2; exit 1; }

TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="${REPO_DIR}/results/codeknown-${SET%/*}-${SET#*/}-hybrid-${LABEL}-${TIMESTAMP}.json"
echo "==> candidate: $GGUF"
echo "==> sandbox:   $SANDBOX"
bash "${REPO_DIR}/codeknown/run.sh" --set "$SET" --mode hybrid --out "$OUT" "${PASS[@]}"

# Belt and braces: a fetch of the canonical model would leave a hub cache
# directory behind in the sandbox.
if compgen -G "$MODELS/models--*" >/dev/null; then
    echo "the server fetched a model instead of loading the candidate; $OUT is NOT a candidate run" >&2
    mv "$OUT" "${OUT%.json}.INVALID.json"
    exit 1
fi
python3 - "$OUT" "$GGUF" "$LABEL" <<'EOF'
import hashlib, json, sys
out, gguf, label = sys.argv[1:]
r = json.load(open(out))
r["model"] = f"candidate GGUF: {label}"
r["candidate_gguf"] = {"path": gguf, "sha256": hashlib.sha256(open(gguf, "rb").read()).hexdigest()}
json.dump(r, open(out, "w"), indent=1)
EOF
echo "==> wrote $OUT"
