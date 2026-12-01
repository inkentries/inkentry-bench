#!/usr/bin/env bash
# Fresh hybrid index + known-item eval for each version, one at a time.
# usage: [MODEL_DIR=<dir>] run.sh <version> <bin_dir> [set ...]
# MODEL_DIR is needed for 1.0.x, which can no longer download its model (see README).
set -uo pipefail

V="$1"; BIN_DIR="$2"; shift 2
SETS=("$@")
[[ $# -eq 0 ]] && SETS=(code-knownitem-inkentry/v1 code-knownitem-lago/v1)

HERE="$(cd "$(dirname "$0")" && pwd)"
BENCH="$(cd "$HERE/../.." && pwd)"
CORPORA="$HOME/.cache/inkentry-bench/codeknown/corpora"
OUT="$HERE/$V"
# Scratch state (server state, model cache, index cache) stays out of the repo.
WORK="${BENCH_WORK:-${TMPDIR:-/tmp}/release-bench}"
mkdir -p "$OUT"

export INKENTRY_BIN="$BIN_DIR/inkentry"
export INKENTRY_STATE_DIR="$WORK/state/$V"
export XDG_DATA_HOME="$WORK/data/$V"
export INKENTRY_SECRET_STORE=file
CACHE="$WORK/cache/$V"
CFG="$CACHE/config.toml"
mkdir -p "$INKENTRY_STATE_DIR" "$XDG_DATA_HOME" "$CACHE"
printf '# codeknown harness: intentionally empty, so no server_url and no cloud.\n' > "$CFG"

PY=(uv run --quiet --with-requirements "$BENCH/requirements.txt" python3 "$BENCH/codeknown/evaluate.py")
log() { echo "[$(date +%T)] $V: $*" | tee -a "$OUT/run.log"; }

if curl -s -m 2 http://127.0.0.1:4655/v1/health >/dev/null; then
    log "something already answers on 4655; refusing to run"; exit 1
fi

log "$("$INKENTRY_BIN" --version) / $("$BIN_DIR/inkentry-server" --version 2>&1 | head -1)"
[[ -n "${MODEL_DIR:-}" ]] && export INKENTRY_MODEL_DIR="$MODEL_DIR"
log "starting server and waiting for the embedder (excluded from timing)"
"$INKENTRY_BIN" --config "$CFG" server start >>"$OUT/run.log" 2>&1
for i in $(seq 1 600); do
    H="$(curl -s -m 2 http://127.0.0.1:4655/v1/health || true)"
    if echo "$H" | grep -q '"ready"'; then break; fi
    if echo "$H" | grep -q '"unavailable"'; then break; fi
    sleep 2
done
log "health: $H"
echo "$H" > "$OUT/health.json"
WANT="${V#v}"
GOT="$(echo "$H" | python3 -c 'import json,sys;print(json.load(sys.stdin).get("version",""))' 2>/dev/null)"
if ! echo "$H" | grep -q '"ready"' || [[ "$GOT" != "$WANT" ]]; then
    log "ABORT: server not ready or version mismatch (want $WANT, got $GOT)"
    "$INKENTRY_BIN" --config "$CFG" server stop >>"$OUT/run.log" 2>&1
    exit 1
fi

for SET in "${SETS[@]}"; do
    NAME="${SET%/*}"
    CORPUS="$(ls -d "$CORPORA"/$( [[ $NAME == *lago* ]] && echo getlago-lago || echo inkentries-inkentry )-*)"
    log "index $SET ($CORPUS)"
    T0=$(python3 -c 'import time;print(time.time())')
    "${PY[@]}" index --set "$SET" --mode hybrid --cache-dir "$CACHE" --corpus-dir "$CORPUS" >"$OUT/$NAME-index.log" 2>&1
    RC=$?
    T1=$(python3 -c 'import time;print(time.time())')
    WALL=$(python3 -c "print(round($T1-$T0,1))")
    log "index rc=$RC wall=${WALL}s"
    (cd "$CORPUS" && "$INKENTRY_BIN" --config "$CFG" status --format json >"$OUT/$NAME-status.json" 2>>"$OUT/$NAME-status.err") || true
    echo "{\"version\":\"$V\",\"set\":\"$SET\",\"index_wall_seconds\":$WALL,\"index_rc\":$RC}" >"$OUT/$NAME-timing.json"
    [[ $RC -ne 0 ]] && { tail -20 "$OUT/$NAME-index.log" | tee -a "$OUT/run.log"; continue; }
    log "evaluate $SET"
    "${PY[@]}" evaluate --set "$SET" --mode hybrid --cache-dir "$CACHE" --corpus-dir "$CORPUS" \
        --out "$OUT/$NAME-eval.json" >"$OUT/$NAME-eval.log" 2>&1
    log "eval rc=$? $(grep -m1 -E 'R@10|overall' "$OUT/$NAME-eval.log")"
done

cp "$INKENTRY_STATE_DIR/server.log" "$OUT/server.log" 2>/dev/null
"$INKENTRY_BIN" --config "$CFG" server stop >>"$OUT/run.log" 2>&1
sleep 3
log "done"
