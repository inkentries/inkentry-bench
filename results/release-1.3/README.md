# Release comparison: 1.0 → 1.3

Fresh-index wall time and known-item retrieval for every minor release from
1.0 to 1.3, measured the same way on the same machine. These are the numbers
for the 1.3.0 release post. The tables are in [TABLE.md](TABLE.md), generated
by `python3 table.py`.

## What was measured

| | |
|---|---|
| Date | 2026-12-01 |
| Machine | Apple M3 Pro, Metal |
| Eval sets | `code-knownitem-inkentry/v1` (inkentry @ `ead04c85`), `code-knownitem-lago/v1` (lago @ `02a4bc8d` with submodules), 375 queries each |
| Mode | hybrid, `--only-code`, top 10 |
| Harness | `codeknown/evaluate.py` from this repo, run by [`run.sh`](run.sh) |

| version | product commit | build features |
|---|---|---|
| 1.0.0 | `5fc6050f4516` (tag) | `rich-formats,metal` |
| 1.1.0 | `0cab43d6b6e8` (tag) | `rich-formats,llama-metal` |
| 1.2.0 | `cef5a63e1e70` (tag) | `rich-formats,llama-metal` |
| 1.3.0 | `f3ae1c1e6dae` (release commit) | `rich-formats,llama-metal` |

All builds were `cargo build --release --locked`.

## How it was run

One version at a time, nothing else indexing or querying. For each version,
`run.sh`:

1. Starts that build's own `inkentry-server` with a per-version state
   directory, so the CLI cannot reach a server from another version. The
   server picks the embedding runtime, so a mismatched server would measure
   the wrong engine.
2. Waits for the embedder to report `ready` and checks that `/v1/health`
   reports the expected version. The run aborts if either check fails. Model
   load is excluded from the timing.
3. Times the harness `index` phase (a fresh index), then runs `evaluate`.

"index wall" is that timed phase. "embedded/s" is embedded chunks divided by
index wall.

## Reading the numbers

- **Embedded/s is not comparable across 1.1 → 1.2.** From 1.2 only named code
  is embedded; tests and unnamed windows are kept for full-text search only.
  Use index wall time to compare "how long until search works". 1.2 → 1.3 is
  like-for-like.
- **1.1 changed only the embedding engine**, so its retrieval matches 1.0.
  The retrieval jump is in 1.2 (chunking and full-text changes); 1.3 adds
  score fusion on top.
- **R@1 of 0.011 on inkentry for 1.0 and 1.1 is real.** Those versions rank
  `CLAUDE.md`'s module map, which names nearly every file, first for most
  queries.
- **Single runs.** Repeat noise is about ±0.008 R@10. 1.2 reproduced its
  earlier runs exactly, and 1.3's lago wall matched an earlier 554 s run.

## Files

Each `v*/` directory holds, per eval set: `-timing.json` (index wall),
`-status.json` (`inkentry status` after indexing), `-eval.json` (harness
report), plus `health.json` and `run.log`.

**1.0.0 has two directories.** `v1.0.0-first/` is the first run. Its lago
result is the one in the table. Its inkentry eval failed because 1.0 has no
`search -q`, which this commit's harness change fixes. `v1.0.0/` is a clean
re-run of inkentry alone after that fix (index wall 840 s, against 850 s in
the first run). The first run's lago index briefly overlapped an inkentry
eval that was then stopped, which may have added seconds to its 3,102 s.

## Re-running

```bash
MODEL_DIR=<dir> bash results/release-1.3/run.sh v1.0.0 <bin-dir>   # 1.0.x only
bash results/release-1.3/run.sh v1.3.0 <bin-dir>
```

`<bin-dir>` holds that version's `inkentry` and `inkentry-server`. Scratch
state goes to `$BENCH_WORK` (default `$TMPDIR/release-bench`).

**1.0.x cannot download its own model any more**: its Hugging Face client
does not follow the hub's current relative redirects. Fetch
`f2llm-v2-330m-q8_0.gguf` and `tokenizer.json` from
`spelunk-cloud/F2LLM-v2-330M-Q8_0-GGUF`, put the model's `config.json` beside
them, and pass that directory as `MODEL_DIR`.

1.1 and later delete the older engine's model files from the shared model
cache, so running 1.0 after a newer version needs `MODEL_DIR` even if it
worked before.
