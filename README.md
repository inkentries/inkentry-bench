# inkentry-bench

Benchmark harness for [inkentry](https://github.com/inkentries/inkentry): retrieval
quality, agent task completion, and indexing performance. Nothing here runs in
CI — these are manual runs, taken before and after changes to the indexer,
chunker, embedding pipeline, or ranking.

---

## Capture a retrieval baseline

**Anything that changes how results are ranked needs a before/after number.**
Some ranking regressions are invisible to tests: fusing scores computed under
different embedding instruct prefixes, for instance, produces a plausible
ordering that is quietly worse, and no assertion fails. A measured number is
the only thing that catches it.

One command, from a clean checkout:

```bash
INKENTRY_SECRET_STORE=file bash codesearchnet/run.sh --samples 500 --seed 0
```

That does all three phases: samples 500 CodeSearchNet Python functions, writes
them to disk as a corpus, indexes the corpus with your current `inkentry`
build, and queries it. It prints MRR@10, Recall@5 and Recall@10, and writes
`results/codesearchnet-hybrid-<timestamp>.json`.

**Then make your change, rebuild, and re-run with the same flags.** Two runs
are comparable when `--samples`, `--seed`, `--languages` and the retrieval
condition match and the corpus was rebuilt the same way; the result JSON
records all of them plus the inkentry version, so a pair of files can be
checked rather than trusted.

Compare with:

```bash
python3 report.py results/codesearchnet-hybrid-<before>.json results/codesearchnet-hybrid-<after>.json
```

### The three run modes

Indexing is the slow phase — it embeds every chunk, and on a laptop CPU that is
minutes for 500 functions and hours for a full repository. The query phase is
seconds. What you may skip depends on what you are comparing:

| Invocation | Corpus | Index | Use it for |
|---|---|---|---|
| no flag | re-sampled | **deleted, rebuilt** | the first run, or a new `--seed`, `--samples` or `--languages` |
| `--reuse-corpus` | kept | **deleted, rebuilt** | a before/after of an indexing, chunking, embedding or ranking change, and repeats for variance |
| `--reuse-index` | kept | kept | comparing the default ranking against `--only-text` over one index |

The two rebuilding modes delete `<corpus-dir>/corpus/.inkentry` before
indexing, and that deletion is what makes them mean anything. Indexing is
content-hash incremental: an unchanged file is skipped, and the same `--seed`
re-materializes byte-identical files. With the previous index still on disk,
every file is hash-skipped and the run silently re-measures the index that was
already there — a repeat that measures nothing, or worse, a "fresh" number
taken from an index some older binary built.

`--reuse-index` keeps the index on purpose, so it is the one mode where that
risk remains. It is **not** valid for a before/after comparison of a change to
indexing, chunking or embedding: nothing about the index is rebuilt, so no such
change can show up. (It implies `--reuse-corpus`.)

`--samples 100` gives a fast smoke number. It is too small to trust for a
reported figure — expect several points of noise.

Repeated runs are not bit-identical even over a byte-identical index: ranking
ties break differently between runs. Two runs at 120 samples over one untouched
index differed by 0.008 on Recall@10. Treat differences of that order as noise,
not signal.

### Options

`--languages python` (comma-separated; CodeSearchNet ships go, java,
javascript, php, python, ruby) · `--samples 500` · `--seed 0` ·
`--only-text` · `--corpus-dir DIR` (default
`~/.cache/inkentry-bench/codesearchnet`) · `--out FILE`

### Retrieval conditions

Queries run with `--only-code`. The corpus is materialized CodeSearchNet
functions and holds no memory entries, so the interleaved default would embed
each query against an empty memory corpus and roughly double the per-query wall
time for nothing.

That leaves one knob, and the result JSON records it twice: as a `condition`
label, and as the literal `search_args` that were passed.

| Flag | `condition` | `search_args` |
|---|---|---|
| none | `hybrid` | `["--only-code"]` |
| `--only-text` | `text` | `["--only-code", "--only-text"]` |

The `hybrid` and `text` labels name the retrieval behaviour, not a flag. They
are kept so runs stay comparable with baselines captured before the search
flags changed.

### What the number means

Each sample is a real function and its real docstring. The docstring is the
query; a hit is that function appearing in the top 10.

**The docstring is stripped from the indexed body**, because it is the query —
leaving it in lets full-text search match the query against itself and score a
perfect 1.0, which measures nothing and hides regressions. Pass
`--keep-docstrings` to reproduce the leaky variant; the result JSON records
which way it ran in `docstrings_kept`.

The corpus is assembled from sampled functions rather than whole repositories,
so absolute scores are not comparable to published CodeSearchNet numbers. They
are comparable to *each other*, which is what a before/after needs.

### The in-domain alternative

`ownrepo/golden_eval.py` builds a golden set straight out of an existing index
— every chunk with a symbol name and a doc comment becomes a (query, target)
pair. No downloads, no corpus to build, and it measures retrieval over real
inkentry code rather than sampled Python:

```bash
cd /path/to/indexed/repo
INKENTRY_SECRET_STORE=file python3 /path/to/inkentry-bench/ownrepo/golden_eval.py \
    --samples 150 --conditions hybrid,text --model-label <embedding-model>
```

It needs an already-indexed repository and is read-only on the database. Note
the leakage caveat in its module docstring: inkentry's embedding text includes
the doc comment, so absolute numbers run high. Fine for relative comparison,
not for a published figure.

---

## Overview

| Tier | Benchmark | Model | Cadence |
|------|-----------|-------|---------|
| **Primary** | CrossCodeEval | gemma-4-e2b-it (local) | Pre-release |
| **Primary** | SWE-bench | any OpenAI-compatible | Pre-release |
| Secondary | SWE-bench (Claude) | claude-sonnet-4-6 | Major releases only |
| Retrieval | CodeSearchNet | model-agnostic | On indexer/chunker/ranking changes |
| Retrieval | Known-item code (`codeknown/`) | model-agnostic | On indexer/chunker/ranking changes |
| Retrieval | semble code search (`semblebench/`) | model-agnostic | On indexer/chunker/ranking changes |
| Retrieval | Own-repo golden set | model-agnostic | On indexer/chunker/ranking changes |
| Retrieval | Code-graph | model-agnostic | On graph/indexer changes |

---

## Prerequisites

- `inkentry` in PATH (build: `cargo build --release`). Set `INKENTRY_BIN` to
  point at a specific binary instead.
- **`INKENTRY_SECRET_STORE=file`.** Anything that links the inkentry crate
  blocks forever on a keyring unlock prompt without it. The run scripts export
  it; set it yourself when invoking a Python evaluator directly.
- `uv` in PATH — run scripts use `uv run` and install Python deps from
  `requirements.txt` automatically.
- Docker, for SWE-bench only.
- A local OpenAI-compatible server at `http://127.0.0.1:1234` with
  `gemma-4-e2b-it` loaded, for the Gemma benchmarks only.

## Baselines

One committed baseline exists, for CodeSearchNet retrieval:
`results/codesearchnet-baseline/`. It is the median of three repeats against a
recorded product commit, taken before the unified-search rank-fusion change,
and it is the reference point for ranking work measured against that commit.
Read its README before comparing anything to it — in particular, a comparison
is only meaningful at the same `--seed` and sample count.

Every other benchmark here predates the rename from the previous product, and
its recorded numbers were measured against that product's index, embedding
model and ranking — they are not inkentry numbers and comparing against them
would be misleading. Capture your own "before" run and keep the file.

The two places where pre-rename measurements survive are labelled as such:
`linearrag/results.json` and `linearrag/labels.json` (see `linearrag/README.md`).
Fabricated test fixtures live in `tests/fixtures/` and are labelled too. Other
runs land in `results/`, which is gitignored apart from the committed
baselines.

## SWE-bench repo setup

The SWE-bench local scripts expect each task's repo cloned at the pre-fix commit under `repos/<task_id>/`, with an `ISSUE.txt` alongside. Run once before benchmarking:

```bash
bash setup_repos.sh
```

This fetches task metadata from HuggingFace (`princeton-nlp/SWE-bench_Verified`) and clones each repo at the correct base commit. Re-running is idempotent; already-correct checkouts are skipped. Requires internet access and `uv`.

`--git-timeout` is enforced via a `timeout`/`gtimeout` binary. macOS ships neither; install GNU coreutils (`brew install coreutils`) for `gtimeout` to enforce it, otherwise the script runs git ops without a per-command timeout.

Options: `--tasks N` (first N only) · `--repos-dir DIR` · `--dataset SLUG`

**For Claude benchmarks (secondary):**
- `ANTHROPIC_API_KEY` in environment
- Docker

---

## RepoBench (cross-file completion)

Measures whether `inkentry_search` helps complete lines that require symbols from other files. Uses [RepoBench-Python](https://huggingface.co/datasets/tianyang/repobench_python_v1.1), `cross_file_first` split: the completion point requires a symbol introduced in another file, making it the most relevant split for measuring inkentry's retrieval benefit.

```bash
# Inkentry condition
bash gemma/crosscodeeval/run.sh --condition inkentry --repo-path /path/to/indexed/repo

# Control condition — run this too; there is no committed baseline to compare against
bash gemma/crosscodeeval/run.sh --condition baseline --samples 400
```

**Options:** `--split cross_file_first|cross_file_random|in_file` · `--samples 200` · `--model gemma-4-e2b-it` · `--api-base-url http://127.0.0.1:1234/v1`

**Metrics:** `exact_match`, `edit_similarity`, `identifier_recall`

---

## SWE-bench (local model)

Measures whether `inkentry_search` helps fix real GitHub issues. Uses the same 50-task slice as the Claude variant so results are directly comparable.

```bash
# Run agent + Docker harness in one step (recommended)
bash agents/swebench_run.sh \
    --condition inkentry_search \
    --model gemma-4-e2b-it \
    --api-base-url http://127.0.0.1:1234/v1 \
    --eval

# Agent run only (then eval separately)
bash agents/swebench_run.sh \
    --condition inkentry_search \
    --model gemma-4-e2b-it \
    --api-base-url http://127.0.0.1:1234/v1

# Evaluate a prior agent run
bash agents/swebench_eval.sh \
    --results results/swebench-inkentry_search-<timestamp>.json \
    --patches-dir patches/inkentry_search-<timestamp>
```

Repo checkouts are expected at `repos/<task_id>/` (via `setup_repos.sh`). Each directory must contain an `ISSUE.txt`. Patches are saved to `patches/<condition>-<timestamp>/` during the agent run. Pass `--eval` to automatically invoke the Docker harness after all tasks complete.

> **Note:** `gemma/swebench_local/run.sh` is retired; it always outputs `resolved=0` because it never ran the Docker harness. Use `agents/swebench_run.sh` instead.

**Metrics:** `resolve_rate` (via harness), `median_tokens_per_task`, `median_wall_seconds`

---

## SWE-bench (Claude) - secondary

```bash
bash swebench/run.sh --condition baseline --tasks 50
bash swebench/run.sh --condition inkentry  --tasks 50
```

Requires `ANTHROPIC_API_KEY`. Results go to `results/swebench-{condition}-{timestamp}.json`.

---

## Code-graph - call graph retrieval quality

Model-agnostic. Measures how well the code graph retrieves files containing callers/callees/implementers of a symbol, compared against `git grep` and `inkentry search` as baselines. The graph condition reads edges from `inkentry plumbing graph-edges --symbol <name>`; the search condition runs `inkentry search <symbol> --only-code`.

**Repo setup:** clone the benchmark repos somewhere *outside* this repository (to avoid polluting the inkentry index), then point the evaluator at them:

```bash
mkdir -p ~/inkentry-bench/repos
git clone https://github.com/BurntSushi/ripgrep      ~/inkentry-bench/repos/ripgrep
git clone https://github.com/django/django            ~/inkentry-bench/repos/django__django-12125
git clone https://github.com/sympy/sympy              ~/inkentry-bench/repos/sympy__sympy-20590
```

Index each repo with inkentry before running:

```bash
for repo in ~/inkentry-bench/repos/*/; do inkentry index "$repo"; done
```

**Run:**

```bash
# via --repos-dir flag
python graph/evaluate.py \
    --tasks graph/tasks.json \
    --repos-dir ~/inkentry-bench/repos \
    --k 10 \
    --out results/graph.json

# or via environment variable
export INKENTRY_BENCH_REPOS=~/inkentry-bench/repos
python graph/evaluate.py --tasks graph/tasks.json --k 10
```

**Metrics:** `precision@k`, `recall@k`, `F1` (averaged across all 42 tasks in three repos: ripgrep, django, sympy).

---

## CodeSearchNet — retrieval quality

Model-agnostic. Measures how accurately `inkentry search` retrieves code for
natural-language queries. `run.sh` builds and indexes its own corpus, so it does
not need a repository indexed beforehand.

See [Capture a retrieval baseline](#capture-a-retrieval-baseline) above for the
full invocation, the comparability rules, and the docstring-leakage caveat.

**Metrics:** `mrr_at_10`, `recall_at_5`, `recall_at_10`

---

## Known-item code retrieval: `codeknown/`

Model-agnostic. Measures whether `inkentry search` finds a known piece of code
in a real repository at a pinned commit. The input is three frozen eval sets
under `evalsets/` (see `evalsets/README.md`), each named and versioned as
ADR-098 D4 requires:

| set | corpus | targets | queries |
|---|---|---|---|
| `code-knownitem-inkentry/v1` | inkentry at `ead04c85` | 100 Rust definitions, 25 docs sections | 375 |
| `code-knownitem-lago/v1` | getlago/lago at `02a4bc8d`, with its `api` and `front` submodules | 70 Ruby, 20 TS/TSX, 15 Go, 20 Markdown | 375 |
| `code-knownitem-lago-uncovered/v1` | the same lago commit | 20 TS/TSX `const` arrow functions, 10 Rails class bodies (targeted, not random) | 90 |
| `code-knownitem-lago-railsbody/v1` | the same lago commit | 50 single statements from the class bodies of large Rails models | 150 |

Each target is a path and a line span. There are three queries per target, one
in each style: `concept` (plain language, no identifiers), `keywords` (2 to 5)
and `identifier` (names a symbol). A query **hits** when a ranked result in
the top 10 is in the target's file and its line span overlaps the target's.
The **file-level** variant needs only the file. The rule never uses a chunk id,
so a set stays valid across chunker changes.

```bash
bash codeknown/run.sh --set code-knownitem-inkentry/v1 --mode text
bash codeknown/run.sh --set code-knownitem-lago/v1 --mode text --repo-dir ~/src/lago
bash codeknown/run.sh --set code-knownitem-lago-uncovered/v1 --mode text --reuse-index
bash codeknown/run.sh --set code-knownitem-lago-railsbody/v1 --mode text --reuse-index
```

The run prints R@1, R@5, R@10, MRR@10 and file-level R@10, overall, by query
style and by target language. It writes
`results/codeknown-<set>-<version>-<mode>-<timestamp>.json`, which holds the
set name and version, the condition and literal `search_args`, the inkentry
version and the sha256 of the binary, the corpus commit, the index's chunk and
embedding counts, and every query's rank. That per-query data is what lets two
runs be paired.

Compare two runs of the same set with:

```bash
python3 codeknown/compare.py results/codeknown-<A>.json results/codeknown-<B>.json
```

It prints both runs' metrics, the R@10 difference with a paired bootstrap 95%
CI, and the number of queries found only by A and only by B. The bootstrap
resamples *targets*, not queries, because the three queries on one target are
not independent. It refuses to pair different sets, different versions of a
set, or runs over different queries. Pairing two conditions (`text` against
`hybrid`) over one set is allowed.

### Modes

| `--mode` | index | queries | cost |
|---|---|---|---|
| `text` (default) | `INKENTRY_MODE=offline inkentry index`: parse and full-text only, no embedding | `--only-code --only-text`, offline | about 25 seconds end to end for inkentry, two minutes for lago |
| `hybrid` | full index, embedded through a local `inkentry-server` | `--only-code`, best-available ranking | about 10 minutes for inkentry, about an hour for lago |

The `text` and `hybrid` labels match `codesearchnet/`. Before evaluating,
`hybrid` checks that every chunk is embedded and that semantic search goes
through a loopback server. Without those checks, a missing server would
silently turn it into a second `text` run.

### Corpus and index

The corpus is `git archive` of the pinned commit, plus each submodule's
archive at the commit the superproject pins. With `--repo-dir` it comes from a
local clone, and its submodules must be checked out. Without it, each commit
is fetched from the set's URL with `--depth 1` into
`~/.cache/inkentry-bench/codeknown/git/`. Corpora live in
`~/.cache/inkentry-bench/codeknown/corpora/<repo>-<commit>/`, so two sets on
one commit share a corpus and an index. Before indexing, every target span is
checked against the `span_sha256` frozen in the set. A wrong commit, a missing
submodule or rewritten line endings fails the run, instead of scoring as
misses.

Every mode that indexes **deletes `<corpus>/.inkentry` first**, for two
reasons:

- Indexing is content-hash incremental. Left in place, the old index is
  hash-skipped, and the run re-measures an index some other binary built.
- A repository can commit its own `.inkentry/config.toml`. inkentry's own does,
  and it says `cloud = true`. Left in place, that config would send the
  corpus to the hosted cloud for embedding.

| Invocation | Corpus | Index |
|---|---|---|
| no flag | re-materialized | **deleted, rebuilt** |
| `--reuse-corpus` | kept (spans re-checked) | **deleted, rebuilt** |
| `--reuse-index` | kept | kept: evaluate only; recorded as `index.reused` |

The same caveat applies as for CodeSearchNet: `--reuse-index` cannot show a
change to indexing, chunking or embedding. Re-materializing a lago set deletes
the index that the other lago set shares.

Each `inkentry` call is isolated from the machine it runs on:

- It gets an explicit, near-empty `--config`, so the personal config is never read.
- It runs from inside the corpus, so no other project's config applies.
- Inherited `INKENTRY_*` variables such as `INKENTRY_SERVER_URL` are dropped.
- The project registry is private to the harness.
- `INKENTRY_SECRET_STORE=file` and `NO_COLOR=1` are set.

After `inkentry index` returns, the harness waits for the index lock to be
released. A detached child keeps writing to the index (title-less refinement
and conventions), and querying while it runs would measure an index that is
still changing. Set `INKENTRY_BIN` to choose a binary.

### What it can and cannot claim

The queries were written by an LLM that saw each target chunk. They are **not
blind**, and the `identifier` style names the target's own symbols by
construction. By ADR-098 D4 these sets are **guards**: they catch a change
that breaks code retrieval, and they serve as a development signal while
tuning ranking. They are not evidence that retrieval is good, and they are not
a comparison against other tools. Report them as relative numbers between two
builds, never as absolute quality.

- `code-knownitem-inkentry` is code that the people tuning the ranking know.
  Read it next to `code-knownitem-lago`.
- `code-knownitem-lago-uncovered` is a hand-picked sample of two code shapes.
  Never pool it with the random sets.
- `code-knownitem-lago-railsbody` samples one code shape, class-level
  declarations in large Rails models. Its targets are single statements, so
  the overlap rule is much stricter there than for the region-sized Ruby
  targets in `code-knownitem-lago-uncovered`.
- The overlap rule is lenient. A large chunk that covers the target counts as
  a hit, so a coarser chunker can gain chunk-level recall without getting
  better at finding code.

**Noise floor.** `text` mode is deterministic. Two runs with fresh indexes,
from the same binary, gave identical ranks on all 375 queries of
`code-knownitem-inkentry/v1` (inkentry 1.1.0, main). Any non-zero difference in `text` mode
therefore comes from the build. The `hybrid` noise floor has not been measured
yet. Measure it with two fresh-index runs before trusting a small `hybrid`
delta.

**Metrics:** `recall_at_1`, `recall_at_5`, `recall_at_10`, `mrr_at_10`,
`file_recall_at_10`

---

## semble code search: `semblebench/`

Model-agnostic. Runs inkentry over the public code-search benchmark from
[MinishLab/semble](https://github.com/MinishLab/semble/tree/main/benchmarks):
63 repositories in 19 languages, each pinned to a commit, with about 20
natural-language queries per repository (1,251 in all), labelled with the
files that answer them. semble publishes NDCG@10 per language for itself and
for other tools (CodeRankEmbed, ColGREP and more), so a run here is comparable
with numbers someone else produced. Its queries and labels were generated by
an LLM and checked by an LLM judge.

```bash
bash semblebench/run.sh                         # all 63 repositories
bash semblebench/run.sh --language csharp --language java
python3 semblebench/compare.py results/semble-<A>.json results/semble-<B>.json
```

`run.sh` checks semble out at a pinned commit, for `repos.json` and the query
annotations only; nothing from the benchmark is copied into this repository.
Each repository's benchmark root is `git archive`d at its pinned revision into
`~/.cache/inkentry-bench/semble/corpora/`, indexed fresh with embeddings
through a local `inkentry-server`, and queried with `inkentry search
--only-code` (the shared helpers in `codeknown/evaluate.py`, so the same
loopback and embedding checks apply). The server's version must match the
inkentry under test.

Scoring follows semble's own runner (`benchmarks/metrics.py`): a result covers
a target when its path matches (semble's suffix match) or its span overlaps a
target span; a query's NDCG@10 counts each primary and secondary target once,
at the rank of its first covering result; a language is the mean of its
repositories and the overall score the mean of all 63. `compare.py` prints
both runs per language with a paired bootstrap 95% CI over queries.

Repositories in a language inkentry does not parse (Scala, Elixir, Haskell,
Lua, Zig, bash) index empty and score 0, which the overall number includes.
Read the per-language rows, or the mean over parsed languages, when comparing
with semble's table.

The result JSON (`results/semble-hybrid-<timestamp>.json`) records the semble
commit, the inkentry version and binary sha256, every repository's index time,
file and chunk counts, and every query's ranks and top-10 results. A rerun to
the same `--out` with the same binary resumes repository by repository.

## Comparing results

```bash
python report.py results/crosscodeeval-baseline-<ts>.json results/crosscodeeval-inkentry-<ts>.json
```

The inkentry run scripts print this comparison automatically when a baseline exists. You can also compare any two result files directly.

Example output:
```
| benchmark      | condition | model                    | exact_match | edit_sim | id_recall | med_wall_s |
|----------------|-----------|--------------------------|-------------|----------|-----------|------------|
| crosscodeeval  | baseline  | gemma-4-e2b-it (local)  | 0.170       | 0.481    | 0.224     | 3.800      |
| crosscodeeval  | inkentry   | gemma-4-e2b-it (local)  | 0.210       | 0.541    | 0.291     | 4.100      |
```

---

## Paired statistics

`report.py` gives a quick side-by-side of aggregate figures. For any *published*
agentic comparison, use `paired_stats.py` instead: it applies the reporting
standards below over per-task result files (arrays of records, or the
post-harness `{"aggregate": ..., "tasks": [...]}` form).

```bash
python paired_stats.py \
    tests/fixtures/swebench-local-baseline.json \
    tests/fixtures/swebench-local-treatment.json
```

Those two files are fabricated input for exercising the tool, not measurements
— see `tests/fixtures/README.md`.

What it computes:

- **McNemar's exact test**, paired by `task_id` on the task-level binary outcome
  (`resolved`/`passed`). Discordant pairs and an exact binomial p-value are
  reported. This is a paired test (not a two-proportion z-test) because both
  conditions run the same tasks. Multi-seed cells collapse to one outcome per
  task by majority vote before pairing.
- **Bootstrap 95% CIs** over per-seed cell means (`mean +/- half-width [lo, hi]`),
  reproducible via a fixed RNG seed. Needs n>=3 seeds.
- **Deterministic layers** (retrieval benchmarks, n=1) are stated as
  `deterministic, n=1` rather than given a fabricated CI.
- **Cell-labeled output:** every figure names its full cell (model, harness,
  condition, instance_filter, n). The tool **refuses (errors)** to aggregate
  across records with differing model / harness / condition; pass `--filter` to
  label the instance subset.
- **Negative results** are printed as `not significant`, never dropped.

**Power note:** the 50-task slice can only detect large effects (about +/-15pp).
Headline claims must come from the filtered subset or the 150+ question set.

Fabricated fixtures live in `tests/fixtures/`; real runs land in `results/`
(gitignored).

---

## Metrics reference

| Metric | Benchmark | Meaning |
|--------|-----------|---------|
| `exact_match` | CrossCodeEval | Fraction of completions that exactly match ground truth |
| `edit_similarity` | CrossCodeEval | Average SequenceMatcher ratio between prediction and ground truth |
| `identifier_recall` | CrossCodeEval | Fraction of identifiers in ground truth that appear in the prediction |
| `resolve_rate` | SWE-bench | Fraction of tasks where the patch passes all tests (set by harness) |
| `mrr_at_10` | CodeSearchNet, own-repo, codeknown | Mean Reciprocal Rank at 10 |
| `recall_at_5/10` | CodeSearchNet, own-repo, codeknown | Fraction of queries where ground truth appears in top 5/10 results |
| `recall_at_1` | codeknown | Fraction of queries whose target is the top result |
| `file_recall_at_10` | codeknown | Fraction of queries with a top-10 result in the target's file |
| `median_tokens_per_task` | SWE-bench | Median total tokens per task |
| `median_wall_seconds` | All | Median wall-clock seconds per task/query |
