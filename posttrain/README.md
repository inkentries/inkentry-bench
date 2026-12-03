# posttrain: fine-tune the embedder on PR-derived pairs

A pipeline that post-trains inkentry's embedder (F2LLM-v2-330M) on *(PR
description → code the PR changed)* pairs mined from public git history. It
exports the result to the exact GGUF the product loads and measures it with the
same harness as every other retrieval change.

**What exists:** the pipeline, end to end, with every stage smoke-tested on
this branch (see below). **What does not:** a trained model, or a result.
Training has only run as a 1-step smoke on CPU. A real run needs a GPU, and
none was available where this was built. Read every number below as a check
that a stage works, not as a finding.

## The stages

```
mine_pairs.py  ──>  train.py  ──>  export_gguf.py  ──>  eval_codeknown.sh   (reported number)
                       │
                       └──>  eval_proxy.py   (fast iteration: no GGUF, no server)
```

All Python runs with the ML requirements, which are kept out of
`requirements.txt` on purpose (torch alone is gigabytes; see
`requirements-ml.txt`):

```bash
uv run --quiet --with-requirements requirements-ml.txt python3 posttrain/<script>.py ...
```

### 1. Mine pairs — `mine_pairs.py`

```bash
python3 posttrain/mine_pairs.py --out ~/.cache/inkentry-bench/posttrain/pairs-v1 \
    --depth 1500 --max-per-repo 300
```

Each squash-merged PR of each repository in `repos.json` becomes one example:

- **query**: the PR title and description from the squash commit, with
  trailers, checklists and HTML comments stripped;
- **positives**: the chunks the PR changed. inkentry's own chunker cuts them
  from the files as they were *before* the PR, so the model learns to find code
  that does not yet contain the fix. Each positive is the exact text the
  product embeds (`title: … | text: …`). Chunks the product does not embed
  (text-only) are dropped;
- **hard negatives**: the product's own full-text hits for the query in a
  snapshot of the same repository. Every chunk in a file the PR touched is
  removed, as a conservative guard against false negatives.

This is CORE-Bench's in-domain recipe, adapted to inkentry's chunker and
embedding text. It needs only the `inkentry` binary (offline mode, no server)
and `git`.

**Repositories.** `repos.json` splits whole repositories into train and
held-out, so the held-out metric measures transfer to an unseen codebase,
not recall of one already seen. The corpora of every codeknown eval set (Lago,
inkentry) are listed under `exclude`, and the miner refuses them: training on
the guard sets would make the guard meaningless. All mined repositories are
permissively licensed. Nothing mined is committed; pairs live in the cache.

| Split | Repositories |
|---|---|
| train | gitea (Go), faker (Ruby), hono, astro, vitest (TypeScript), bubbletea (Go) |
| held-out | caddy (Go), httpx (Python) |

vitest squash commits carry the PR title only. Those queries are short, and
the closest to what a developer actually types.

### 2. Train — `train.py`

```bash
python3 posttrain/train.py --pairs ~/.cache/inkentry-bench/posttrain/pairs-v1 \
    --out runs/f2llm-pr-v1 --batch 64 --mini-batch 16 --lora 16 --matryoshka 896,448,224
```

- **Loss:** InfoNCE (`MultipleNegativesRankingLoss`). It scores each query
  against its positive, every other row's positive in the batch, and N mined
  hard negatives. `--mini-batch` switches to the GradCache variant, so a large
  effective batch fits in small-batch memory.
- **Held fixed at product values:** the code-search instruction prefix on
  queries, none on documents, last-token pooling, and L2 normalisation.
- **Batch sampler:** `NO_DUPLICATES`. A query that changed several chunks
  yields several rows, and the sampler keeps two of them out of one batch,
  where one would act as the other's negative.
- **Adapters:** `--lora R` trains low-rank adapters and merges them into the
  weights before saving, because the GGUF converter reads plain weights only.
  Omit it for a full fine-tune.
- **Matryoshka:** `--matryoshka` trains the loss at several truncations. This
  keeps the base model's property that a truncated vector still works, which
  is a cheap index-size lever.
- **Output:** `final/` (a sentence-transformers model) and
  `train_manifest.json`. The manifest holds the held-out IR metrics measured
  before and after training, at the same sequence length.

`--max-len` caps the sequence length *during training only*. The model is
saved with the base model's limit, so nothing downstream truncates silently.

### 3. Export — `export_gguf.py`

```bash
LLAMA_CPP_DIR=~/src/llama.cpp python3 posttrain/export_gguf.py runs/f2llm-pr-v1/final \
    runs/f2llm-pr-v1/f2llm-pr-v1-q8_0.gguf \
    --embed-bin ../inkentry/target/release/examples/embed_throughput \
    --sample-pairs ~/.cache/inkentry-bench/posttrain/pairs-v1/pairs-heldout.jsonl
```

The script converts with llama.cpp's `convert_hf_to_gguf.py` to Q8_0, then runs
two checks:

- **structural:** the export must have the same tensors, architecture, pooling
  type, context length and tokenizer model as the production GGUF;
- **numeric:** the export must embed the same as the trained model through
  inkentry's own llama.cpp engine. The script embeds sample chunks with
  `embed_throughput --dump` and requires a cosine of at least 0.99 against
  sentence-transformers.

Neither check is decoration:

- **Validated path:** the untouched base weights converted this way embed
  bit-identically to the production GGUF (300 Lago chunks, cosine 1.0).
- **A failure the numeric check caught:** the reference encoder truncated at
  the training length while llama.cpp embedded whole chunks. With identical
  weights, the cosine was 0.83.

The commit pinned by the product's llama.cpp binding cannot be fetched from
upstream, so any recent checkout is used. The numeric check is what
establishes that it is compatible.

### 4. Measure

**Fast proxy, for iterating** — `eval_proxy.py`:

```bash
python3 posttrain/eval_proxy.py --model runs/f2llm-pr-v1/final --label pr-v1 \
    --set code-knownitem-lago/v1 --pairs ~/.cache/inkentry-bench/posttrain/pairs-v1
```

- **codeknown proxy:** embeds the set's chunks in Python from the index
  codeknown built. Each chunk is ranked dense-only and fused with the
  product's full-text list, using a Python port of `search_hybrid`. The output
  is in codeknown's result format, with condition `proxy-dense` or
  `proxy-hybrid`, so `codeknown/compare.py` can pair two checkpoints with its
  target-level bootstrap. Run it with `--model` omitted for the base model's
  numbers.
- **held-out PRs:** asks, for each held-out PR, whether the model finds the
  code the PR changed. The corpus is a snapshot of the repository, with the
  touched files swapped for their pre-PR chunks. This is the in-domain metric
  training optimises.

**Reported number** — `eval_codeknown.sh`:

```bash
INKENTRY_BIN=inkentry bash posttrain/eval_codeknown.sh \
    --gguf runs/f2llm-pr-v1/f2llm-pr-v1-q8_0.gguf --set code-knownitem-lago/v1 --label pr-v1
```

The script runs the set in `hybrid` mode through the real product: indexer,
`inkentry-server`, sqlite-vec int8 storage and fusion. To swap the model, it
points the server's model directory at a sandbox that holds the candidate
under the production filename. Your installed model and any running server are
untouched.

The script starts its own server and refuses the run unless the server log
names the sandboxed file as the model it loaded. Run it with the production
GGUF for the "before" number, then pair the two:

```bash
python3 codeknown/compare.py results/<before>.json results/<after>.json
```

## What was smoke-tested here

| Stage | Smoke test | Outcome |
|---|---|---|
| mine | faker + httpx, depth 400 | 30 train / 21 held-out PRs |
| train | 1 optimiser step, LoRA r=4, CPU | runs; ~130 s/step at batch 4, len 128 (CPU is no place to train) |
| export | base weights | bit-identical to production GGUF |
| export | smoke model | numeric check 0.9975 min cosine |
| server swap | sandboxed GGUF, tiny corpus | server loaded the candidate path; hybrid search answered |
| eval_proxy | held-out PRs, base model, 21 httpx PRs, `--max-len 256` | R@1 0.24, R@10 0.67, R@100 0.86, MRR@10 0.38 (n=21: a smoke, not a baseline) |

`eval_codeknown.sh` has not been run end to end on a full set here: a hybrid
index of Lago means embedding about 24k chunks on a 4-core CPU. Its parts (the
sandbox swap, and starting and verifying the server) were exercised
separately.

## Caveats to keep in view

- **Objective shift.** PR descriptions are bug reports and feature requests.
  codeknown queries are known-item lookups ("where is X done"). Training on the
  first can cost the second; codeknown is the guard, not a formality.
- **Ruby is thin.** faker is the only Ruby training repository, and Lago,
  the main guard set, is Ruby. Mined Ruby PRs are scarce (few
  squash-merge-with-body histories), so a gain on Lago would be transfer, not
  in-domain learning.
- **The proxy is not the product.** `proxy-*` numbers come from fp32
  sentence-transformers vectors rounded to int8 and a Python port of fusion.
  They are for ranking checkpoints against each other. A reported number comes
  from `eval_codeknown.sh`.
- **Hard negatives are full-text hits.** They are hard for BM25, not
  necessarily for the embedder. Mining negatives with the model itself
  (a second round) is the obvious next step once a first model exists.
