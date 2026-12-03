# lateon: multi-vector quality per byte

Can a multi-vector (ColBERT-style) index get close to the size of inkentry's
single-vector index without giving back its retrieval quality? LateOn-Code-edge
(17M parameters, 48 dimensions per token) embeds fast enough to be interesting.
It lost earlier on index size: one vector per token is about 118 vectors per
Lago chunk. This experiment measures both axes on the chunks the product
actually embeds.

```bash
bash codeknown/run.sh --set code-knownitem-lago/v1 --mode text   # the corpus and its index
uv run --quiet --with-requirements requirements-ml.txt python3 lateon/run.py \
    --set code-knownitem-lago/v1 --pool-factors 1,2,3,4 --mrl-dims 448,224
```

## Variants

| Family | Variant | Bytes per chunk |
|---|---|---|
| single-vector (the bar) | F2LLM-v2-330M, int8, 896 dims (what the product stores) | 896 |
| | Matryoshka truncation to 448 / 224 dims | 448 / 224 |
| multi-vector | LateOn-Code-edge, hierarchical token pooling at keep 1, ½, ⅓, ¼ | tokens × per-token bytes |
| | × storage fp16 (96 B/token), int8 (48 B/token), 2-bit residual (≈ 14 B/token) | |

**Token pooling** is PyLate's training-free hierarchical clustering
(`pool_factor`). The first token is protected. **2-bit residual** is
ColBERTv2-style compression:

- **Centroid:** each token stores the id of its nearest k-means centroid
  (8192 centroids by default, fitted on a 400k-token sample).
- **Residual:** 2 bits per dimension encode the residual, cut at its
  quartiles and reconstructed at octiles.

Each variant is scored dense-only, and fused with the product's full-text list
by a Python port of `search_hybrid`. Both use codeknown's hit rule, which
counts a top-10 result in the target's file whose span overlaps the target.
Retrieval is exhaustive MaxSim, not PLAID. The numbers show what the
representation loses, not what an approximate index loses on top.

Output: a printed table and `results/lateon-<set>-<timestamp>.json`.

## Status

**What exists:** the script, smoke-tested on a 2k-chunk subset of Lago. In the
smoke run, LateOn encoded about 8.5× faster than F2LLM on CPU, and 2-bit
residuals with only 512 centroids lost quality (expected at that size).
**What does not, yet:** the full-set result. The run is in progress; see the
pull request for the table once it lands.

## Caveats

- **The corpus is AGPL.** Lago is AGPL-3.0. Nothing from it is committed;
  vectors and caches live in `~/.cache/inkentry-bench/lab/`.
- **One codebase.** Lago is a single Ruby codebase, and known-item queries are
  one query type.
- **The fusion port is a proxy.** It ports the product's formula; it is not
  the product. A LateOn number would need a product integration to be
  reported as a product number.
- **Bytes per chunk count vectors only.** They exclude sqlite-vec row overhead
  and, for 2-bit, the centroid table, a fixed cost of 8192 × 48 × 2 B ≈ 0.8 MB
  per index.
