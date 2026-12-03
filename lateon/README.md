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

## Result: `code-knownitem-lago/v1` (2026-12-03)

- **Set:** 375 queries (125 targets × 3 styles) over 24,065 embedded chunks.
- **Hit rule and fusion:** codeknown's hit rule, and the Python port of the
  product's fusion.
- **Result file:** `results/lateon-code-knownitem-lago-v1-20261203T121715Z.json`
  (not committed).
- **Token count:** LateOn produced 155 raw tokens per chunk on the full set.
  The 118 from the smoke subset was an underestimate.

| Variant | B/chunk | × today | dense R@10 | dense MRR@10 | fused R@10 | fused MRR@10 |
|---|---:|---:|---:|---:|---:|---:|
| full-text only | 0 | 0 | – | – | 0.701 | 0.512 |
| **F2LLM int8 896d (product today)** | 896 | 1.00 | 0.800 | 0.603 | **0.861** | **0.663** |
| F2LLM int8 448d (MRL) | 448 | 0.50 | 0.787 | 0.583 | 0.867 | 0.656 |
| F2LLM int8 224d (MRL) | 224 | 0.25 | 0.768 | 0.567 | 0.861 | 0.651 |
| LateOn all tokens, fp16 | 14,896 | 16.6 | 0.789 | 0.581 | 0.840 | 0.635 |
| LateOn all tokens, int8 | 7,448 | 8.3 | 0.787 | 0.582 | 0.840 | 0.639 |
| LateOn all tokens, 2-bit | 2,114 | 2.4 | 0.768 | 0.575 | 0.843 | 0.622 |
| LateOn keep ½, int8 | 3,736 | 4.2 | 0.787 | 0.588 | 0.837 | 0.628 |
| **LateOn keep ½, 2-bit** | 1,060 | 1.18 | 0.795 | 0.575 | 0.837 | 0.625 |
| LateOn keep ⅓, 2-bit | 709 | 0.79 | 0.765 | 0.558 | 0.827 | 0.598 |
| LateOn keep ¼, int8 | 1,880 | 2.1 | 0.773 | 0.544 | 0.819 | 0.592 |
| LateOn keep ¼, 2-bit | 534 | 0.60 | 0.733 | 0.521 | 0.805 | 0.583 |

The next table pairs variants against today's product, using a 95% bootstrap
over targets (4,000 iterations). Each target's three queries move together.

| vs F2LLM 896d | dense ΔMRR@10 | fused ΔMRR@10 | fused ΔR@10 |
|---|---|---|---|
| F2LLM 224d (MRL) | −0.036 [−0.053, −0.018] | −0.012 [−0.028, +0.005] | +0.000 [−0.024, +0.024] |
| LateOn all tokens, int8 | −0.021 [−0.063, +0.021] | −0.024 [−0.056, +0.010] | −0.021 [−0.051, +0.011] |
| LateOn keep ½, 2-bit | −0.028 [−0.074, +0.019] | **−0.038 [−0.074, −0.001]** | −0.024 [−0.059, +0.011] |
| LateOn keep ⅓, 2-bit | −0.045 [−0.091, +0.004] | **−0.064 [−0.104, −0.020]** | −0.035 [−0.067, +0.000] |

### What it says

1. **The size problem is solvable.** Token pooling at keep ½ plus 2-bit
   residuals takes LateOn from 14.9 KB to 1.06 KB per chunk, a 14× cut, with
   no measurable loss in its own dense quality. Pooling and compression
   compose almost for free down to keep ½. Below that, quality falls off.
2. **Dense alone, LateOn at size parity is indistinguishable from F2LLM** on
   this set. At 1.18× today's bytes, it scores R@10 0.795 against 0.800, and
   the MRR difference has a CI spanning zero. That is a 17M-parameter model
   holding level with a 330M one.
3. **Fused, it falls behind, and the reason is the query mix.** By style
   (fused MRR@10, product vs LateOn keep ½ 2-bit):

   | Style | Product | LateOn keep ½, 2-bit |
   |---|---:|---:|
   | identifier | 0.830 | 0.782 |
   | concept | 0.608 | 0.555 |
   | keywords | 0.550 | 0.538 |

   - **Identifier queries:** fusing LateOn with full-text scores *below
     full-text alone* (0.801). Token-level matching overlaps with what BM25
     already does, so it adds little there, while F2LLM's single vector adds
     something BM25 lacks.
   - **Fusion tuning:** the fusion weights and min-max normalisation were
     tuned for F2LLM's cosine distribution, not for MaxSim scores. Part of
     this gap may be tuning, not representation.
4. **The cheapest size lever is already in hand.** F2LLM truncated to 224
   dimensions (Matryoshka) is 4× smaller than today. Its fused MRR is −0.012,
   with a CI spanning zero, and its fused R@10 is identical. At 224 B/chunk
   it beats every LateOn variant at every size.
5. **Query-time cost is the next wall.** These numbers use exhaustive MaxSim
   on CPU:

   | Variant | Tokens | 375 queries |
   |---|---:|---:|
   | all tokens | 3.7M | 190 s |
   | keep ½ | 1.9M | 87 s |

   That is roughly 0.2–0.5 s per query, against milliseconds for a
   single-vector scan of the same index. A product integration needs PLAID
   or similar candidate generation, which this experiment does not measure.

Encode throughput was measured only on the 2k-chunk smoke run, where LateOn
was about 8.5× faster than F2LLM on CPU. The full run reused cached vectors,
so it has no timing.

## Caveats

- **The corpus is AGPL.** Lago is AGPL-3.0. Nothing from it is committed;
  vectors and caches live in `~/.cache/inkentry-bench/lab/`.
- **One codebase.** Lago is a single Ruby codebase, and known-item queries are
  one query type. The codeknown queries were written by an LLM that saw the
  target (they are guards, not blind queries). The `identifier` style
  favours lexical matching by construction.
- **The fusion port is a proxy.** It ports the product's formula; it is not
  the product. A LateOn number would need a product integration to be
  reported as a product number.
- **Bytes per chunk count vectors only.** They exclude sqlite-vec row overhead
  and, for 2-bit, the centroid table, a fixed cost of 8192 × 48 × 2 B ≈ 0.8 MB
  per index.
