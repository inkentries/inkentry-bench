"""LateOn-Code-edge against F2LLM-v2-330M on a codeknown set: quality per byte.

The question is whether a multi-vector index can be brought close to the size
of today's single-vector one without giving back its retrieval quality. This
script measures both axes on the same chunks the product embeds:

- **single-vector baseline**: F2LLM-v2-330M as the product stores it (int8,
  896 dims), plus its Matryoshka truncations (the model is MRL-trained), the
  cheapest size lever already available;
- **multi-vector**: LateOn-Code-edge (17M, 48 dims per token), with
  training-free hierarchical token pooling at several keep ratios, each
  stored three ways: fp16, int8, and ColBERTv2-style 2-bit residuals against
  k-means centroids.

Every variant is scored twice with codeknown's own hit rule: dense-only, and
fused with the product's full-text list by a port of the product's hybrid
formula (lab/common.py). Retrieval is exhaustive MaxSim, not PLAID, so the
quality numbers show what the representation loses, not what an approximate
search engine loses on top.

    uv run --quiet --with-requirements requirements-ml.txt python3 lateon/run.py \
        --set code-knownitem-lago/v1

Needs the set's corpus indexed first (`codeknown/run.sh --set ... --mode text`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab import common  # noqa: E402
from lab.common import codeknown  # noqa: E402

F2LLM = "codefuse-ai/F2LLM-v2-330M"
LATEON = "lightonai/LateOn-Code-edge"


def cache_root() -> Path:
    return Path(os.environ.get("INKENTRY_BENCH_CACHE_LAB", Path.home() / ".cache" / "inkentry-bench" / "lab"))


def chunks_digest(chunks: list[common.Chunk]) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c.text.encode())
        h.update(b"\0")
    return h.hexdigest()[:16]


# ── single vector ────────────────────────────────────────────────────────────


def encode_f2llm(chunks, queries, model_path: str, batch: int, max_len: int, cache: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    from sentence_transformers import SentenceTransformer

    doc_file = cache / "f2llm_docs.npy"
    model = SentenceTransformer(model_path, device="cpu")
    model.max_seq_length = max_len
    stats = {}
    if doc_file.exists():
        docs = np.load(doc_file)
    else:
        t0 = time.monotonic()
        docs = model.encode([c.text for c in chunks], batch_size=batch, normalize_embeddings=True,
                            show_progress_bar=True, convert_to_numpy=True)
        stats["doc_encode_seconds"] = round(time.monotonic() - t0, 1)
        np.save(doc_file, docs)
    qs = model.encode([common.CODE_QUERY_PREFIX + q for q in queries], batch_size=batch,
                      normalize_embeddings=True, convert_to_numpy=True)
    return docs.astype(np.float32), qs.astype(np.float32), stats


def int8_roundtrip(v: np.ndarray) -> np.ndarray:
    """`vec_to_int8_blob` and back (inkentry-core embeddings)."""
    return np.clip(np.round(v * 127.0), -127, 127) / 127.0


def dense_rank(doc_mat: np.ndarray, q: np.ndarray, chunks, pool: int) -> list[tuple]:
    sims = doc_mat @ q
    top = np.argpartition(-sims, min(pool, len(sims) - 1))[:pool]
    top = top[np.argsort(-sims[top])]
    return [(chunks[i], float(sims[i])) for i in top]


# ── multi vector ─────────────────────────────────────────────────────────────


class TokenStore:
    """All documents' token vectors as one flat matrix plus offsets."""

    def __init__(self, per_doc: list[torch.Tensor]):
        self.lengths = torch.tensor([len(d) for d in per_doc], dtype=torch.long)
        self.flat = torch.cat(per_doc).float().contiguous()
        self.doc_of = torch.repeat_interleave(torch.arange(len(per_doc)), self.lengths)

    @property
    def n_tokens(self) -> int:
        return int(self.flat.shape[0])

    def with_vectors(self, flat: torch.Tensor) -> "TokenStore":
        s = TokenStore.__new__(TokenStore)
        s.lengths, s.doc_of, s.flat = self.lengths, self.doc_of, flat.float().contiguous()
        return s

    def maxsim_all(self, queries: torch.Tensor, group_tokens: int = 150_000, q_batch: int = 32) -> torch.Tensor:
        """Exhaustive MaxSim, (n_queries, n_docs).

        `queries` is (n_queries, Lq, dim), shorter queries padded with zero
        vectors: a zero query token scores 0 against every document, so padding
        shifts no ranking. Documents are walked in groups of whole documents so
        each group's max is a contiguous segment reduction.
        """
        nq, lq, dim = queries.shape
        n_docs = len(self.lengths)
        out = torch.empty(nq, n_docs)
        offsets = torch.cat([torch.zeros(1, dtype=torch.long), self.lengths.cumsum(0)])
        d0 = 0
        while d0 < n_docs:
            d1 = int(torch.searchsorted(offsets, offsets[d0] + group_tokens, right=True)) - 1
            d1 = max(d1, d0 + 1)
            d1 = min(d1, n_docs)
            block = self.flat[offsets[d0]:offsets[d1]]
            lens = self.lengths[d0:d1]
            for qs in range(0, nq, q_batch):
                qb = queries[qs:qs + q_batch]
                sims = block @ qb.reshape(-1, dim).T
                mx = torch.segment_reduce(sims, "max", lengths=lens, axis=0)
                out[qs:qs + q_batch, d0:d1] = mx.reshape(d1 - d0, qb.shape[0], lq).sum(-1).T
            d0 = d1
        return out


def residual_2bit(store: TokenStore, n_centroids: int, sample: int, iters: int, seed: int) -> tuple[torch.Tensor, dict]:
    """ColBERTv2/PLAID-style compression, decompressed again for exact scoring.

    Centroids by k-means on a token sample; each token stored as its nearest
    centroid's id plus its residual quantised to 2 bits per dimension against
    cutoffs at the residual distribution's quartiles, reconstructed at the
    bucket medians. Bytes per token: ceil(log2 K)/8 for the id, dim/4 for codes.
    """
    g = torch.Generator().manual_seed(seed)
    x = store.flat
    pick = torch.randperm(x.shape[0], generator=g)[: min(sample, x.shape[0])]
    cent = x[pick[:n_centroids]].clone()
    xs = x[pick]
    for _ in range(iters):
        assign = torch.cat([(xs[i:i + 65536] @ cent.T).argmax(1) for i in range(0, len(xs), 65536)])
        sums = torch.zeros_like(cent).index_add_(0, assign, xs)
        counts = torch.bincount(assign, minlength=n_centroids).float().unsqueeze(1)
        nonempty = counts.squeeze(1) > 0
        cent[nonempty] = sums[nonempty] / counts[nonempty]
        cent = torch.nn.functional.normalize(cent, dim=1)
    assign = torch.cat([(x[i:i + 65536] @ cent.T).argmax(1) for i in range(0, len(x), 65536)])
    resid = x - cent[assign]
    sample_r = resid[pick].flatten()
    cut = torch.quantile(sample_r[torch.randperm(len(sample_r), generator=g)[:2_000_000]],
                         torch.tensor([0.25, 0.5, 0.75]))
    mids = torch.quantile(sample_r[torch.randperm(len(sample_r), generator=g)[:2_000_000]],
                          torch.tensor([0.125, 0.375, 0.625, 0.875]))
    codes = torch.bucketize(resid, cut)
    recon = cent[assign] + mids[codes]
    bytes_per_token = math.ceil(math.log2(n_centroids)) / 8 + x.shape[1] * 2 / 8
    return recon, {"n_centroids": n_centroids, "bytes_per_token": bytes_per_token,
                   "centroid_table_bytes": n_centroids * x.shape[1] * 2}


def encode_lateon(chunks, queries, model_path: str, batch: int, doc_len: int, cache: Path):
    from pylate import models

    model = models.ColBERT(model_path, device="cpu", document_length=doc_len)
    doc_file = cache / f"lateon_docs_len{doc_len}.pt"
    stats = {}
    if doc_file.exists():
        docs = torch.load(doc_file)
    else:
        t0 = time.monotonic()
        docs = model.encode([c.text for c in chunks], batch_size=batch, is_query=False,
                            show_progress_bar=True, convert_to_tensor=False)
        docs = [torch.as_tensor(d, dtype=torch.float16) for d in docs]
        stats["doc_encode_seconds"] = round(time.monotonic() - t0, 1)
        torch.save(docs, doc_file)
    qs = model.encode(queries, batch_size=batch, is_query=True, convert_to_tensor=False)
    qs = [torch.as_tensor(q, dtype=torch.float32) for q in qs]
    return model, docs, qs, stats


# ── evaluation ───────────────────────────────────────────────────────────────


def evaluate(evalset, query_texts, ranked_dense: dict[str, list[tuple]], fts) -> dict:
    dense_only = {qid: common.as_results(lst) for qid, lst in ranked_dense.items()}
    fused = {qid: common.fuse(query_texts[qid], lst, fts[qid]) for qid, lst in ranked_dense.items()}
    return {"dense": common.score_run(evalset, dense_only), "fused": common.score_run(evalset, fused)}


def summary_row(label: str, bytes_per_chunk: float, n_chunks: int, res: dict) -> dict:
    d, f = res["dense"]["metrics"]["all"], res["fused"]["metrics"]["all"]
    return {
        "variant": label,
        "bytes_per_chunk": round(bytes_per_chunk, 1),
        "index_mb": round(bytes_per_chunk * n_chunks / 1e6, 1),
        "dense_r10": d["recall_at_10"], "dense_mrr10": d["mrr_at_10"],
        "fused_r10": f["recall_at_10"], "fused_mrr10": f["mrr_at_10"], "fused_r1": f["recall_at_1"],
        "fused_by_style_r10": {s: res["fused"]["metrics"]["by_style"][s]["recall_at_10"] for s in codeknown.STYLES},
    }


def print_table(rows: list[dict], baseline_bytes: float) -> None:
    hdr = f"{'variant':44} {'B/chunk':>8} {'x F2LLM':>7} {'idx MB':>7} | {'dense R@10':>10} {'MRR':>6} | {'fused R@10':>10} {'MRR':>6}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['variant']:44} {r['bytes_per_chunk']:8.0f} {r['bytes_per_chunk'] / baseline_bytes:7.2f} "
              f"{r['index_mb']:7.1f} | {r['dense_r10'] if r['dense_r10'] is not None else '-':>10} "
              f"{r['dense_mrr10'] if r['dense_mrr10'] is not None else '-':>6} | {r['fused_r10']:>10} {r['fused_mrr10']:>6}")


def pool_hierarchical(docs: list[torch.Tensor], pool_factor: int, protected: int = 1) -> list[torch.Tensor]:
    """PyLate's training-free token pooling (ColBERT.pool_embeddings_hierarchical):
    Ward clustering on cosine distance into len/pool_factor clusters, each
    replaced by its mean, the first `protected` tokens kept as they are.

    Reimplemented for one fix: near-identical tokens give a cosine a hair above
    1 in fp32, so `1 - cos` goes slightly negative and scipy rejects the
    linkage (it crashed on the full Lago set). Distances are clamped at 0.
    """
    from scipy.cluster import hierarchy

    out = []
    for d in docs:
        keep, rest = d[:protected], d[protected:]
        n = len(rest)
        k = max(n // pool_factor, 1)
        if k >= n:
            out.append(d)
            continue
        dist = np.clip(1.0 - (rest @ rest.T).numpy(), 0.0, None)
        labels = hierarchy.fcluster(hierarchy.linkage(dist[np.triu_indices(n, k=1)], method="ward"),
                                    t=k, criterion="maxclust") - 1
        lab = torch.from_numpy(labels.astype(np.int64))
        m = int(lab.max()) + 1
        sums = torch.zeros(m, rest.shape[1]).index_add_(0, lab, rest)
        counts = torch.zeros(m).index_add_(0, lab, torch.ones(n))
        mask = counts > 0  # fcluster may return fewer clusters than asked
        pooled = sums[mask] / counts[mask].unsqueeze(1)  # means, not renormalised (as PyLate)
        out.append(torch.cat([keep, pooled]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="code-knownitem-lago/v1")
    ap.add_argument("--corpus", type=Path, help="corpus dir (default: codeknown's for the set)")
    ap.add_argument("--f2llm", default=F2LLM)
    ap.add_argument("--lateon", default=LATEON)
    ap.add_argument("--pool-factors", default="1,2,3,4")
    ap.add_argument("--mrl-dims", default="448,224", help="F2LLM Matryoshka truncations to score")
    ap.add_argument("--doc-length", type=int, default=1024, help="LateOn document token cap (chunks are <=512 est. tokens)")
    ap.add_argument("--f2llm-max-len", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--centroids", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-chunks", type=int, default=0, help="smoke runs only: keep the first N chunks plus every target's chunks")
    ap.add_argument("--skip-f2llm", action="store_true")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    evalset = codeknown.load_set(args.set)
    corpus = args.corpus or common.default_corpus(args.set)
    chunks = common.chunk_rows(corpus)
    if args.limit_chunks:
        tgt = evalset["targets"]
        def is_target(c):
            return any(c.path == t["path"] and c.start <= t["end_line"] and c.end >= t["start_line"] for t in tgt)
        chunks = [c for i, c in enumerate(chunks) if i < args.limit_chunks or is_target(c)]
    n = len(chunks)
    digest = chunks_digest(chunks)
    cache = cache_root() / f"{args.set.replace('/', '-')}-{digest}"
    cache.mkdir(parents=True, exist_ok=True)
    print(f"==> {n} embedded-scope chunks from {corpus} (digest {digest})", file=sys.stderr)

    qids = [codeknown.query_id(q) for q in evalset["queries"]]
    qtext = {codeknown.query_id(q): q["query"] for q in evalset["queries"]}
    ck_cache = Path(os.environ.get("INKENTRY_BENCH_CACHE", Path.home() / ".cache" / "inkentry-bench" / "codeknown"))
    fts = common.fts_lists(evalset, corpus, ck_cache, cache / "fts.json")

    rows, details = [], {}
    text_only = common.score_run(evalset, {qid: fts[qid][: codeknown.TOP_K] for qid in qids})
    tm = text_only["metrics"]["all"]
    rows.append({"variant": "full-text only (product --only-text)", "bytes_per_chunk": 0.0, "index_mb": 0.0,
                 "dense_r10": None, "dense_mrr10": None, "fused_r10": tm["recall_at_10"],
                 "fused_mrr10": tm["mrr_at_10"], "fused_r1": tm["recall_at_1"],
                 "fused_by_style_r10": {s: text_only["metrics"]["by_style"][s]["recall_at_10"] for s in codeknown.STYLES}})
    details["full-text"] = text_only

    timing = {}
    baseline_bytes = 896.0
    if not args.skip_f2llm:
        print("==> F2LLM-v2-330M", file=sys.stderr)
        docs, qs, st = encode_f2llm(chunks, [qtext[q] for q in qids], args.f2llm, args.batch, args.f2llm_max_len, cache)
        timing["f2llm"] = st
        dims = [896] + [int(d) for d in args.mrl_dims.split(",") if d]
        for dim in dims:
            d = docs[:, :dim]
            d = d / np.linalg.norm(d, axis=1, keepdims=True)
            d = int8_roundtrip(d)
            q = qs[:, :dim] / np.linalg.norm(qs[:, :dim], axis=1, keepdims=True)
            ranked = {qid: dense_rank(d, q[i], chunks, common.HYBRID_POOL) for i, qid in enumerate(qids)}
            res = evaluate(evalset, qtext, ranked, fts)
            label = f"F2LLM-v2-330M int8 {dim}d" + (" (product today)" if dim == 896 else " (MRL)")
            rows.append(summary_row(label, dim, n, res))
            details[label] = res

    print("==> LateOn-Code-edge", file=sys.stderr)
    model, ldocs, lqs, st = encode_lateon(chunks, [qtext[q] for q in qids], args.lateon, args.batch, args.doc_length, cache)
    timing["lateon"] = st
    raw_tokens = [len(d) for d in ldocs]
    lq = max(len(q) for q in lqs)
    qpad = torch.zeros(len(lqs), lq, lqs[0].shape[1])
    for i, q in enumerate(lqs):
        qpad[i, : len(q)] = q
    for pf in [int(x) for x in args.pool_factors.split(",")]:
        per_doc = [d.float() for d in ldocs]
        if pf > 1:
            t0 = time.monotonic()
            per_doc = pool_hierarchical(per_doc, pf, protected=1)
            timing[f"lateon_pool{pf}_seconds"] = round(time.monotonic() - t0, 1)
        store = TokenStore(per_doc)
        tok_per_chunk = store.n_tokens / n
        dim = store.flat.shape[1]
        variants = [("fp16", store.flat, 2.0 * dim), ("int8", torch.from_numpy(int8_roundtrip(store.flat.numpy())).float(), 1.0 * dim)]
        recon, info = residual_2bit(store, args.centroids, 400_000, 10, args.seed)
        variants.append((f"2-bit residual, {args.centroids} centroids", recon, info["bytes_per_token"]))
        for vname, mat, bpt in variants:
            t0 = time.monotonic()
            scores = store.with_vectors(mat).maxsim_all(qpad)
            timing[f"maxsim_pool{pf}_{vname.split(',')[0]}_seconds"] = round(time.monotonic() - t0, 1)
            top = torch.topk(scores, min(common.HYBRID_POOL, n), dim=1)
            ranked = {qid: [(chunks[j], float(v)) for j, v in zip(top.indices[i].tolist(), top.values[i].tolist())]
                      for i, qid in enumerate(qids)}
            res = evaluate(evalset, qtext, ranked, fts)
            keep = "all tokens" if pf == 1 else f"keep 1/{pf}"
            label = f"LateOn-edge {keep}, {vname}"
            row = summary_row(label, bpt * tok_per_chunk, n, res)
            row["tokens_per_chunk"] = round(tok_per_chunk, 1)
            rows.append(row)
            details[label] = res
            print(f"    {label}: {tok_per_chunk:.0f} tok/chunk, fused R@10 {row['fused_r10']}", file=sys.stderr)

    print()
    print_table(rows, baseline_bytes)
    result = {
        "benchmark": "lateon-vs-f2llm",
        "set": args.set,
        "condition": "offline-python",
        "model": {"single": args.f2llm, "multi": args.lateon},
        "model_source": "huggingface",
        "api_base_url": None,
        "inkentry_version": codeknown.inkentry_version(codeknown.harness_env("text", ck_cache)),
        "binary_sha256": codeknown.binary_sha256(),
        "seed": args.seed,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "corpus": str(corpus),
        "corpus_commit": evalset["manifest"]["corpus"]["commit"],
        "n_chunks": n,
        "chunks_digest": digest,
        "limit_chunks": args.limit_chunks,
        "lateon_raw_tokens_per_chunk": round(sum(raw_tokens) / n, 1),
        "doc_length": args.doc_length,
        "machine": {"platform": platform.platform(), "torch_threads": torch.get_num_threads()},
        "timing": timing,
        "rows": rows,
        "per_query": {k: {"dense": v.get("dense", v).get("per_query"), "fused": v.get("fused", {}).get("per_query")}
                      for k, v in details.items()},
    }
    out = args.out or Path(__file__).resolve().parents[1] / "results" / (
        f"lateon-{args.set.replace('/', '-')}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(f"\nwrote {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
