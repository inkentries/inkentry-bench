"""Fast offline evaluation of an embedder checkpoint, for iterating on training.

Two measurements, both without building a GGUF or starting a server:

1. **codeknown proxy** (`--set`): the set's chunks embedded in Python from the
   index codeknown already built, ranked dense-only and fused with the
   product's full-text list (lab/common.py ports the product's fusion). The
   result is written in codeknown's own result format, so
   `codeknown/compare.py` pairs two checkpoints with its target-level
   bootstrap CI. `condition` is `proxy-dense` or `proxy-hybrid`, never
   `hybrid`: it is a proxy, and a reported number still comes from
   eval_codeknown.sh.

2. **held-out PR retrieval** (`--pairs`): for each PR of a held-out repository,
   can the model find the code the PR changed? The corpus is a snapshot of the
   repository, with the touched files' chunks replaced by the PR's own
   positives (the files as they were before the change). A PR hits at k when
   any positive is in the top k. This is the in-domain metric the training
   optimises; codeknown is the guard that it did not cost known-item lookup.

    uv run --quiet --with-requirements requirements-ml.txt python3 posttrain/eval_proxy.py \
        --model runs/f2llm-pr-v1/final --label pr-v1 \
        --set code-knownitem-lago/v1 --pairs ~/.cache/inkentry-bench/posttrain/pairs-v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab import common  # noqa: E402
from lab.common import codeknown  # noqa: E402

BASE = "codefuse-ai/F2LLM-v2-330M"


def model_key(model: str) -> str:
    """Cache key: the base model keeps lateon/run.py's key so their caches are shared."""
    if model == BASE:
        return "f2llm"
    p = Path(model)
    files = sorted(p.glob("*.safetensors")) if p.is_dir() else []
    h = hashlib.sha256(model.encode())
    for f in files:
        st = f.stat()
        h.update(f"{f.name}:{st.st_size}:{st.st_mtime_ns}".encode())
    return "m-" + h.hexdigest()[:16]


class Encoder:
    def __init__(self, model: str, max_len: int, batch: int):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(model, device=os.environ.get("EVAL_DEVICE") or None)
        self.m.max_seq_length = max_len
        self.batch = batch

    def docs(self, texts: list[str]) -> np.ndarray:
        return self.m.encode(texts, batch_size=self.batch, normalize_embeddings=True,
                             show_progress_bar=len(texts) > 500, convert_to_numpy=True).astype(np.float32)

    def queries(self, texts: list[str]) -> np.ndarray:
        return self.docs([common.CODE_QUERY_PREFIX + t for t in texts])


def int8(v: np.ndarray) -> np.ndarray:
    return np.clip(np.round(v * 127.0), -127, 127) / 127.0


def codeknown_proxy(enc: Encoder, key: str, set_ref: str, label: str, cache_root: Path, out_dir: Path) -> list[Path]:
    from lateon.run import chunks_digest  # same cache layout

    evalset = codeknown.load_set(set_ref)
    corpus = common.default_corpus(set_ref)
    chunks = common.chunk_rows(corpus)
    cache = cache_root / f"{set_ref.replace('/', '-')}-{chunks_digest(chunks)}"
    cache.mkdir(parents=True, exist_ok=True)
    doc_file = cache / f"{key}_docs.npy"
    if doc_file.exists():
        docs = np.load(doc_file)
    else:
        docs = enc.docs([c.text for c in chunks])
        np.save(doc_file, docs)
    docs = int8(docs)  # what the product stores
    ck_cache = Path(os.environ.get("INKENTRY_BENCH_CACHE", Path.home() / ".cache" / "inkentry-bench" / "codeknown"))
    fts = common.fts_lists(evalset, corpus, ck_cache, cache / "fts.json")
    qs = enc.queries([q["query"] for q in evalset["queries"]])
    dense, fused = {}, {}
    for i, q in enumerate(evalset["queries"]):
        sims = docs @ qs[i]
        top = np.argsort(-sims)[: common.HYBRID_POOL]
        lst = [(chunks[j], float(sims[j])) for j in top]
        qid = codeknown.query_id(q)
        dense[qid] = common.as_results(lst)
        fused[qid] = common.fuse(q["query"], lst, fts[qid])
    written = []
    for cond, ranked in (("proxy-dense", dense), ("proxy-hybrid", fused)):
        scored = common.score_run(evalset, ranked)
        m = scored["metrics"]["all"]
        res = {
            "benchmark": "codeknown", "evalset": evalset["manifest"]["name"],
            "evalset_version": evalset["manifest"]["version"], "condition": cond,
            "model": label, "model_source": "local checkpoint", "api_base_url": None,
            "inkentry_version": codeknown.inkentry_version(codeknown.harness_env("text", ck_cache)),
            "inkentry_bin_sha256": codeknown.binary_sha256(), "seed": None,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "corpus": {"commit": evalset["manifest"]["corpus"]["commit"], "dir": str(corpus)},
            "n_chunks": len(chunks), "recall_at_1": m["recall_at_1"], "recall_at_5": m["recall_at_5"],
            "recall_at_10": m["recall_at_10"], "mrr_at_10": m["mrr_at_10"],
            "file_recall_at_10": m["file_recall_at_10"], "metrics": scored["metrics"],
            "per_query": scored["per_query"],
        }
        p = out_dir / f"codeknown-{set_ref.replace('/', '-')}-{cond}-{label}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
        p.write_text(json.dumps(res, indent=1))
        print(f"  {set_ref} {cond:13} R@1 {m['recall_at_1']}  R@10 {m['recall_at_10']}  MRR@10 {m['mrr_at_10']}")
        written.append(p)
    return written


def heldout_pr(enc: Encoder, key: str, pairs_dir: Path, label: str, cache_root: Path, out_dir: Path) -> Path:
    examples = [json.loads(line) for line in (pairs_dir / "pairs-heldout.jsonl").read_text().splitlines() if line.strip()]
    manifest = json.loads((pairs_dir / "manifest.json").read_text())
    snaps = {r["repo"]: r["head"] for r in manifest["repos"] if r.get("split") == "heldout" and "head" in r}
    posttrain_cache = Path(manifest["args"]["cache"])
    per_pr, by_repo = [], {}
    for repo, head in snaps.items():
        snap = posttrain_cache / "snapshots" / f"{repo.replace('/', '_')}-{head[:12]}"
        chunks = common.chunk_rows(snap)
        f = cache_root / f"pr-{repo.replace('/', '_')}-{head[:12]}" / f"{key}_docs.npy"
        f.parent.mkdir(parents=True, exist_ok=True)
        if f.exists():
            docs = np.load(f)
        else:
            docs = enc.docs([c.text for c in chunks])
            np.save(f, docs)
        docs = int8(docs)
        paths = np.array([c.path for c in chunks])
        exs = [e for e in examples if e["repo"] == repo]
        qv = enc.queries([e["query"] for e in exs])
        for e, q in zip(exs, qv):
            pos = int8(enc.docs([p["text"] for p in e["positives"]]))
            keep = ~np.isin(paths, e["touched_paths"])
            sims = np.concatenate([docs[keep] @ q, pos @ q])
            is_pos = np.concatenate([np.zeros(int(keep.sum()), bool), np.ones(len(pos), bool)])
            order = np.argsort(-sims)[:100]
            ranks = [i + 1 for i, j in enumerate(order) if is_pos[j]]
            first = ranks[0] if ranks else None
            per_pr.append({"repo": repo, "commit": e["commit"], "first_rank": first,
                           "positives": len(pos), "positives_in_top10": sum(1 for r in ranks if r <= 10)})
        by_repo[repo] = len(exs)

    def summarise(rows):
        n = len(rows) or 1
        return {"n": len(rows),
                "recall_at_1": round(sum(1 for r in rows if r["first_rank"] == 1) / n, 4),
                "recall_at_10": round(sum(1 for r in rows if r["first_rank"] and r["first_rank"] <= 10) / n, 4),
                "recall_at_100": round(sum(1 for r in rows if r["first_rank"]) / n, 4),
                "mrr_at_10": round(sum(1 / r["first_rank"] for r in rows if r["first_rank"] and r["first_rank"] <= 10) / n, 4),
                "positive_coverage_at_10": round(sum(r["positives_in_top10"] for r in rows) / max(sum(r["positives"] for r in rows), 1), 4)}

    res = {"benchmark": "posttrain-heldout-pr", "condition": "proxy-dense", "model": label,
           "model_source": "local checkpoint", "api_base_url": None,
           "inkentry_version": manifest.get("inkentry_version"),
           "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seed": None,
           "pairs": str(pairs_dir), "all": summarise(per_pr),
           "by_repo": {r: summarise([p for p in per_pr if p["repo"] == r]) for r in by_repo}, "per_pr": per_pr}
    p = out_dir / f"posttrain-heldout-pr-{label}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    p.write_text(json.dumps(res, indent=1))
    a = res["all"]
    print(f"  held-out PRs   n={a['n']}  R@1 {a['recall_at_1']}  R@10 {a['recall_at_10']}  MRR@10 {a['mrr_at_10']}  "
          f"positive coverage@10 {a['positive_coverage_at_10']}")
    return p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=BASE, help="checkpoint dir or hub id (default: the product's base model)")
    ap.add_argument("--label", required=True)
    ap.add_argument("--set", action="append", default=[], help="codeknown set ref; repeatable")
    ap.add_argument("--pairs", type=Path, help="mine_pairs.py output dir, for the held-out PR metric")
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    args = ap.parse_args()
    cache_root = Path(os.environ.get("INKENTRY_BENCH_CACHE_LAB", Path.home() / ".cache" / "inkentry-bench" / "lab"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    enc = Encoder(args.model, args.max_len, args.batch)
    key = model_key(args.model)
    print(f"==> {args.label} ({args.model})")
    for s in args.set:
        codeknown_proxy(enc, key, s, args.label, cache_root, args.out_dir)
    if args.pairs:
        heldout_pr(enc, key, args.pairs, args.label, cache_root, args.out_dir)


if __name__ == "__main__":
    main()
