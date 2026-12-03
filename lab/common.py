"""Shared plumbing for offline embedding experiments (lateon/, posttrain/).

These experiments score a model outside the product: they read the chunks an
inkentry index already holds, embed them in Python, and rank them against a
codeknown eval set. Three things have to match the product exactly, or the
numbers compare a different system:

- the chunks and the text each one is embedded as (`chunk_rows`, a port of
  `reconstruct_embedding_text` in inkentry-cli's `index/parse_phase.rs`),
  restricted to the chunks the product embeds at all (`text_only = 0`);
- the query prefix (`CODE_QUERY_PREFIX`, from CLAUDE.md "Embedding input format");
- the fusion of the vector list with full-text (`fuse`, a port of
  `Database::search_hybrid` in inkentry-core's `storage/search.rs`).

The hit rule and the metrics are not copied: they are imported from
codeknown/evaluate.py, so a result here is scored by the same code as a real
`codeknown/run.sh` run.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "codeknown"))

import evaluate as codeknown  # noqa: E402  (codeknown/evaluate.py)

CODE_QUERY_PREFIX = "Instruct: Given a code search query, retrieve the relevant code snippets\nQuery: "

# storage/search.rs
HYBRID_POOL = 250
DENSE_WEIGHT = 0.6
DENSE_WEIGHT_FOR_IDENTIFIER_QUERY = 0.4


@dataclass
class Chunk:
    id: int
    path: str
    start: int
    end: int
    name: str | None
    text: str  # exactly what the product embeds


def index_db(corpus: Path) -> Path:
    db = corpus / ".inkentry" / "index.db"
    if not db.exists():
        raise SystemExit(f"no index at {db}: run codeknown/run.sh for this set first (--mode text is enough)")
    return db


def embedding_text(name: str | None, metadata: str | None, summary: str | None, content: str) -> str:
    """Port of `reconstruct_embedding_text` (inkentry-cli index/parse_phase.rs)."""
    title = name if name is not None else "none"
    doc = None
    if metadata:
        try:
            m = json.loads(metadata)
            d = m.get("docstring") if isinstance(m, dict) else None
            doc = d if isinstance(d, str) else None
        except json.JSONDecodeError:
            pass
    body = f"{doc}\n{content}" if doc is not None else content
    if summary is not None:
        return f"title: {title} | summary: {summary} | text: {body}"
    return f"title: {title} | text: {body}"


def chunk_rows(corpus: Path, embedded_only: bool = True) -> list[Chunk]:
    """Chunks of the index at `corpus`, ordered by id.

    `embedded_only` keeps the chunks the product gives a vector (ADR-104's
    `text_only = 0`); the rest are full-text only in the product and are left
    to the full-text list here too.
    """
    con = sqlite3.connect(f"file:{index_db(corpus)}?mode=ro", uri=True)
    cols = {r[1] for r in con.execute("PRAGMA table_info(chunks)")}
    where = "WHERE c.text_only = 0" if embedded_only and "text_only" in cols else ""
    if embedded_only and "text_only" not in cols:
        raise SystemExit("index has no chunks.text_only column: built by an older binary, rebuild it")
    rows = con.execute(
        f"""SELECT c.id, f.path, c.start_line, c.end_line, c.name, c.metadata, c.summary, c.content
            FROM chunks c JOIN files f ON f.id = c.file_id {where} ORDER BY c.id"""
    ).fetchall()
    con.close()
    return [Chunk(r[0], r[1], int(r[2]), int(r[3]), r[4], embedding_text(r[4], r[5], r[6], r[7])) for r in rows]


def names_identifier(query: str) -> bool:
    """Port of `search::lexical::names_identifier` (inkentry-core)."""
    def lower_or_digit(c: str) -> bool:
        return (c.isascii() and c.islower()) or (c.isascii() and c.isdigit())

    def word(c: str) -> bool:
        return c.isalnum() or c == "_"

    def is_method_call(chars: list[str]) -> bool:
        for i, c in enumerate(chars):
            if c != "." or i == 0 or not word(chars[i - 1]):
                continue
            rest = chars[i + 1:]
            end = next((j for j, ch in enumerate(rest) if not word(ch)), None)
            if end is not None and end > 0 and rest[end] == "(":
                return True
        return False

    for token in query.split():
        token = token.strip("`'\"(),")
        chars = list(token)
        if "::" in token:
            return True
        if any(lower_or_digit(a) and b == "_" and lower_or_digit(c) for a, b, c in zip(chars, chars[1:], chars[2:])):
            return True
        if any(a.isascii() and a.islower() and b.isascii() and b.isupper() for a, b in zip(chars, chars[1:])):
            return True
        if is_method_call(chars):
            return True
    return False


# ── full-text list, from the binary ──────────────────────────────────────────


def fts_lists(evalset: dict, corpus: Path, cache: Path, out: Path) -> dict[str, list[dict]]:
    """Each query's full-text candidates, as the product ranks them.

    Run through the real binary (`search --only-text`, offline), deep enough to
    cover the product's fusion pool. Cached in `out`, keyed by query id; the
    cache records the binary's sha256 and is refused if the binary changed.
    """
    sha = codeknown.binary_sha256()
    if out.exists():
        data = json.loads(out.read_text())
        if data.get("binary_sha256") == sha and data.get("pool") == HYBRID_POOL:
            return data["lists"]
        print(f"==> {out} was built by another binary or pool; rebuilding", file=sys.stderr)
    env = codeknown.harness_env("text", cache)
    cfg = codeknown.config_file(cache)
    lists: dict[str, list[dict]] = {}
    for i, q in enumerate(evalset["queries"]):
        cmd = [codeknown.inkentry_bin(), "--config", str(cfg), "search", "--only-code", "--only-text",
               "--no-stale-check", "--format", "json", "-l", str(HYBRID_POOL), "-q", "--", q["query"]]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=corpus, env=env, timeout=300)
        if r.returncode != 0:
            raise SystemExit(f"search exited {r.returncode} for {q['query']!r}: {r.stderr.strip()[:400]}")
        items = json.loads(r.stdout) if r.stdout.strip() else []
        hits = []
        for item in items:
            if item.get("fused_rank") is None:
                continue
            p = codeknown.result_payload(item)
            hits.append({"path": p.get("file_path"), "start": p.get("start_line"), "end": p.get("end_line"),
                         "score": item.get("fused_score")})
        lists[codeknown.query_id(q)] = hits
        if (i + 1) % 50 == 0:
            print(f"    full-text {i + 1}/{len(evalset['queries'])}", file=sys.stderr)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"binary_sha256": sha, "pool": HYBRID_POOL, "lists": lists}))
    return lists


# ── fusion and scoring ───────────────────────────────────────────────────────


def _key(path: str, start: int, end: int) -> tuple[str, int, int]:
    return (path, int(start), int(end))


def fuse(query: str, dense: list[tuple[Chunk, float]], fts: list[dict]) -> list[dict]:
    """Port of `Database::search_hybrid`: a weighted sum of normalised scores.

    `dense` is the vector list, best first, similarity scores (cosine for a
    single-vector model, MaxSim for a multi-vector one). Its scores are min-max
    scaled over the list. `fts` scores are the binary's full-text scores,
    divided by the best one. Text-only chunks reach only the full-text list,
    as in the product.

    Not ported: the product's tie-break on corpus position (ties are rare with
    float similarities) and the awaiting-vector stand-in score (every chunk in
    scope here has a vector).
    """
    w = DENSE_WEIGHT_FOR_IDENTIFIER_QUERY if names_identifier(query) else DENSE_WEIGHT
    dense = dense[:HYBRID_POOL]
    fts = fts[:HYBRID_POOL]
    scores: dict[tuple, float] = {}
    meta: dict[tuple, dict] = {}
    if dense:
        lo = min(s for _, s in dense)
        hi = max(s for _, s in dense)
        span = hi - lo
        for c, s in dense:
            k = _key(c.path, c.start, c.end)
            norm = (s - lo) / span if span > 0 else 1.0
            scores[k] = scores.get(k, 0.0) + w * norm
            meta[k] = {"path": c.path, "start": c.start, "end": c.end}
    best = max((h["score"] for h in fts if h.get("score") is not None), default=0.0)
    for h in fts:
        if h.get("path") is None or h.get("start") is None:
            continue
        k = _key(h["path"], h["start"], h["end"])
        text = (h["score"] / best) if best and h.get("score") is not None else 0.0
        scores[k] = scores.get(k, 0.0) + (1.0 - w) * text
        meta.setdefault(k, {"path": h["path"], "start": int(h["start"]), "end": int(h["end"])})
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    return [meta[k] for k, _ in ranked[: codeknown.TOP_K]]


def as_results(dense: list[tuple[Chunk, float]]) -> list[dict]:
    return [{"path": c.path, "start": c.start, "end": c.end} for c, _ in dense[: codeknown.TOP_K]]


def score_run(evalset: dict, ranked: dict[str, list[dict]]) -> dict:
    """codeknown's own metrics over per-query top-10 lists (keyed by query id)."""
    targets = {t["tid"]: t for t in evalset["targets"]}
    per_query = []
    for q in evalset["queries"]:
        t = targets[q["tid"]]
        res = ranked[codeknown.query_id(q)]
        per_query.append({
            "qid": codeknown.query_id(q), "tid": q["tid"], "style": q["style"], "language": t["language"],
            "rank": codeknown.hit_rank(res, t, "chunk"), "file_rank": codeknown.hit_rank(res, t, "file"),
        })
    return {"metrics": codeknown.breakdown(per_query), "per_query": per_query}


def default_corpus(set_ref: str) -> Path:
    evalset = codeknown.load_set(set_ref)
    cache = Path(os.environ.get("INKENTRY_BENCH_CACHE", Path.home() / ".cache" / "inkentry-bench" / "codeknown"))
    return codeknown.default_corpus_dir(evalset["manifest"], cache)
