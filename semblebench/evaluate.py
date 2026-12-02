#!/usr/bin/env python3
"""Run inkentry over the semble code-search benchmark.

The benchmark (github.com/MinishLab/semble, `benchmarks/`) pins 63 repositories
across 19 languages, each with about 20 natural-language queries labelled with
the files that answer them. This harness indexes each repository's benchmark
root with the inkentry under test, runs every query through `inkentry search`,
and scores the ranked results the way semble's own runner scores semble:

- a result covers a target when its path matches the target's path (semble's
  suffix match), or its line span overlaps the target's span when the target
  has one;
- a query's NDCG@10 counts each relevant target (primary and secondary) once,
  at the rank of the first top-10 result that covers it;
- a language's score is the mean over its repositories, and the overall score
  the mean over all repositories.

The scoring is reimplemented here from semble's `benchmarks/metrics.py` and
`benchmarks/data.py` (MIT) so the harness needs no semble install. Nothing from
the benchmark is copied into this repository: run.sh checks semble out at a
pinned commit, and this script reads `repos.json` and `annotations/` from it.

Usage (run.sh wraps this):
  evaluate.py --semble-dir DIR [--cache-dir DIR] [--out FILE]
              [--repo NAME ...] [--language LANG ...] [--reuse-index]
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "codeknown"))
import evaluate as ck  # noqa: E402  (shared inkentry invocation and index helpers)

TOP_K = ck.TOP_K
MODE = "hybrid"
DEFAULT_CACHE = Path.home() / ".cache" / "inkentry-bench" / "semble"


# ── benchmark data ───────────────────────────────────────────────────────────


def load_benchmark(semble_dir: Path) -> tuple[list[dict], dict[str, list[dict]]]:
    bench = semble_dir / "benchmarks"
    repos = json.loads((bench / "repos.json").read_text(encoding="utf-8"))
    tasks: dict[str, list[dict]] = {}
    for spec in repos:
        path = bench / "annotations" / f"{spec['name']}.json"
        if not path.exists():
            continue
        for item in json.loads(path.read_text(encoding="utf-8")):
            repo = item.get("repo", spec["name"])
            tasks.setdefault(repo, []).append({
                "query": item["query"],
                "category": item.get("category") or infer_category(item["query"]),
                "targets": [parse_target(t) for t in item.get("relevant", []) + item.get("secondary", [])],
            })
    return repos, tasks


def infer_category(query: str) -> str:
    """semble's fallback for annotations without a category."""
    if " " not in query.strip():
        return "symbol"
    if query.lower().startswith("how "):
        return "architecture"
    return "semantic"


def parse_target(raw: str | dict) -> dict:
    if isinstance(raw, str):
        return {"path": raw, "start": None, "end": None}
    start, end = raw.get("start_line"), raw.get("end_line")
    return {"path": str(raw["path"]),
            "start": int(start) if start is not None else None,
            "end": int(end) if end is not None else None}


# ── scoring (semble's rules) ─────────────────────────────────────────────────


def path_matches(file_path: str, target_path: str) -> bool:
    a, b = file_path.replace("\\", "/"), target_path.replace("\\", "/")
    return a == b or a.endswith(f"/{b}") or b.endswith(f"/{a}")


def covers(hit: dict, target: dict) -> bool:
    if not path_matches(hit["path"], target["path"]):
        return False
    if target["start"] is None or target["end"] is None:
        return True
    return not (hit["end"] < target["start"] or hit["start"] > target["end"])


def target_rank(hits: list[dict], target: dict) -> int | None:
    for i, hit in enumerate(hits[:TOP_K], 1):
        if covers(hit, target):
            return i
    return None


def ndcg_at_k(ranks: list[int], n_relevant: int, k: int = TOP_K) -> float:
    if n_relevant == 0:
        return 0.0
    rel = [0] * k
    for r in ranks:
        if 1 <= r <= k:
            rel[r - 1] = 1
    dcg = sum(x / math.log2(i + 2) for i, x in enumerate(rel))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, n_relevant)))
    return dcg / ideal if ideal > 0 else 0.0


# ── corpus ───────────────────────────────────────────────────────────────────


def materialize(spec: dict, cache: Path) -> Path:
    """The repo's benchmark root at its pinned revision, as plain files.

    Archived rather than checked out, so the corpus has no .git above it and
    inkentry treats the benchmark root itself as the project.
    """
    root = spec.get("benchmark_root") or ""
    corpus = cache / "corpora" / f"{spec['name']}-{spec['revision'][:12]}"
    marker = corpus / ".materialized"
    if marker.exists():
        return corpus
    bare = cache / "git" / f"{spec['name']}.git"
    if not bare.exists():
        bare.parent.mkdir(parents=True, exist_ok=True)
        ck.git(["init", "--bare", "-q", str(bare)], check=True)
    gargs = ["--git-dir", str(bare)]
    if not ck.has_commit(gargs, spec["revision"]):
        print(f"==> fetching {spec['name']} @ {spec['revision'][:12]}", file=sys.stderr)
        r = ck.git([*gargs, "fetch", "-q", "--depth", "1", spec["url"], spec["revision"]])
        if r.returncode != 0:
            raise SystemExit(f"fetch failed for {spec['name']}: {r.stderr.strip()[:400]}")
    corpus.mkdir(parents=True, exist_ok=True)
    tree = f"{spec['revision']}:{root}" if root else spec["revision"]
    ga = subprocess.Popen(["git", *gargs, "archive", "--format=tar", tree], stdout=subprocess.PIPE)
    tar = subprocess.run(["tar", "-xf", "-", "-C", str(corpus)], stdin=ga.stdout)
    ga.wait()
    if ga.returncode != 0 or tar.returncode != 0:
        raise SystemExit(f"archive failed for {spec['name']} ({tree})")
    marker.write_text(spec["revision"] + "\n", encoding="utf-8")
    return corpus


# ── run ──────────────────────────────────────────────────────────────────────


def index_repo(corpus: Path, cache: Path, timeout: float) -> tuple[float, dict | None, str | None]:
    """Fresh index of one corpus: (wall seconds, status, failure reason)."""
    t0 = time.monotonic()
    try:
        ck.build_index(corpus, MODE, cache, timeout)
    except SystemExit as e:
        # A language inkentry does not chunk leaves an empty index; record it
        # and score its queries as misses rather than abandoning the run.
        return time.monotonic() - t0, None, str(e)
    wall = time.monotonic() - t0
    env, cfg = ck.harness_env(MODE, cache), ck.config_file(cache)
    return wall, ck.status(corpus, cfg, env), None


def evaluate_repo(spec: dict, tasks: list[dict], cache: Path, reuse: bool, timeout: float) -> dict:
    corpus = materialize(spec, cache)
    root = (spec.get("benchmark_root") or "").strip("/")
    failure = None
    if reuse and (corpus / ".inkentry").exists():
        wall, st = None, ck.status(corpus, ck.config_file(cache), ck.harness_env(MODE, cache))
    else:
        wall, st, failure = index_repo(corpus, cache, timeout)
    env, cfg = ck.harness_env(MODE, cache), ck.config_file(cache)

    per_query = []
    for t in tasks:
        if failure:
            hits, q_wall = [], 0.0
        else:
            items, q_wall = ck.run_search(t["query"], MODE, corpus, cfg, env)
            hits = ck.ranked_hits(items)
            # inkentry reports paths relative to the benchmark root; the
            # annotations are relative to the repository root.
            for h in hits:
                h["path"] = f"{root}/{h['path']}" if root else h["path"]
        ranks = [r for tg in t["targets"] if (r := target_rank(hits, tg)) is not None]
        per_query.append({
            "repo": spec["name"], "language": spec["language"], "category": t["category"],
            "query": t["query"], "n_relevant": len(t["targets"]), "ranks": sorted(ranks),
            "ndcg10": round(ndcg_at_k(ranks, len(t["targets"])), 4),
            "top": [f"{h['path']}:{h['start']}-{h['end']}" for h in hits[:TOP_K]],
            "wall_ms": round(q_wall * 1000, 1),
        })

    n = len(per_query)
    return {
        "repo": spec["name"], "language": spec["language"], "revision": spec["revision"],
        "benchmark_root": spec.get("benchmark_root"),
        "ndcg10": round(sum(q["ndcg10"] for q in per_query) / n, 4) if n else 0.0,
        "queries": n,
        "index_wall_seconds": round(wall, 1) if wall is not None else None,
        "index_failure": failure,
        "files": (st or {}).get("file_count"),
        "chunks": (st or {}).get("total_chunks"),
        "per_query": per_query,
    }


def summarize(repos: list[dict]) -> dict:
    def mean(xs):
        xs = list(xs)
        return round(sum(xs) / len(xs), 4) if xs else None

    langs: dict[str, list[dict]] = {}
    for r in repos:
        langs.setdefault(r["language"], []).append(r)
    cats: dict[str, list[float]] = {}
    for r in repos:
        for q in r["per_query"]:
            cats.setdefault(q["category"], []).append(q["ndcg10"])
    return {
        "ndcg10": mean(r["ndcg10"] for r in repos),
        "repos": len(repos),
        "queries": sum(r["queries"] for r in repos),
        "by_language": {k: {"ndcg10": mean(r["ndcg10"] for r in v), "repos": len(v)}
                        for k, v in sorted(langs.items())},
        "by_category": {k: {"ndcg10": mean(v), "queries": len(v)} for k, v in sorted(cats.items())},
        "index_failures": [r["repo"] for r in repos if r["index_failure"]],
    }


def semble_commit(semble_dir: Path) -> str:
    r = ck.git(["-C", str(semble_dir), "rev-parse", "HEAD"])
    return r.stdout.strip() if r.returncode == 0 else "unknown"


def write(out: Path, header: dict, repos: list[dict]) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    body = {**header, "summary": summarize(repos), "repos": sorted(repos, key=lambda r: r["repo"])}
    out.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--semble-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repo", action="append", default=[])
    ap.add_argument("--language", action="append", default=[])
    ap.add_argument("--reuse-index", action="store_true")
    ap.add_argument("--index-timeout", type=float, default=3600)
    args = ap.parse_args()

    specs, tasks = load_benchmark(args.semble_dir)
    selected = [s for s in specs
                if s["name"] in tasks
                and (not args.repo or s["name"] in args.repo)
                and (not args.language or s["language"] in args.language)]
    if not selected:
        raise SystemExit("no benchmark repositories matched the filters")

    env = ck.harness_env(MODE, args.cache_dir)
    header = {
        "benchmark": "semble-code-search",
        "condition": MODE,
        "semble_commit": semble_commit(args.semble_dir),
        "inkentry_version": ck.inkentry_version(env),
        "inkentry_binary_sha256": ck.binary_sha256(),
        "top_k": TOP_K,
        "scoring": "semble benchmarks/metrics.py: NDCG@10 over primary+secondary targets, "
                   "first covering result per target; language = mean over repos, overall = mean over repos",
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "filters": {"repo": args.repo, "language": args.language},
    }

    done: dict[str, dict] = {}
    if args.out.exists():
        prev = json.loads(args.out.read_text(encoding="utf-8"))
        if prev.get("inkentry_binary_sha256") == header["inkentry_binary_sha256"]:
            done = {r["repo"]: r for r in prev.get("repos", [])}
            if done:
                print(f"==> resuming: {len(done)} repo(s) already scored by this binary", file=sys.stderr)

    print(f"{'repo':<22} {'language':<12} {'files':>6} {'chunks':>7} {'index':>8} {'NDCG@10':>8}", file=sys.stderr)
    for spec in selected:
        if spec["name"] in done:
            continue
        r = evaluate_repo(spec, tasks[spec["name"]], args.cache_dir, args.reuse_index, args.index_timeout)
        done[spec["name"]] = r
        idx = f"{r['index_wall_seconds']:.0f}s" if r["index_wall_seconds"] is not None else "reused"
        note = f"  ({r['index_failure']})" if r["index_failure"] else ""
        print(f"{r['repo']:<22} {r['language']:<12} {r['files'] or 0:>6} {r['chunks'] or 0:>7} "
              f"{idx:>8} {r['ndcg10']:>8.3f}{note}", file=sys.stderr)
        write(args.out, header, list(done.values()))

    s = summarize(list(done.values()))
    print(f"\noverall NDCG@10 {s['ndcg10']:.3f} over {s['repos']} repos, {s['queries']} queries", file=sys.stderr)
    for lang, v in s["by_language"].items():
        print(f"  {lang:<12} {v['ndcg10']:.3f}  ({v['repos']} repos)", file=sys.stderr)
    print(f"\nResults written to: {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
