#!/usr/bin/env python3
"""Paired comparison of two semblebench result files.

Usage: compare.py BASELINE.json CANDIDATE.json [--language LANG ...]

Prints NDCG@10 per language and overall for both runs, with the candidate's
change and a 95% paired-bootstrap interval over the queries the two runs share.
Languages and the overall row are means over repositories, as semble reports
them; the intervals resample queries, which carry equal weight because every
repository has the same number of queries.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def load(path: Path) -> dict[tuple[str, str], dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {(q["repo"], q["query"]): q for r in data["repos"] for q in r["per_query"]}


def interval(deltas: list[float], n: int = 5000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    k = len(deltas)
    means = sorted(sum(rng.choice(deltas) for _ in range(k)) / k for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def repo_mean(rows: list[dict]) -> float:
    by_repo: dict[str, list[float]] = {}
    for q in rows:
        by_repo.setdefault(q["repo"], []).append(q["ndcg10"])
    return sum(sum(v) / len(v) for v in by_repo.values()) / len(by_repo)


def row(label: str, keys: list, a: dict, b: dict) -> str:
    ra, rb = [a[k] for k in keys], [b[k] for k in keys]
    deltas = [y["ndcg10"] - x["ndcg10"] for x, y in zip(ra, rb)]
    lo, hi = interval(deltas)
    ma, mb = repo_mean(ra), repo_mean(rb)
    return f"| {label} | {len(keys)} | {ma:.3f} | {mb:.3f} | {mb - ma:+.3f} [{lo:+.3f}, {hi:+.3f}] |"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("baseline", type=Path)
    ap.add_argument("candidate", type=Path)
    ap.add_argument("--language", action="append", default=[])
    args = ap.parse_args()

    a, b = load(args.baseline), load(args.candidate)
    shared = [k for k in a if k in b and (not args.language or a[k]["language"] in args.language)]
    if not shared:
        raise SystemExit("the two runs share no queries")
    langs = sorted({a[k]["language"] for k in shared})

    print(f"| language | queries | {args.baseline.stem} | {args.candidate.stem} | Δ NDCG@10 [95% CI] |")
    print("|---|---|---|---|---|")
    for lang in langs:
        print(row(lang, [k for k in shared if a[k]["language"] == lang], a, b))
    print(row("**overall**", shared, a, b))


if __name__ == "__main__":
    main()
