"""Render TABLE.md from the per-version result directories next to this file."""
import json
import os

S = os.path.dirname(os.path.abspath(__file__))
# v1.0.0's lago numbers come from its first run; its inkentry eval in that run
# failed on `search -q`, so inkentry comes from the clean re-run in v1.0.0/.
RUNS = {"v1.0.0": {"inkentry": "v1.0.0", "lago": "v1.0.0-first"}}
for v in ("v1.1.0", "v1.2.0", "v1.3.0"):
    RUNS[v] = {"inkentry": v, "lago": v}

for s in ("inkentry", "lago"):
    print(f"\n## {s}\n")
    print("| version | index wall | chunks | embedded | embedded/s | R@1 | R@10 | MRR@10 | file R@10 | median query |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for v, d in RUNS.items():
        base, n = os.path.join(S, d[s]), f"code-knownitem-{s}"
        t = json.load(open(f"{base}/{n}-timing.json"))
        st = json.load(open(f"{base}/{n}-status.json"))
        e = json.load(open(f"{base}/{n}-eval.json"))
        w, emb, tot = t["index_wall_seconds"], st["embedding_count"], st["total_chunks"]
        print(f"| {v[1:-2]} | {w:,.0f} s | {tot:,} | {emb:,} | {emb / w:.1f} | {e['recall_at_1']:.3f} "
              f"| {e['recall_at_10']:.3f} | {e['mrr_at_10']:.3f} | {e['file_recall_at_10']:.3f} "
              f"| {e['median_wall_seconds'] * 1000:.0f} ms |")
