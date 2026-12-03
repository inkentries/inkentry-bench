"""Mine (PR description -> changed chunks) training pairs from git history.

For each repository in repos.json, each squash-merged PR becomes one example:

- **query**: the PR's title and description, as the squash commit recorded
  them, with trailers, checklists and HTML comments stripped;
- **positives**: the chunks the PR changed, cut by inkentry's own chunker from
  the files as they were *before* the PR (the parent commit), so the model
  learns to find code that does not yet contain the fix. Each is the exact
  text the product embeds (lab/common.py), and only chunks the product gives a
  vector at all are kept;
- **hard negatives**: the product's own full-text hits for the query in a
  snapshot of the same repository, minus every chunk in a file the PR
  touched (a conservative guard against false negatives).

This is the recipe CORE-Bench used for its in-domain SFT (PR descriptions as
queries, patch-aligned chunks as positives, repository-local chunks as hard
negatives), adapted to inkentry's chunker and embedding text.

    python3 posttrain/mine_pairs.py --out ~/.cache/inkentry-bench/posttrain/pairs-v1

Output: pairs-train.jsonl, pairs-heldout.jsonl, manifest.json.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab import common  # noqa: E402
from lab.common import codeknown  # noqa: E402

HERE = Path(__file__).resolve().parent
SQUASH_PR = re.compile(r"\s*\(#(\d+)\)\s*$")
TRAILER = re.compile(r"(?im)^\s*(co-authored-by|signed-off-by|reviewed-by|reported-by|acked-by|tested-by|change-id)\s*:.*$")
CHECKBOX = re.compile(r"(?m)^\s*[-*]\s*\[[ xX]\].*$")
HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
BOT = re.compile(r"\[bot\]|dependabot|renovate|github-actions", re.I)
SKIP_SUBJECT = re.compile(r"^(revert|release|bump|merge|chore\(deps|chore\(release|build\(deps|v?\d+\.\d+\.\d+)", re.I)


def git(repo: Path, *args: str, check: bool = True) -> str:
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.strip()[:300]}")
    return r.stdout


def slug(url: str) -> str:
    return url.rstrip("/").removesuffix(".git").split("github.com/")[-1]


def clone(url: str, dest: Path, depth: int) -> None:
    if (dest / ".git").exists() or (dest / "HEAD").exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["git", "clone", "-q", "--single-branch", f"--depth={depth}", url, str(dest)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"clone {url} failed: {r.stderr.strip()[:300]}")


def clean_query(subject: str, body: str) -> str:
    subject = SQUASH_PR.sub("", subject).strip()
    body = HTML_COMMENT.sub("", body)
    body = TRAILER.sub("", body)
    body = CHECKBOX.sub("", body)
    lines = [ln.rstrip() for ln in body.splitlines()]
    lines = [ln for ln in lines if not re.fullmatch(r"\s*(https?://\S+)?\s*", ln) or ln == ""]
    body = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    q = subject if not body else f"{subject}\n\n{body}"
    return q[:2000]


def candidate_commits(repo: Path, min_body: int, limit: int) -> list[dict]:
    out = git(repo, "log", "--no-merges", "--first-parent", "--format=%H%x00%P%x00%ae%x00%s%x00%b%x1e")
    rows = []
    for rec in out.split("\x1e"):
        rec = rec.strip("\n")
        if not rec:
            continue
        sha, parents, email, subject, body = (rec.split("\x00") + [""] * 5)[:5]
        if not SQUASH_PR.search(subject) or len(parents.split()) != 1:
            continue
        if BOT.search(email) or SKIP_SUBJECT.match(subject):
            continue
        q = clean_query(subject, body)
        body_len = len(q) - len(SQUASH_PR.sub("", subject).strip())
        if body_len < min_body:
            continue
        rows.append({"sha": sha, "parent": parents.split()[0], "query": q,
                     "pr": int(SQUASH_PR.search(subject).group(1))})
        if len(rows) >= limit:
            break
    return rows


def old_hunks(repo: Path, parent: str, sha: str, path: str) -> list[tuple[int, int]]:
    """Line ranges of `path` at `parent` that the commit changed (1-based, inclusive)."""
    diff = git(repo, "diff", "-U0", "--no-color", parent, sha, "--", path)
    spans = []
    for m in re.finditer(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@", diff, re.M):
        start, count = int(m.group(1)), int(m.group(2) if m.group(2) is not None else 1)
        if count == 0:
            # Pure insertion after line `start`: the code on either side of it.
            spans.append((max(start, 1), start + 1))
        else:
            spans.append((start, start + count - 1))
    return spans


def index_dir(path: Path, cache: Path, timeout: float = 600) -> None:
    env, cfg = codeknown.harness_env("text", cache), codeknown.config_file(cache)
    shutil.rmtree(path / ".inkentry", ignore_errors=True)
    r = subprocess.run([codeknown.inkentry_bin(), "--config", str(cfg), "index", str(path)],
                       cwd=path, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"inkentry index {path}: {r.stderr.strip()[:300]}")
    codeknown.wait_for_index_lock(path, timeout)


def snapshot(repo: Path, sha: str, dest: Path, cache: Path) -> Path:
    if (dest / ".inkentry" / "index.db").exists():
        return dest
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    codeknown.archive_into(["-C", str(repo)], sha, dest)
    index_dir(dest, cache)
    return dest


def fts_hits(snap: Path, query: str, cache: Path, k: int) -> list[tuple[str, int, int]]:
    env, cfg = codeknown.harness_env("text", cache), codeknown.config_file(cache)
    r = subprocess.run([codeknown.inkentry_bin(), "--config", str(cfg), "search", "--only-code", "--only-text",
                        "--no-stale-check", "--format", "json", "-l", str(k), "-q", "--", query],
                       capture_output=True, text=True, cwd=snap, env=env, timeout=120)
    if r.returncode != 0:
        return []
    items = json.loads(r.stdout) if r.stdout.strip() else []
    return [(p.get("file_path"), int(p.get("start_line")), int(p.get("end_line")))
            for p in (codeknown.result_payload(i) for i in items if i.get("fused_rank") is not None)
            if p.get("file_path") is not None]


def mine_repo(spec: dict, args, cache: Path) -> tuple[list[dict], dict]:
    name = slug(spec["url"])
    repo = cache / "git" / name.replace("/", "_")
    clone(spec["url"], repo, args.depth)
    head = git(repo, "rev-parse", "HEAD").strip()
    snap = snapshot(repo, head, cache / "snapshots" / f"{name.replace('/', '_')}-{head[:12]}", cache)
    snap_chunks = {(c.path, c.start, c.end): c for c in common.chunk_rows(snap)}
    cands = candidate_commits(repo, spec.get("min_body_chars", args.min_body), args.max_candidates)
    stats = {"repo": name, "head": head, "license": spec.get("license"), "split": spec["split"],
             "candidates": len(cands), "kept": 0, "skipped": {}}
    examples, seen = [], set()

    def skip(reason):
        stats["skipped"][reason] = stats["skipped"].get(reason, 0) + 1

    for c in cands:
        if len(examples) >= args.max_per_repo:
            break
        if c["query"] in seen:
            skip("duplicate_query")
            continue
        status = git(repo, "diff", "--name-status", "--no-renames", c["parent"], c["sha"], check=False)
        if not status:
            skip("parent_missing_or_empty_diff")
            continue
        touched = [ln.split("\t", 1) for ln in status.splitlines() if "\t" in ln]
        all_paths = {p for _, p in touched}
        modified = [p for s, p in touched if s == "M"]
        if not modified:
            skip("no_modified_files")
            continue
        if len(modified) > args.max_files:
            skip("too_many_files")
            continue
        with tempfile.TemporaryDirectory(prefix="ie-mine-") as td:
            tdp = Path(td)
            for p in modified:
                blob = subprocess.run(["git", "-C", str(repo), "show", f"{c['parent']}:{p}"], capture_output=True)
                if blob.returncode != 0:
                    continue
                dst = tdp / p
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(blob.stdout)
            try:
                index_dir(tdp, cache)
                chunks = common.chunk_rows(tdp)
            except (RuntimeError, SystemExit):
                skip("index_failed")
                continue
        positives = []
        for p in modified:
            spans = old_hunks(repo, c["parent"], c["sha"], p)
            for ch in chunks:
                if ch.path == p and any(ch.start <= e and ch.end >= s for s, e in spans):
                    positives.append({"path": ch.path, "start": ch.start, "end": ch.end, "text": ch.text})
        if not positives:
            skip("no_embedded_positive")
            continue
        if len(positives) > args.max_positives:
            skip("too_many_positives")
            continue
        negatives = []
        for key in fts_hits(snap, c["query"], cache, args.fts_depth):
            if key[0] in all_paths or key not in snap_chunks:
                continue
            ch = snap_chunks[key]
            negatives.append({"path": ch.path, "start": ch.start, "end": ch.end, "text": ch.text})
            if len(negatives) >= args.negatives:
                break
        seen.add(c["query"])
        examples.append({"repo": name, "split": spec["split"], "language": spec.get("language"),
                         "commit": c["sha"], "parent": c["parent"], "pr": c["pr"], "query": c["query"],
                         "positives": positives, "negatives": negatives, "touched_paths": sorted(all_paths)})
        stats["kept"] += 1
        if stats["kept"] % 25 == 0:
            print(f"    {name}: {stats['kept']} examples", file=sys.stderr)
    return examples, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repos", type=Path, default=HERE / "repos.json")
    ap.add_argument("--only", help="comma-separated owner/name subset of repos.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path(os.environ.get(
        "INKENTRY_BENCH_POSTTRAIN_CACHE", Path.home() / ".cache" / "inkentry-bench" / "posttrain")))
    ap.add_argument("--depth", type=int, default=3000, help="commits of history to clone")
    ap.add_argument("--max-candidates", type=int, default=3000)
    ap.add_argument("--max-per-repo", type=int, default=1500)
    ap.add_argument("--max-files", type=int, default=8, help="skip PRs modifying more files than this")
    ap.add_argument("--max-positives", type=int, default=12)
    ap.add_argument("--min-body", type=int, default=120)
    ap.add_argument("--negatives", type=int, default=7)
    ap.add_argument("--fts-depth", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    cfg = json.loads(args.repos.read_text())
    excluded = {e.lower() for e in cfg["exclude"]}
    specs = cfg["repos"]
    if args.only:
        want = {s.strip().lower() for s in args.only.split(",")}
        specs = [s for s in specs if slug(s["url"]).lower() in want]
    for s in specs:
        if slug(s["url"]).lower() in excluded:
            raise SystemExit(f"{slug(s['url'])} is an eval corpus (repos.json exclude): refusing to mine it")

    args.out.mkdir(parents=True, exist_ok=True)
    files = {split: open(args.out / f"pairs-{split}.jsonl", "w") for split in ("train", "heldout")}
    all_stats = []
    for spec in specs:
        print(f"==> {slug(spec['url'])} ({spec['split']})", file=sys.stderr)
        try:
            examples, stats = mine_repo(spec, args, args.cache)
        except SystemExit as e:
            print(f"    skipped: {e}", file=sys.stderr)
            all_stats.append({"repo": slug(spec["url"]), "error": str(e)})
            continue
        for ex in examples:
            files[spec["split"]].write(json.dumps(ex) + "\n")
        all_stats.append(stats)
        print(f"    kept {stats['kept']} of {stats['candidates']} candidates; skipped {stats['skipped']}", file=sys.stderr)
    for f in files.values():
        f.close()
    manifest = {
        "benchmark": "posttrain-pairs",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "inkentry_version": codeknown.inkentry_version(codeknown.harness_env("text", args.cache)),
        "binary_sha256": codeknown.binary_sha256(),
        "query_prefix_at_train_time": common.CODE_QUERY_PREFIX,
        "args": {k: str(v) for k, v in vars(args).items()},
        "repos": all_stats,
        "counts": {split: sum(s.get("kept", 0) for s in all_stats if s.get("split") == split) for split in ("train", "heldout")},
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest["counts"]), file=sys.stderr)


if __name__ == "__main__":
    main()
