# semble code search: 1.3.0 and path + scope embedding

Two full runs of `semblebench/run.sh` over the 63-repository semble benchmark
(semble commit `9e4271ee`), on an M3 Pro with Metal, each with a fresh index
per repository and an `inkentry-server` of the same build:

- `v1.3.0.json`: the released 1.3.0 binaries.
- `embed-path-scope.json`: inkentry `feat/embed-path-scope` (commit
  `eef649f9`). It embeds each code chunk with its file path and enclosing scope,
  and scopes Rust impl, trait, interface, class and Go receiver members.

## Change from 1.3.0, parsed languages

NDCG@10, mean over repositories, with a paired bootstrap 95% CI over queries
(`semblebench/compare.py`). Query counts are slightly under 20 per repository
where an annotation file repeats a query.

| language | queries | 1.3.0 | path + scope | Δ NDCG@10 [95% CI] |
|---|---|---|---|---|
| c | 60 | 0.763 | 0.788 | +0.025 [+0.003, +0.051] |
| cpp | 60 | 0.736 | 0.749 | +0.013 [−0.018, +0.047] |
| csharp | 60 | 0.792 | 0.796 | +0.004 [−0.011, +0.026] |
| go | 58 | 0.729 | 0.730 | +0.001 [−0.019, +0.019] |
| java | 61 | 0.719 | 0.701 | −0.018 [−0.041, +0.006] |
| javascript | 60 | 0.823 | 0.826 | +0.004 [−0.018, +0.027] |
| kotlin | 60 | 0.694 | 0.756 | +0.063 [+0.029, +0.100] |
| php | 59 | 0.693 | 0.740 | +0.046 [+0.010, +0.085] |
| python | 184 | 0.786 | 0.791 | +0.005 [−0.006, +0.017] |
| ruby | 57 | 0.777 | 0.804 | +0.027 [+0.006, +0.054] |
| rust | 60 | 0.614 | 0.673 | +0.058 [+0.009, +0.115] |
| swift | 53 | 0.771 | 0.792 | +0.021 [−0.002, +0.043] |
| typescript | 60 | 0.661 | 0.671 | +0.010 [−0.024, +0.045] |
| **overall** | 892 | 0.742 | 0.760 | +0.018 [+0.010, +0.026] |

Total index time over all repositories: 2,327 s for 1.3.0 and 2,509 s with
path + scope (+8%).

## Against semble's published table

semble's README reports per-language NDCG@10 from its own runs. Taking the
same 13 languages, weighted by repository as above: semble 0.846,
CodeRankEmbed hybrid 0.828, inkentry 1.3.0 0.742, path + scope 0.760. The
published numbers were not reproduced here.

Over all 63 repositories inkentry scores 0.530 (1.3.0) and 0.543
(path + scope). Eighteen repositories score 0: 13 in Scala, Elixir, Haskell
and Lua index empty, and the bash and Zig repositories index only their
Markdown.

## What the 1.3.0 results show

Over the parsed languages, 152 of 994 queries have no relevant file in the
top 10. `--only-code` results include documentation: 8% of top-10 results are
Markdown and another 2% are `.txt` (for example `PublicAPI.Shipped.txt` in
dapper). A top 10 holds 4.1 distinct files on average.
