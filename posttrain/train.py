"""Fine-tune the product's embedder on PR-derived pairs.

Contrastive training (InfoNCE: in-batch negatives plus the mined hard
negatives), with everything the product does at inference held fixed:

- queries carry the product's code-search instruction prefix
  (lab/common.CODE_QUERY_PREFIX); documents carry none;
- documents are the exact embedding text of each chunk (`title: … | text: …`,
  produced by mine_pairs.py from inkentry's own index);
- pooling and normalisation are the model's own (F2LLM: last token, L2).

Two ways to train, because the first is what the hardware here allows and the
second is what a real run wants:

- `--lora R`: low-rank adapters on the attention and MLP projections, merged
  back into the weights at the end so the export is a plain model;
- full fine-tuning (default).

`--matryoshka` keeps the model's Matryoshka property (F2LLM was trained with
it, and truncated vectors are a cheap index-size lever) by training the loss
at several truncations at once.

    uv run --quiet --with-requirements requirements-ml.txt python3 posttrain/train.py \
        --pairs ~/.cache/inkentry-bench/posttrain/pairs-v1 --out runs/f2llm-pr-v1

The output directory holds `final/` (a sentence-transformers model, adapters
merged) and `train_manifest.json`. Export it with export_gguf.sh.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab import common  # noqa: E402

BASE = "codefuse-ai/F2LLM-v2-330M"


def load_pairs(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def build_rows(examples: list[dict], n_neg: int, max_pos: int, seed: int) -> dict[str, list[str]]:
    """One row per (query, positive), each with exactly `n_neg` negatives.

    The loss needs a fixed number of negative columns. A query with fewer mined
    hard negatives is topped up with positives of *other* PRs in the same
    repository: same codebase, almost surely irrelevant, still harder than a
    random in-batch chunk from another repository.
    """
    rng = random.Random(seed)
    by_repo: dict[str, list[str]] = {}
    for ex in examples:
        by_repo.setdefault(ex["repo"], []).extend(p["text"] for p in ex["positives"])
    cols: dict[str, list[str]] = {"anchor": [], "positive": [], **{f"negative_{i}": [] for i in range(n_neg)}}
    for ex in examples:
        own = {p["text"] for p in ex["positives"]}
        negs = [n["text"] for n in ex["negatives"] if n["text"] not in own]
        pool = [t for t in by_repo[ex["repo"]] if t not in own and t not in negs]
        rng.shuffle(pool)
        negs = (negs + pool)[:n_neg]
        if len(negs) < n_neg:
            continue
        positives = ex["positives"][:]
        rng.shuffle(positives)
        for p in positives[:max_pos]:
            cols["anchor"].append(common.CODE_QUERY_PREFIX + ex["query"])
            cols["positive"].append(p["text"])
            for i, t in enumerate(negs):
                cols[f"negative_{i}"].append(t)
    return cols


def ir_evaluator(examples: list[dict], name: str):
    """Held-out PR retrieval: rank each PR's changed chunks among every chunk
    (positives and mined negatives) of every held-out PR."""
    from sentence_transformers.evaluation import InformationRetrievalEvaluator

    corpus, ids = {}, {}
    def cid(text):
        if text not in ids:
            ids[text] = f"d{len(ids)}"
            corpus[ids[text]] = text
        return ids[text]
    queries, relevant = {}, {}
    for i, ex in enumerate(examples):
        qid = f"q{i}"
        queries[qid] = common.CODE_QUERY_PREFIX + ex["query"]
        relevant[qid] = {cid(p["text"]) for p in ex["positives"]}
        for n in ex["negatives"]:
            cid(n["text"])
    return InformationRetrievalEvaluator(queries, corpus, relevant, name=name, show_progress_bar=False,
                                         accuracy_at_k=[1, 10], precision_recall_at_k=[10, 100],
                                         mrr_at_k=[10], ndcg_at_k=[10], map_at_k=[100], batch_size=8)


TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                   "special_tokens_map.json", "added_tokens.json")


def restore_base_tokenizer(base: str, final: Path) -> None:
    """Put the base model's own tokenizer files back over the re-saved ones.

    Training does not touch the tokenizer, and transformers v5 re-serialises
    tokenizer_config.json on save. Copying the originals keeps the GGUF
    converter reading exactly the files the production GGUF was made from.
    (Defensive: on 2026-12-03 the re-saved and original files produced the
    same GGUF tokenizer metadata.)
    """
    import shutil
    from huggingface_hub import snapshot_download

    src = Path(base) if Path(base).is_dir() else Path(snapshot_download(base, allow_patterns=list(TOKENIZER_FILES)))
    for name in TOKENIZER_FILES:
        if (src / name).exists():
            shutil.copyfile(src / name, final / name)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", type=Path, required=True, help="mine_pairs.py output directory")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=-1, help="cap optimiser steps (smoke runs)")
    ap.add_argument("--batch", type=int, default=32, help="queries per batch (in-batch negatives scale with it)")
    ap.add_argument("--mini-batch", type=int, default=0,
                    help="if set, use CachedMultipleNegativesRankingLoss (GradCache) with this mini-batch: "
                         "large effective batches at small-batch memory")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--negatives", type=int, default=3, help="hard negatives per row")
    ap.add_argument("--max-pos", type=int, default=4, help="rows per query (one per positive)")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--lora", type=int, default=0, help="LoRA rank; 0 = full fine-tune")
    ap.add_argument("--lora-alpha", type=int, default=0, help="default 2 x rank")
    ap.add_argument("--matryoshka", default="", help="e.g. 896,448,224,128")
    ap.add_argument("--temperature", type=float, default=0.05, help="InfoNCE temperature (scale = 1/T)")
    ap.add_argument("--eval-limit", type=int, default=0, help="held-out PRs to evaluate on (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from datasets import Dataset
    from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, losses
    from sentence_transformers.training_args import BatchSamplers, SentenceTransformerTrainingArguments

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_ex = load_pairs(args.pairs / "pairs-train.jsonl")
    held_ex = load_pairs(args.pairs / "pairs-heldout.jsonl")
    if args.eval_limit:
        held_ex = held_ex[: args.eval_limit]
    rows = build_rows(train_ex, args.negatives, args.max_pos, args.seed)
    train_ds = Dataset.from_dict(rows).shuffle(seed=args.seed)
    print(f"==> {len(train_ex)} training PRs -> {len(train_ds)} rows; {len(held_ex)} held-out PRs", file=sys.stderr)

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    model = SentenceTransformer(args.base, device=device)
    base_max_len = model.max_seq_length
    if args.lora:
        from peft import LoraConfig, TaskType, get_peft_model
        # Wrapped explicitly (not SentenceTransformer.add_adapter) so the adapters
        # can be merged into the weights before export: the GGUF converter reads
        # plain weights only.
        model[0].auto_model = get_peft_model(model[0].auto_model, LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION, r=args.lora, lora_alpha=args.lora_alpha or 2 * args.lora,
            lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
        model[0].auto_model.print_trainable_parameters()

    scale = 1.0 / args.temperature
    if args.mini_batch:
        loss = losses.CachedMultipleNegativesRankingLoss(model, scale=scale, mini_batch_size=args.mini_batch)
    else:
        loss = losses.MultipleNegativesRankingLoss(model, scale=scale)
    if args.matryoshka:
        loss = losses.MatryoshkaLoss(model, loss, matryoshka_dims=[int(d) for d in args.matryoshka.split(",")])

    evaluator = ir_evaluator(held_ex, "heldout") if held_ex else None
    before = evaluator(model) if evaluator else {}  # at the base length, like `after`
    model.max_seq_length = args.max_len  # training only
    print(f"==> held-out before: { {k: round(v, 4) for k, v in before.items() if k.endswith(('ndcg@10', 'recall@10', 'mrr@10'))} }", file=sys.stderr)

    targs = SentenceTransformerTrainingArguments(
        output_dir=str(args.out / "checkpoints"),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch,
        learning_rate=args.lr,
        warmup_steps=args.warmup,  # a float below 1 is a ratio (transformers v5)
        lr_scheduler_type="cosine",
        bf16=device == "cuda" and torch.cuda.is_bf16_supported(),
        # Two rows of one query in a batch would make its own positive an
        # in-batch negative; identical anchor text is what this sampler bars.
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        logging_steps=5,
        save_strategy="no",
        eval_strategy="no",
        seed=args.seed,
        report_to="none",
        dataloader_drop_last=True,
    )
    t0 = time.monotonic()
    SentenceTransformerTrainer(model=model, args=targs, train_dataset=train_ds, loss=loss).train()
    train_seconds = time.monotonic() - t0

    if args.lora:
        model[0].auto_model = model[0].auto_model.merge_and_unload()
    final = args.out / "final"
    # --max-len is a training-memory knob, not a property of the model: save
    # with the base's limit so nothing downstream silently truncates.
    model.max_seq_length = base_max_len
    model.save_pretrained(str(final))
    restore_base_tokenizer(args.base, final)
    after = evaluator(model) if evaluator else {}
    print(f"==> held-out after:  { {k: round(v, 4) for k, v in after.items() if k.endswith(('ndcg@10', 'recall@10', 'mrr@10'))} }", file=sys.stderr)

    manifest = {
        "benchmark": "posttrain-train",
        "condition": "lora" if args.lora else "full",
        "model": args.base,
        "model_source": "huggingface",
        "api_base_url": None,
        "inkentry_version": json.loads((args.pairs / "manifest.json").read_text()).get("inkentry_version"),
        "seed": args.seed,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "device": device,
        "args": {k: str(v) for k, v in vars(args).items()},
        "pairs_manifest": json.loads((args.pairs / "manifest.json").read_text()),
        "pairs_digest": {"train": digest(args.pairs / "pairs-train.jsonl"), "heldout": digest(args.pairs / "pairs-heldout.jsonl")},
        "train_rows": len(train_ds),
        "train_seconds": round(train_seconds, 1),
        "heldout_before": before,
        "heldout_after": after,
        "query_prefix": common.CODE_QUERY_PREFIX,
    }
    (args.out / "train_manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"wrote {final}", file=sys.stderr)


if __name__ == "__main__":
    main()
