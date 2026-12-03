"""Export a fine-tuned model to the GGUF the product loads, and prove it embeds the same.

    uv run --quiet --with-requirements requirements-ml.txt python3 posttrain/export_gguf.py \
        runs/f2llm-pr-v1/final runs/f2llm-pr-v1/f2llm-pr-v1-q8_0.gguf

Three steps, the last two of which are the point:

1. **Convert** with llama.cpp's `convert_hf_to_gguf.py` to Q8_0 (the product's
   quantisation). The converter comes from a llama.cpp checkout (`--llama-cpp`,
   or `$LLAMA_CPP_DIR`). The commit the product's binding pins is not
   fetchable from upstream, so any recent checkout is used and step 3 is what
   establishes it is compatible.
2. **Structural check** against the canonical production GGUF: same tensor
   names, types and shapes, same architecture and pooling type. A metadata key
   that differs is printed; one that would change how the runtime embeds
   (architecture, pooling, context length, embedding length) fails the export.
3. **Numeric check** (`--embed-bin`, inkentry-embed's `embed_throughput`
   example): embed sample chunks through the product's own llama.cpp engine
   from the new GGUF, and through sentence-transformers from the trained
   model, and require the cosine between the two to stay above a floor. This
   catches an export that loads cleanly and embeds wrongly.

Validated on 2026-12-03: the untouched F2LLM-v2-330M weights converted by this
path embed bit-identically to the production GGUF through inkentry's engine
(300 Lago chunks, cosine 1.0, max abs diff 0.0).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

CANONICAL_REPO = "spelunk-cloud/F2LLM-v2-330M-Q8_0-GGUF"
CANONICAL_FILE = "f2llm-v2-330m-llama-q8_0.gguf"
MUST_MATCH = ("general.architecture", "qwen3.pooling_type", "qwen3.context_length", "qwen3.embedding_length",
              "qwen3.block_count", "tokenizer.ggml.model", "tokenizer.ggml.pre")


def canonical_gguf() -> Path:
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(CANONICAL_REPO, CANONICAL_FILE))


def convert(model_dir: Path, out: Path, llama_cpp: Path) -> None:
    script = llama_cpp / "convert_hf_to_gguf.py"
    if not script.exists():
        raise SystemExit(f"no {script}: pass --llama-cpp or set LLAMA_CPP_DIR to a llama.cpp checkout")
    env = dict(os.environ, PYTHONPATH=str(llama_cpp / "gguf-py"))
    r = subprocess.run([sys.executable, str(script), str(model_dir), "--outtype", "q8_0", "--outfile", str(out)],
                       env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"conversion failed:\n{r.stderr[-2000:]}")


def gguf_summary(path: Path, llama_cpp: Path) -> tuple[dict, dict]:
    sys.path.insert(0, str(llama_cpp / "gguf-py"))
    from gguf import GGUFReader

    r = GGUFReader(str(path))
    kv = {}
    for k, f in r.fields.items():
        if k in ("tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type"):
            kv[k] = len(f.data)
            continue
        try:
            v = f.contents()
        except Exception:  # noqa: BLE001  (an unreadable field is reported, not fatal)
            v = "<unreadable>"
        kv[k] = v if not isinstance(v, list) or len(v) < 8 else f"<list {len(v)}>"
    tensors = {t.name: (t.tensor_type.name, tuple(int(x) for x in t.shape)) for t in r.tensors}
    return kv, tensors


def structural_check(new: Path, canon: Path, llama_cpp: Path) -> dict:
    a, ta = gguf_summary(canon, llama_cpp)
    b, tb = gguf_summary(new, llama_cpp)
    diffs = {k: {"canonical": str(a.get(k)), "export": str(b.get(k))}
             for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}
    fatal = [k for k in MUST_MATCH if k in diffs]
    tensor_diffs = sorted(n for n in set(ta) | set(tb) if ta.get(n) != tb.get(n))
    for k, v in diffs.items():
        print(f"    metadata differs: {k}: canonical={v['canonical'][:60]} export={v['export'][:60]}", file=sys.stderr)
    if fatal or tensor_diffs:
        raise SystemExit(f"export does not match the product's GGUF: metadata {fatal}, tensors {tensor_diffs[:10]}")
    return {"metadata_diffs": diffs, "tensors": len(tb)}


def numeric_check(model_dir: Path, gguf: Path, embed_bin: Path, texts: list[str], floor: float) -> dict:
    from sentence_transformers import SentenceTransformer

    with tempfile.TemporaryDirectory() as td:
        corpus = Path(td) / "corpus.jsonl"
        corpus.write_text("".join(json.dumps(t) + "\n" for t in texts))
        dump = Path(td) / "vecs.f32"
        r = subprocess.run([str(embed_bin), "--gguf", str(gguf), "--corpus", str(corpus), "--device", "cpu",
                            "--repeat", "1", "--dump", str(dump)], capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit(f"embed_throughput failed: {r.stderr[-1500:]}")
        llama = np.fromfile(dump, dtype="<f4").reshape(len(texts), -1)
    model = SentenceTransformer(str(model_dir), device="cpu")
    # The saved max_seq_length is whatever training truncated at (often short,
    # for memory). llama.cpp embeds the whole chunk, so the reference must too,
    # or the check compares a truncated chunk with a full one (measured: min
    # cosine 0.83 at max_seq_length 128 with bit-identical weights).
    model.max_seq_length = 8192
    st = model.encode(texts, normalize_embeddings=True, batch_size=8)
    llama = llama / np.linalg.norm(llama, axis=1, keepdims=True)
    cos = (llama * st).sum(1)
    out = {"n": len(texts), "cos_min": float(cos.min()), "cos_mean": float(cos.mean()), "floor": floor}
    print(f"    llama.cpp vs sentence-transformers: cos min {out['cos_min']:.4f}, mean {out['cos_mean']:.4f}", file=sys.stderr)
    if out["cos_min"] < floor:
        raise SystemExit(f"GGUF embeds differently from the trained model (min cosine {out['cos_min']:.4f} < {floor})")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--llama-cpp", type=Path, default=Path(os.environ.get("LLAMA_CPP_DIR", "")) if os.environ.get("LLAMA_CPP_DIR") else None)
    ap.add_argument("--embed-bin", type=Path, help="inkentry-embed's embed_throughput example binary")
    ap.add_argument("--sample-pairs", type=Path, help="pairs-*.jsonl to draw numeric-check texts from")
    ap.add_argument("--sample", type=int, default=48)
    ap.add_argument("--cos-floor", type=float, default=0.99, help="Q8_0 vs fp32; measured 1.0 for the base model")
    args = ap.parse_args()

    if args.llama_cpp is None:
        raise SystemExit("pass --llama-cpp or set LLAMA_CPP_DIR (git clone --depth 1 https://github.com/ggml-org/llama.cpp)")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print(f"==> converting {args.model_dir}", file=sys.stderr)
    convert(args.model_dir, args.out, args.llama_cpp)
    print("==> structural check against the product's GGUF", file=sys.stderr)
    report = {"structural": structural_check(args.out, canonical_gguf(), args.llama_cpp)}
    if args.embed_bin:
        texts = []
        if args.sample_pairs:
            for line in args.sample_pairs.read_text().splitlines():
                ex = json.loads(line)
                texts += [p["text"] for p in ex["positives"]]
        random.Random(0).shuffle(texts)
        texts = texts[: args.sample] or ["title: none | text: fn main() {}"]
        print("==> numeric check through inkentry's embedder", file=sys.stderr)
        report["numeric"] = numeric_check(args.model_dir, args.out, args.embed_bin, texts, args.cos_floor)
    else:
        print("    skipped the numeric check (no --embed-bin): the export is unverified", file=sys.stderr)
    (args.out.with_suffix(".export.json")).write_text(json.dumps(report, indent=1))
    print(f"wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
