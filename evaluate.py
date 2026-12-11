"""Greedy evaluation on validation (or train) with full breakdown.

Examples
  # frozen base model, compare prompt variants (step 0)
  python evaluate.py --variants bare plain fewshot
  # a trained adapter (prompt variant read from its run_config.json)
  python evaluate.py --adapter runs/B_sft_grpo/best
"""
import argparse
import json
import time
from pathlib import Path

import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--variants", nargs="+", default=None,
                    help="prompt variants to try (default: the adapter's, else fewshot)")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out", default=None, help="output dir (default: eval_out/<name>)")
    args = ap.parse_args()

    cfg = C.read_run_config(args.adapter)
    variants = args.variants or [cfg.get("prompt_variant", "fewshot")]
    rows = C.load_split(args.split)[: args.limit]
    tok = C.load_tokenizer()
    model = C.load_model(args.adapter)
    name = Path(args.adapter).as_posix().replace("/", "_") if args.adapter else "base"
    out_dir = Path(args.out or f"eval_out/{name}")
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    for v in variants:
        t0 = time.time()
        texts, lens = C.generate_with_len(model, tok, [r["expression"] for r in rows], v,
                                          batch_size=args.batch_size)
        comps = [t[0] for t in texts]
        ntok = [l[0] for l in lens]
        res = C.score(rows, comps, ntok)
        res["seconds"] = round(time.time() - t0, 1)
        summary[v] = res
        with open(out_dir / f"{args.split}_{v}.jsonl", "w") as f:
            for r, c, n in zip(rows, comps, ntok):
                p = C.parse_final(c)
                f.write(json.dumps({"id": r["id"], "expression": r["expression"],
                                    "difficulty": r["difficulty"], "pattern": r["pattern"],
                                    "answer": r["answer"], "pred": p,
                                    "correct": p == r["answer"], "n_tokens": n,
                                    "completion": c}) + "\n")
        print(f"\n=== {name} | prompt={v} | {args.split} ===")
        for k, val in res.items():
            print(f"  {k:24s} {val}")
    summary["_meta"] = {"adapter": args.adapter, "gpu": C.gpu_name(), "split": args.split,
                        "n": len(rows)}
    C.save_json(summary, out_dir / f"{args.split}_summary.json")
    print(f"\nsaved to {out_dir}")


if __name__ == "__main__":
    main()
