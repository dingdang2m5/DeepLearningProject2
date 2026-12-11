"""EXACT inference script for the Kaggle submission.

One greedy completion per question, max 128 new tokens, fixed prompt template
(read from the adapter's run_config.json), fixed parser (common.parse_final).
No calculators / arithmetic code / sampling / reranking.

  python predict.py --adapter final_adapter --out submission.csv
"""
import argparse
import csv
import json
from pathlib import Path

import common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--prompt-variant", default=None, help="override (normally leave unset)")
    args = ap.parse_args()

    cfg = C.read_run_config(args.adapter)
    variant = args.prompt_variant or cfg.get("prompt_variant")
    assert variant, "no prompt_variant in run_config.json; pass --prompt-variant"
    rows = C.load_split(args.split)
    tok = C.load_tokenizer()
    model = C.load_model(args.adapter)
    texts = C.generate(model, tok, [r["expression"] for r in rows], variant,
                       batch_size=args.batch_size)

    n_bad = 0
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "answer"])
        for r, t in zip(rows, texts):
            p = C.parse_final(t[0])
            n_bad += p is None
            w.writerow([r["id"], p if p is not None else 0])
    raw = Path(args.out).with_suffix(".raw.jsonl")
    with open(raw, "w") as f:
        for r, t in zip(rows, texts):
            f.write(json.dumps({"id": r["id"], "expression": r["expression"],
                                "completion": t[0]}) + "\n")
    print(f"wrote {args.out} ({len(rows)} rows, {n_bad} unparsable -> 0), raw outputs in {raw}")
    if "answer" in rows[0]:
        print(C.score(rows, [t[0] for t in texts]))


if __name__ == "__main__":
    main()
