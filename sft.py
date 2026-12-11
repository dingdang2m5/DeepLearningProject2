"""Optional SFT warm start (train split only). Its effect must be reported separately.

--data program : targets = deterministic step-by-step traces built from the training
                 question + answer (common.make_trace). Ask the TA if this is allowed.
--data rft     : rejection-sampling fine-tuning: sample K completions from the base
                 model with the fixed prompt, keep only those whose FINAL answer equals
                 the training answer. Targets are the model's own outputs.

  python sft.py --data rft --lora qv_r8 --out runs/B_sft_rft
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import common as C


def build_rft_data(model, tok, rows, variant, k, temperature, batch_size, per_q, strict):
    texts = C.generate(model, tok, [r["expression"] for r in rows], variant,
                       batch_size=max(1, batch_size // k), sample=True,
                       temperature=temperature, num_return_sequences=k)
    data, solved = [], 0
    for r, cands in zip(rows, texts):
        keep = []
        for c in dict.fromkeys(cands):  # dedupe, keep order
            c = c.strip()
            if C.parse_final(c) != r["answer"] or not c.endswith(f"FINAL: {r['answer']}"):
                continue
            if strict:
                tot, ok = C.equation_stats(c)
                if tot == 0 or ok != tot:
                    continue
            keep.append(c)
        solved += bool(keep)
        # prefer shortest correct traces
        for c in sorted(keep, key=len)[:per_q]:
            data.append({"expression": r["expression"], "target": c,
                         "difficulty": r["difficulty"]})
    print(f"[rft] {solved}/{len(rows)} training questions have >=1 correct sample; "
          f"{len(data)} SFT examples")
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["program", "rft"], required=True)
    ap.add_argument("--prompt-variant", default="fewshot")
    ap.add_argument("--lora", default="qv_r8", choices=list(C.LORA_PRESETS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--micro-batch", type=int, default=4, help="grad-accumulation chunk")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None, help="debug: use first N train rows")
    # rft options
    ap.add_argument("--rft-k", type=int, default=8)
    ap.add_argument("--rft-temperature", type=float, default=0.8)
    ap.add_argument("--rft-per-q", type=int, default=2)
    ap.add_argument("--rft-strict", action="store_true",
                    help="also require every equation line to be correct")
    ap.add_argument("--gen-batch-size", type=int, default=128)
    args = ap.parse_args()

    import torch
    from peft import get_peft_model
    from transformers import get_cosine_schedule_with_warmup, set_seed

    set_seed(args.seed)
    t_start = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = C.load_split("train")[: args.limit]
    tok = C.load_tokenizer()
    model = C.load_model()

    if args.data == "program":
        data = [{"expression": r["expression"], "target": C.make_trace(r["expression"]),
                 "difficulty": r["difficulty"]} for r in rows]
        for d, r in zip(data, rows):
            assert C.parse_final(d["target"]) == r["answer"], d
    else:
        data = build_rft_data(model, tok, rows, args.prompt_variant, args.rft_k,
                              args.rft_temperature, args.gen_batch_size, args.rft_per_q,
                              args.rft_strict)
    with open(out / "sft_data.jsonl", "w") as f:
        for d in data:
            f.write(json.dumps(d) + "\n")

    # tokenize: loss only on the assistant answer (+ <|im_end|>)
    examples = []
    for d in data:
        prompt = C.prompt_text(tok, d["expression"], args.prompt_variant)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        a_ids = tok(d["target"] + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
        examples.append((p_ids + a_ids, [-100] * len(p_ids) + a_ids))

    model = get_peft_model(model, C.lora_config(args.lora))
    n_params = C.assert_param_budget(model)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model.train()
    dev = next(model.parameters()).device
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr,
                            weight_decay=0.0)
    steps_per_epoch = math.ceil(len(examples) / args.batch_size)
    total = max(1, int(steps_per_epoch * args.epochs))
    sched = get_cosine_schedule_with_warmup(opt, int(0.05 * total), total)
    log = []
    step = 0
    rng = random.Random(args.seed)
    while step < total:
        order = list(range(len(examples)))
        rng.shuffle(order)
        for i in range(0, len(order), args.batch_size):
            if step >= total:
                break
            batch = [examples[j] for j in order[i:i + args.batch_size]]
            n_ans = sum(sum(t != -100 for t in y) for _, y in batch)
            tot_loss = 0.0
            for m0 in range(0, len(batch), args.micro_batch):
                mb = batch[m0:m0 + args.micro_batch]
                L = max(len(x[0]) for x in mb)
                ids = torch.full((len(mb), L), tok.pad_token_id)
                lab = torch.full((len(mb), L), -100)
                att = torch.zeros((len(mb), L), dtype=torch.long)
                for b, (x, y) in enumerate(mb):  # right padding for training
                    ids[b, :len(x)] = torch.tensor(x)
                    lab[b, :len(y)] = torch.tensor(y)
                    att[b, :len(x)] = 1
                logits = model(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits
                # token-level mean over the whole batch; only answer positions
                lab = lab.to(dev)[:, 1:]
                mask = lab != -100
                sel = logits[:, :-1][mask].float()
                loss = torch.nn.functional.cross_entropy(sel, lab[mask], reduction="sum") / n_ans
                loss.backward()
                tot_loss += loss.item()
                del logits, sel
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            log.append({"step": step, "loss": tot_loss})
            if step % 10 == 0 or step == total:
                print(f"[sft] step {step}/{total} loss {tot_loss:.4f}")

    model.save_pretrained(out)
    tok.save_pretrained(out)
    minutes = round((time.time() - t_start) / 60, 2)
    cfg = {"stage": "sft", "sft_data": args.data, "prompt_variant": args.prompt_variant,
           "lora": args.lora, "trainable_params": n_params, "epochs": args.epochs,
           "lr": args.lr, "batch_size": args.batch_size, "n_examples": len(examples),
           "seed": args.seed, "gpu": C.gpu_name(), "train_minutes": minutes}
    C.save_json(cfg, out / "run_config.json")
    C.save_json(log, out / "sft_log.json")

    rows_val = C.load_split("validation")
    texts, lens = C.generate_with_len(model, tok, [r["expression"] for r in rows_val],
                                      args.prompt_variant)
    res = C.score(rows_val, [t[0] for t in texts], [l[0] for l in lens])
    C.save_json(res, out / "val_metrics.json")
    print("[sft] validation (SFT-only):", json.dumps(res, indent=1))
    print(f"[sft] done in {minutes} min -> {out}")


if __name__ == "__main__":
    main()
