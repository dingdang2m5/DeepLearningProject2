"""GRPO training of LoRA adapters with TRL (train split only).

Starter baseline (reproduce the supplied one):
  python train_grpo.py --name A_starter --lora qv_r8 --reward starter \
      --num-generations 4 --max-completion-length 64 --prompt-variant bare
Improved:
  python train_grpo.py --name B_sft_grpo --init-adapter runs/B_sft_rft --reward process \
      --num-generations 8 --max-completion-length 128 --hard-weight 2

Outputs (runs/<name>/): run_config.json, log_history.json, val_log.jsonl,
best/ (adapter with best validation accuracy), final/ (last adapter).
"""
import argparse
import dataclasses
import json
import random
import time
from pathlib import Path

import common as C


def build_dataset(variant, hard_weight, medium_weight, easy_weight, limit, seed):
    from datasets import Dataset
    rows = C.load_split("train")[:limit]
    w = {"easy": easy_weight, "medium": medium_weight, "hard": hard_weight}
    items = []
    for r in rows:
        # integer weights duplicate a question; fractional part = keep prob
        k = w[r["difficulty"]]
        n = int(k) + (random.Random(f"{seed}{r['id']}").random() < k - int(k))
        for _ in range(n):
            items.append({"prompt": C.build_messages(r["expression"], variant),
                          "answer": r["answer"], "expression": r["expression"],
                          "difficulty": r["difficulty"]})
    random.Random(seed).shuffle(items)
    print(f"[data] {len(items)} training prompts (weights {w})")
    return Dataset.from_list(items)


def make_config(args, out_dir, n_prompts):
    import math
    from trl import GRPOConfig
    import torch
    fields = {f.name for f in dataclasses.fields(GRPOConfig)}
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    fp16 = torch.cuda.is_available() and not bf16
    completions_per_step = args.num_generations * args.prompts_per_step
    assert completions_per_step % args.grad_accum == 0
    want = dict(
        output_dir=str(out_dir),
        learning_rate=args.lr,
        lr_scheduler_type="cosine" if args.cosine else "constant_with_warmup",
        warmup_steps=max(1, int(0.03 * (args.max_steps or math.ceil(
            n_prompts * args.epochs / args.prompts_per_step)))),
        per_device_train_batch_size=completions_per_step // args.grad_accum,
        gradient_accumulation_steps=args.grad_accum,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        max_prompt_length=1024,
        temperature=args.temperature,
        top_p=1.0,
        beta=args.beta,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps if args.max_steps else -1,
        logging_steps=1,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=3,
        bf16=bf16,
        fp16=fp16,
        seed=args.seed,
        report_to=args.report_to,
        run_name=args.name,
        gradient_checkpointing=args.grad_ckpt,
        use_vllm=args.use_vllm,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=args.vllm_mem,
        log_completions=False,
        loss_type=args.loss_type,
        scale_rewards=args.scale_rewards,
        mask_truncated_completions=False,
        remove_unused_columns=False,
        max_grad_norm=1.0,
    )
    if args.loss_type is None:
        want.pop("loss_type")
    if args.scale_rewards is None:
        want.pop("scale_rewards")
    dropped = [k for k in want if k not in fields]
    if dropped:
        print(f"[config] this TRL version has no {dropped}; ignoring them")
    return GRPOConfig(**{k: v for k, v in want.items() if k in fields})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--prompt-variant", default="fewshot", choices=C.PROMPT_VARIANTS)
    ap.add_argument("--lora", default="qv_r8", choices=list(C.LORA_PRESETS))
    ap.add_argument("--init-adapter", default=None, help="start from an SFT adapter")
    ap.add_argument("--reward", default="process", choices=list(C.REWARD_SETS))
    ap.add_argument("--process-weight", type=float, default=0.3)
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--prompts-per-step", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-completion-length", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.02, help="KL coefficient")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--cosine", action="store_true")
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--easy-weight", type=float, default=1.0)
    ap.add_argument("--medium-weight", type=float, default=1.0)
    ap.add_argument("--hard-weight", type=float, default=1.0)
    ap.add_argument("--loss-type", default=None, help="e.g. grpo | dr_grpo | dapo (TRL)")
    ap.add_argument("--scale-rewards", default=None,
                    help="TRL scale_rewards (True/False or group/batch/none by version)")
    ap.add_argument("--eval-steps", type=int, default=25)
    ap.add_argument("--eval-limit", type=int, default=None, help="val subset for speed")
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--use-vllm", action="store_true")
    ap.add_argument("--vllm-mem", type=float, default=0.3)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--report-to", default="none", help="none | wandb")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None, help="debug: first N train rows")
    args = ap.parse_args()
    if args.scale_rewards in ("True", "False"):
        args.scale_rewards = args.scale_rewards == "True"

    import torch
    from functools import partial, update_wrapper
    from peft import PeftModel, get_peft_model
    from transformers import TrainerCallback, set_seed
    from trl import GRPOTrainer

    set_seed(args.seed)
    out = Path("runs") / args.name
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    tok = C.load_tokenizer()
    model = C.load_model()
    if args.init_adapter:
        init_cfg = C.read_run_config(args.init_adapter)
        if init_cfg.get("prompt_variant") and init_cfg["prompt_variant"] != args.prompt_variant:
            print(f"[warn] SFT used prompt '{init_cfg['prompt_variant']}', switching to it")
            args.prompt_variant = init_cfg["prompt_variant"]
        args.lora = init_cfg.get("lora", args.lora)
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, C.lora_config(args.lora))
    n_params = C.assert_param_budget(model)

    rewards = []
    for fn in C.REWARD_SETS[args.reward]:
        if fn is C.process_reward:
            f = update_wrapper(partial(fn, weight=args.process_weight), fn)
            rewards.append(f)
        else:
            rewards.append(fn)

    ds = build_dataset(args.prompt_variant, args.hard_weight, args.medium_weight,
                       args.easy_weight, args.limit, args.seed)
    cfg = make_config(args, out, len(ds))

    run_cfg = {"stage": "grpo", **vars(args), "trainable_params": n_params, "gpu": C.gpu_name(),
               "trl_config": {k: str(v) for k, v in cfg.to_dict().items()
                              if k in ("learning_rate", "num_generations", "beta", "temperature",
                                       "max_completion_length", "per_device_train_batch_size",
                                       "gradient_accumulation_steps", "loss_type",
                                       "scale_rewards", "use_vllm")}}
    C.save_json(run_cfg, out / "run_config.json")

    val_rows = C.load_split("validation")[: args.eval_limit]
    state = {"best": -1.0}

    def run_eval(m, step):
        t0 = time.time()
        texts, lens = C.generate_with_len(m, tok, [r["expression"] for r in val_rows],
                                          args.prompt_variant, batch_size=64)
        res = C.score(val_rows, [t[0] for t in texts], [l[0] for l in lens])
        res.update(step=step, eval_seconds=round(time.time() - t0, 1),
                   elapsed_min=round((time.time() - t_start) / 60, 2))
        with open(out / "val_log.jsonl", "a") as f:
            f.write(json.dumps(res) + "\n")
        print(f"[val] step {step}: overall {res['overall']} | "
              + " ".join(f"{k.split('/')[1]}={v}" for k, v in res.items() if k.startswith("diff/")))
        if res["overall"] > state["best"]:
            state["best"] = res["overall"]
            m.save_pretrained(out / "best")
            C.save_json({**run_cfg, "best_step": step, "best_val": res}, out / "best" / "run_config.json")
            print(f"[val] new best {res['overall']} -> {out/'best'}")
        return res

    class ValCallback(TrainerCallback):
        def on_step_end(self, a, s, c, model=None, **kw):
            if s.global_step % args.eval_steps == 0:
                run_eval(model, s.global_step)

    if (out / "val_log.jsonl").exists():
        (out / "val_log.jsonl").unlink()
    run_eval(model, 0)

    trainer = GRPOTrainer(model=model, reward_funcs=rewards, args=cfg, train_dataset=ds,
                          processing_class=tok, callbacks=[ValCallback()])
    trainer.train()

    final_res = run_eval(trainer.model, trainer.state.global_step)
    trainer.model.save_pretrained(out / "final")
    C.save_json({**run_cfg, "final_val": final_res}, out / "final" / "run_config.json")
    C.save_json(trainer.state.log_history, out / "log_history.json")
    run_cfg["train_minutes"] = round((time.time() - t_start) / 60, 2)
    run_cfg["best_val_overall"] = state["best"]
    C.save_json(run_cfg, out / "run_config.json")
    print(f"[done] {run_cfg['train_minutes']} min, best val {state['best']} -> {out}")


if __name__ == "__main__":
    main()
