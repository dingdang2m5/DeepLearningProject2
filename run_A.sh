#!/usr/bin/env bash
# Member A: baselines + controlled ablations (report comparisons).
# Run one block at a time; each GRPO run writes runs/<name>/.
set -euo pipefail
cd "$(dirname "$0")"
VLLM=${VLLM:-}            # export VLLM=--use-vllm if vllm is installed (CUDA only)

# A0. Frozen base model with each prompt variant (few minutes)
python evaluate.py --variants bare plain fewshot --out eval_out/base

# A1. Supplied-style GRPO baseline (starter config: q,v r8, G=4, 64 tokens, starter reward).
#     If the course starter notebook is available, run THAT instead and keep its numbers.
python train_grpo.py --name A1_starter --prompt-variant bare --lora qv_r8 --reward starter \
  --num-generations 4 --prompts-per-step 8 --max-completion-length 64 --beta 0.04 --lr 1e-5 \
  --epochs 1 $VLLM

# A2. Controlled variation = reward design. Everything identical except --reward.
for R in starter process; do
  python train_grpo.py --name A2_reward_${R} --prompt-variant fewshot --lora qv_r8 --reward $R \
    --num-generations 8 --prompts-per-step 8 --max-completion-length 128 --beta 0.02 --lr 2e-5 \
    --max-steps 150 --seed 42 $VLLM
done

# A3. LoRA placement ablation (qv_r8 is A2_reward_process). Same settings otherwise.
for L in qkvo_r7 qvdown_r4; do
  python train_grpo.py --name A3_lora_${L} --prompt-variant fewshot --lora $L --reward process \
    --num-generations 8 --prompts-per-step 8 --max-completion-length 128 --beta 0.02 --lr 2e-5 \
    --max-steps 150 --seed 42 $VLLM
done

python plot_runs.py runs/A1_starter runs/A2_reward_starter runs/A2_reward_process \
  runs/A3_lora_qkvo_r7 runs/A3_lora_qvdown_r4 --out figs/A

# A4 (12/13, after B fixes the final config): GRPO-only = final config WITHOUT the SFT warm start
# python train_grpo.py --name A4_grpo_only --lora <final lora> --reward process ... --epochs <same as final>
