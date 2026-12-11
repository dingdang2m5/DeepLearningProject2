#!/usr/bin/env bash
# Member B: SFT warm start -> GRPO -> final model -> submission.
set -euo pipefail
cd "$(dirname "$0")"
VLLM=${VLLM:-}            # export VLLM=--use-vllm if vllm is installed (CUDA only)
LORA=${LORA:-qv_r8}       # switch to A's best preset (e.g. qkvo_r7) once A3 is done
SFT=${SFT:-rft}           # rft (cleanest) or program (only if the TA allows it)

# B1. SFT warm start (~10-20 min). Prints SFT-only validation accuracy.
python sft.py --data $SFT --lora $LORA --prompt-variant fewshot --epochs 2 --lr 2e-4 \
  --batch-size 16 --micro-batch 8 --out runs/B1_sft_${SFT}_${LORA}

# B2. SFT -> GRPO main line
python train_grpo.py --name B2_sft_grpo --init-adapter runs/B1_sft_${SFT}_${LORA} \
  --reward process --num-generations 8 --prompts-per-step 8 --max-completion-length 128 \
  --beta 0.02 --lr 2e-5 --epochs 1 $VLLM

# B3. Small sweep (short runs). Easy questions are ~100% already, so up-weight hard ones.
python train_grpo.py --name B3_lr1e-5_hard2 --init-adapter runs/B1_sft_${SFT}_${LORA} \
  --reward process --num-generations 8 --max-completion-length 128 --beta 0.02 --lr 1e-5 \
  --easy-weight 0.3 --hard-weight 2 --max-steps 150 $VLLM
python train_grpo.py --name B3_lr3e-5_hard2 --init-adapter runs/B1_sft_${SFT}_${LORA} \
  --reward process --num-generations 8 --max-completion-length 128 --beta 0.02 --lr 3e-5 \
  --easy-weight 0.3 --hard-weight 2 --max-steps 150 $VLLM
python train_grpo.py --name B3_temp0.8_beta0 --init-adapter runs/B1_sft_${SFT}_${LORA} \
  --reward process --num-generations 8 --max-completion-length 128 --beta 0.0 --lr 2e-5 \
  --temperature 0.8 --easy-weight 0.3 --hard-weight 2 --max-steps 150 $VLLM

python plot_runs.py runs/B2_sft_grpo runs/B3_* --out figs/B

# B4 (12/12 night). Final long run with the best settings from A + B3, e.g.:
# python train_grpo.py --name FINAL --init-adapter runs/B1_sft_${SFT}_${LORA} --reward process \
#   --num-generations 8 --max-completion-length 128 --beta 0.02 --lr 2e-5 \
#   --easy-weight 0.3 --hard-weight 2 --epochs 2 --save-steps 25 $VLLM
# python evaluate.py --adapter runs/FINAL/best
# cp -r runs/FINAL/best final_adapter
# python predict.py --adapter final_adapter --out submission.csv
