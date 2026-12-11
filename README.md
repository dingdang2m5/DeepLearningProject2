# Arithmetic RLVR: Qwen2.5-0.5B-Instruct + LoRA + GRPO

分工与优化思路见 [PLAN.md](PLAN.md)。

## 文件
| 文件 | 作用 |
|---|---|
| `common.py` | **唯一共享的定义**：数据加载、固定 prompt 模板、固定 parser、reward 函数、LoRA 预设、生成和打分。prompt 冻结后两人都不要再改 |
| `evaluate.py` | 在验证集上做贪心评测，输出总体、各难度、各题型准确率，以及"缺 FINAL 行"和"被截断"的比例，逐条结果写入 jsonl |
| `sft.py` | 可选的 SFT 热启动：`--data rft`（拒绝采样，合规性最干净）或 `--data program`（程序生成推理轨迹，先问 TA） |
| `train_grpo.py` | TRL GRPO。每 `--eval-steps` 步评测一次验证集，自动保存 `best/`，记录 `log_history.json` |
| `predict.py` | **提交用的推理脚本**：贪心、128 token、固定模板（从 adapter 的 run_config.json 读取）、固定 parser，生成 `submission.csv` |
| `plot_runs.py` | 画 reward 曲线和验证准确率曲线，生成报告用的结果表 |
| `run_A.sh` / `run_B.sh` | 两位成员各自要跑的命令 |

## 环境
```bash
pip install -r requirements.txt
```
有 CUDA 的话，可以加装 vLLM 来加速 GRPO 的生成，之后运行时先 `export VLLM=--use-vllm`：
```bash
pip install vllm
```
比赛数据不在仓库里（公开仓库不能再分发 Kaggle 数据）。请先下载，再解压到 `nyu-dl-f26-project-2/`：
```bash
kaggle competitions download -c nyu-dl-f26-project-2 && unzip nyu-dl-f26-project-2.zip -d nyu-dl-f26-project-2
```
也可以设置环境变量 `DATA_DIR` 指向数据所在的目录。

已用 transformers 5.27、trl 1.20、peft 0.22 在本地完成冒烟测试。旧版 TRL 不认识的参数会被自动忽略，并打印提示。

## 已经测到的结果（验证集 300 题，冻结的 base 模型，贪心解码）
| prompt | overall | easy | medium | hard | `(a-b)*c` | `a*b-c` | 缺 FINAL 行 |
|---|---|---|---|---|---|---|---|
| bare（只要求最后一行写 FINAL） | 46.3% | 97% | 40% | 2% | 4% | 0% | 1.7% |
| plain（system prompt，无示例） | 10.3% | 20% | 4% | 7% | 4% | 10% | 63% |
| **fewshot（4 个拆分示例）** | **91.0%** | 100% | 98% | 75% | 84% | 66% | 0% |

结论：只换固定的 few-shot 模板，base 模型就有 91%。**剩下 27 个错误基本都在 hard 题**，错误类型包括：
- 整十乘法算错：`66*70` 写成 4680；
- 四位数加法算错：`4410+189` 写成 4609；
- 减法两边写反：写成 `50 - 3800`；
- 拆分写错：`47*7` 拆成 `47*10+7*7`。

GRPO 和过程奖励要解决的就是这些错误。（以上数据在 Apple MPS 上用 fp32 测得，在 GPU 上用 bf16 重新测一次，数值可能有约 1% 的差异，报告里请用 GPU 上的数字。）

## 约定
- 所有输出都写到 `runs/<name>/`：`run_config.json` 记录全部超参、参数量、GPU 和训练时长，`val_log.jsonl` 是验证曲线，`best/` 是最佳 adapter。
- 只按**验证集**准确率选模型；public LB 只有 180 题，不能拿来选。
- 如果课程给的 starter 代码自带 parser 或 prompt，要把它的 parser 原样复制进 `common.parse_final`，确保我们的评测和 Kaggle 的计分一致。
- 最终提交时：`cp -r runs/FINAL/best final_adapter`，然后运行：
  ```bash
  python predict.py --adapter final_adapter --out submission.csv
  ```
