"""Training-reward / validation plots and a results table for the report.

  python plot_runs.py runs/A_starter runs/B_sft_grpo --out figs
"""
import argparse
import json
from pathlib import Path


def smooth(xs, k=10):
    out, s = [], []
    for x in xs:
        s.append(x)
        s = s[-k:]
        out.append(sum(s) / len(s))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="figs")
    ap.add_argument("--smooth", type=int, default=10)
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Path(args.out).mkdir(exist_ok=True)
    keys = [("reward", "total training reward"),
            ("rewards/accuracy_reward/mean", "training accuracy reward"),
            ("frac_reward_zero_std", "fraction of groups with zero reward std"),
            ("completions/mean_length", "mean completion length"),
            ("kl", "KL to reference")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.ravel()
    table = []
    for run in args.runs:
        run = Path(run)
        name = run.name
        hist = json.load(open(run / "log_history.json")) if (run / "log_history.json").exists() else []
        for ax, (k, title) in zip(axes, keys):
            pts = [(h["step"], h[k]) for h in hist if k in h]
            if pts:
                ax.plot([p[0] for p in pts], smooth([p[1] for p in pts], args.smooth), label=name)
            ax.set_title(title)
            ax.set_xlabel("step")
        val = [json.loads(l) for l in open(run / "val_log.jsonl")] if (run / "val_log.jsonl").exists() else []
        if val:
            axes[5].plot([v["step"] for v in val], [v["overall"] for v in val], marker="o", label=name)
            best = max(val, key=lambda v: v["overall"])
            cfg = json.load(open(run / "run_config.json"))
            table.append((name, cfg.get("lora"), cfg.get("trainable_params"), cfg.get("gpu"),
                          cfg.get("train_minutes"), best["step"], best["overall"],
                          best.get("diff/easy"), best.get("diff/medium"), best.get("diff/hard")))
        axes[5].set_title("validation accuracy (greedy)")
        axes[5].set_xlabel("step")
    for ax in axes:
        if ax.lines:
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(Path(args.out) / "training_curves.png", dpi=150)
    print(f"saved {Path(args.out) / 'training_curves.png'}")

    hdr = "| run | LoRA | params | GPU | train min | best step | val | easy | medium | hard |"
    lines = [hdr, "|" + "---|" * 10]
    lines += ["| " + " | ".join(str(x) for x in row) + " |" for row in table]
    md = "\n".join(lines)
    (Path(args.out) / "results_table.md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
