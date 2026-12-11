"""Shared code for both team members. DO NOT change the prompt / parser after the
prompt is frozen (step 0 of PLAN.md) -- every run and the final submission must use
exactly the same template and parser.

Pure-python parts (prompt, parser, rewards, traces) import no torch, so they can be
unit-tested anywhere. Model helpers import torch lazily.
"""
from __future__ import annotations

import ast
import csv
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "nyu-dl-f26-project-2"))
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_NEW_TOKENS = 128          # competition limit
PARAM_LIMIT = 1_000_000       # competition limit

# --------------------------------------------------------------------------- data

def load_split(split: str) -> list[dict]:
    """split in {train, validation, test}. Returns list of dicts with
    id, expression, difficulty, pattern and (if available) answer:int."""
    with open(DATA_DIR / f"{split}.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["pattern"] = pattern_of(r["expression"])
        if r.get("answer") not in (None, ""):
            r["answer"] = int(r["answer"])
        else:
            r.pop("answer", None)
    return rows


def pattern_of(expr: str) -> str:
    """'66 * 78 - 26' -> 'a*b-c'. Used only for analysis, never in the prompt."""
    return _pattern(expr)


def _pattern(expr: str) -> str:
    names = iter("abcdef")
    return re.sub(r"\d+", lambda m: next(names), expr.replace(" ", ""))


# ------------------------------------------------------------------------ prompts
# A prompt variant = system prompt + optional few-shot turns. The variant name is
# stored in every run's run_config.json so eval / predict always reuse it.
# Few-shot numbers are made up (checked not to appear in train/val/test).

SYSTEM_PROMPT = (
    "You are a careful arithmetic solver. Solve the expression step by step, one "
    "operation per line, following the order of operations. Multiply a number by a "
    "two-digit number by splitting it into tens and ones. End with a separate line "
    "'FINAL: <integer>'."
)

FEWSHOT = [
    ("47 + 38", "47 + 38 = 85\nFINAL: 85"),
    ("36 + 7 * 8", "7 * 8 = 56\n36 + 56 = 92\nFINAL: 92"),
    ("(43 - 17) * 6", "43 - 17 = 26\n26 * 6 = 20 * 6 + 6 * 6 = 120 + 36 = 156\nFINAL: 156"),
    ("57 * 34 - 21", "57 * 34 = 57 * 30 + 57 * 4 = 1710 + 228 = 1938\n1938 - 21 = 1917\nFINAL: 1917"),
]


def user_msg(expr: str) -> str:
    return f"Compute: {expr}"


def build_messages(expr: str, variant: str = "fewshot") -> list[dict]:
    """Fixed prompt template. Depends ONLY on the expression (never id/difficulty)."""
    if variant == "plain":
        return [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg(expr)}]
    if variant == "fewshot":
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
        for q, a in FEWSHOT:
            msgs += [{"role": "user", "content": user_msg(q)},
                     {"role": "assistant", "content": a}]
        msgs.append({"role": "user", "content": user_msg(expr)})
        return msgs
    if variant == "bare":  # what an un-engineered baseline would look like
        return [{"role": "user", "content":
                 f"{expr}\nGive the answer on a final line as 'FINAL: <integer>'."}]
    raise ValueError(f"unknown prompt variant {variant}")


PROMPT_VARIANTS = ["bare", "plain", "fewshot"]

# ------------------------------------------------------------------------- parser
# Fixed answer parser: the integer on the LAST line that starts with 'FINAL:'.
# If the course's starter code ships its own parser, replace this function with it
# verbatim (and re-run eval) so leaderboard numbers match.

_FINAL_RE = re.compile(r"^\s*FINAL:\s*(-?[\d,]+)\s*$", re.MULTILINE)


def parse_final(text: str) -> int | None:
    m = _FINAL_RE.findall(text or "")
    if not m:
        return None
    try:
        return int(m[-1].replace(",", ""))
    except ValueError:
        return None


# ------------------------------------------------------------------------ rewards
# Training-time verifiers (RLVR). Arithmetic here is used ONLY to score samples
# during training -- never at inference time.

_ALLOWED = (ast.Expression, ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Constant,
            ast.UnaryOp, ast.USub)


def safe_eval(expr: str) -> int | None:
    expr = expr.replace("×", "*").replace("x", "*").replace("−", "-").replace(",", "").strip()
    if not expr or not re.fullmatch(r"[\d\s+\-*()]+", expr):
        return None
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None
    if not all(isinstance(n, _ALLOWED) for n in ast.walk(tree)):
        return None
    if any(isinstance(n, ast.Constant) and not isinstance(n.value, int) for n in ast.walk(tree)):
        return None
    try:
        return int(eval(compile(tree, "<e>", "eval"), {"__builtins__": {}}))
    except Exception:
        return None


def equation_stats(text: str) -> tuple[int, int]:
    """Count lines that contain '=' chains and how many are fully correct.
    '66 * 78 = 66 * 70 + 66 * 8 = 4620 + 528 = 5148' is correct iff every
    segment evaluates to the same value."""
    total = correct = 0
    for line in (text or "").splitlines():
        if "=" not in line or line.strip().startswith("FINAL"):
            continue
        segs = [s for s in line.split("=")]
        vals = [safe_eval(s) for s in segs]
        if len(segs) < 2 or any(v is None for v in vals):
            total += 1
            continue
        total += 1
        correct += int(len(set(vals)) == 1)
    return total, correct


def _text(completion) -> str:
    """TRL passes conversational completions as [{'role':'assistant','content':...}]."""
    if isinstance(completion, list):
        return completion[-1]["content"] if completion else ""
    return completion


# Each reward function is logged separately by TRL and the total is their sum.
# starter reward = accuracy_reward + format_reward  (1.0 correct / 0.1 formatted-wrong / 0)

def accuracy_reward(completions, answer, **kw):
    return [1.0 if parse_final(_text(c)) == int(a) else 0.0 for c, a in zip(completions, answer)]


def format_reward(completions, answer, **kw):
    out = []
    for c, a in zip(completions, answer):
        p = parse_final(_text(c))
        out.append(0.1 if (p is not None and p != int(a)) else 0.0)
    return out


def process_reward(completions, answer, expression=None, weight: float = 0.3, **kw):
    """Dense signal: weight * fraction of correct equation lines, but only if the
    trace is grounded (its first equation uses a number from the question) and it
    ends with a FINAL line. Capped at `weight`, so it can never beat a correct answer."""
    out = []
    exprs = expression if expression is not None else [None] * len(completions)
    for c, a, e in zip(completions, answer, exprs):
        t = _text(c)
        total, ok = equation_stats(t)
        if total == 0 or parse_final(t) is None:
            out.append(0.0)
            continue
        if e is not None:
            qnums = set(re.findall(r"\d+", e))
            first = next((l for l in t.splitlines() if "=" in l), "")
            if not (set(re.findall(r"\d+", first.split("=")[0])) & qnums):
                out.append(0.0)
                continue
        if total > 6:  # long rambling traces get no process credit
            out.append(0.0)
            continue
        out.append(weight * ok / total)
    return out


def length_penalty(completions, answer, **kw):
    """-0.1 if there is no FINAL line (typically truncation at max length)."""
    return [-0.1 if parse_final(_text(c)) is None else 0.0 for c in completions]


REWARD_SETS = {
    "starter": [accuracy_reward, format_reward],
    "process": [accuracy_reward, format_reward, process_reward, length_penalty],
}

# ---------------------------------------------------------- programmatic traces
# Used ONLY by sft.py --data program (check with TA that this is allowed).

def _mul_trace(a: int, b: int) -> str:
    """Line for a*b using the fixed decomposition format."""
    if b < 10 and a >= 10:          # 2-digit x 1-digit: split a
        t, o = a // 10 * 10, a % 10
        if o == 0:
            return f"{a} * {b} = {a*b}"
        return f"{a} * {b} = {t} * {b} + {o} * {b} = {t*b} + {o*b} = {a*b}"
    if b >= 10:                      # x 2-digit: split b
        t, o = b // 10 * 10, b % 10
        if o == 0:
            return f"{a} * {b} = {a*b}"
        return f"{a} * {b} = {a} * {t} + {a} * {o} = {a*t} + {a*o} = {a*b}"
    return f"{a} * {b} = {a*b}"


def make_trace(expr: str) -> str:
    n = list(map(int, re.findall(r"\d+", expr)))
    p = _pattern(expr)
    if p == "a+b":
        lines, ans = [f"{n[0]} + {n[1]} = {n[0]+n[1]}"], n[0] + n[1]
    elif p == "a-b":
        lines, ans = [f"{n[0]} - {n[1]} = {n[0]-n[1]}"], n[0] - n[1]
    elif p == "a*b":
        lines, ans = [_mul_trace(n[0], n[1])], n[0] * n[1]
    elif p == "a+b*c":
        m = n[1] * n[2]
        lines, ans = [_mul_trace(n[1], n[2]), f"{n[0]} + {m} = {n[0]+m}"], n[0] + m
    elif p == "(a-b)*c":
        d = n[0] - n[1]
        lines, ans = [f"{n[0]} - {n[1]} = {d}", _mul_trace(d, n[2])], d * n[2]
    elif p == "a*b-c":
        m = n[0] * n[1]
        lines, ans = [_mul_trace(n[0], n[1]), f"{m} - {n[2]} = {m-n[2]}"], m - n[2]
    else:
        raise ValueError(f"unknown pattern {p} for {expr}")
    return "\n".join(lines + [f"FINAL: {ans}"])


# --------------------------------------------------------------------------- LoRA
# name -> (target_modules, r). alpha = 2r. Counts verified for Qwen2.5-0.5B.
LORA_PRESETS = {
    "qv_r8":     (["q_proj", "v_proj"], 8),                                   # 540,672 (starter)
    "qkvo_r7":   (["q_proj", "k_proj", "v_proj", "o_proj"], 7),              # 946,176
    "qvdown_r4": (["q_proj", "v_proj", "down_proj"], 4),                      # 823,296
    "qvupdown_r2": (["q_proj", "v_proj", "up_proj", "down_proj"], 2),          # 688,128
    "mlp_r2":    (["gate_proj", "up_proj", "down_proj"], 2),                  # 829,440
    "all_r1":    (["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], 1),  # 549,888
}


def lora_config(preset: str, dropout: float = 0.0):
    from peft import LoraConfig
    mods, r = LORA_PRESETS[preset]
    return LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=dropout, target_modules=mods,
                      bias="none", task_type="CAUSAL_LM")


def count_trainable(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def assert_param_budget(model) -> int:
    n = count_trainable(model)
    print(f"[params] trainable = {n:,}")
    assert n <= PARAM_LIMIT, f"trainable params {n:,} exceed {PARAM_LIMIT:,}"
    return n


# ------------------------------------------------------------------ model helpers

def pick_device_dtype():
    import torch
    if torch.cuda.is_available():
        dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return "cuda", dt
    if torch.backends.mps.is_available():
        return "mps", torch.float32
    return "cpu", torch.float32


def load_tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(adapter: str | None = None, trainable: bool = False):
    """Base model (+ optional LoRA adapter). Base weights are always frozen."""
    import torch
    from transformers import AutoModelForCausalLM
    device, dtype = pick_device_dtype()
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=dtype).to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable)
    return model


def prompt_text(tok, expr: str, variant: str) -> str:
    return tok.apply_chat_template(build_messages(expr, variant), tokenize=False,
                                   add_generation_prompt=True)


def generate(model, tok, exprs: list[str], variant: str, batch_size: int = 32,
             max_new_tokens: int = MAX_NEW_TOKENS, sample: bool = False,
             temperature: float = 1.0, num_return_sequences: int = 1) -> list[list[str]]:
    """Greedy (default) generation. Returns, per expression, a list of
    num_return_sequences completions. Use generate_with_len for token counts."""
    outs, _ = generate_with_len(model, tok, exprs, variant, batch_size, max_new_tokens,
                                sample, temperature, num_return_sequences)
    return outs


def generate_with_len(model, tok, exprs, variant, batch_size=32, max_new_tokens=MAX_NEW_TOKENS,
                      sample=False, temperature=1.0, num_return_sequences=1):
    import torch
    was_training = model.training
    model.eval()
    use_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = True
    dev = next(model.parameters()).device
    texts, lens = [], []
    for i in range(0, len(exprs), batch_size):
        batch = [prompt_text(tok, e, variant) for e in exprs[i:i + batch_size]]
        enc = tok(batch, return_tensors="pt", padding=True).to(dev)
        kw = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id,
                  num_return_sequences=num_return_sequences)
        if sample:
            kw.update(do_sample=True, temperature=temperature, top_p=1.0, top_k=0)
        else:
            kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        with torch.no_grad():
            out = model.generate(**enc, **kw)
        gen = out[:, enc["input_ids"].shape[1]:]
        dec = tok.batch_decode(gen, skip_special_tokens=True)
        ntok = [int((g != tok.pad_token_id).sum()) for g in gen]
        for j in range(0, len(dec), num_return_sequences):
            texts.append(dec[j:j + num_return_sequences])
            lens.append(ntok[j:j + num_return_sequences])
    model.config.use_cache = use_cache
    if was_training:
        model.train()
    return texts, lens


def score(rows: list[dict], completions: list[str], n_tokens: list[int] | None = None) -> dict:
    """Overall / per-difficulty / per-pattern accuracy + failure diagnostics."""
    from collections import defaultdict
    acc = defaultdict(lambda: [0, 0])
    no_final = trunc = 0
    for i, (r, c) in enumerate(zip(rows, completions)):
        p = parse_final(c)
        ok = int(p is not None and p == r["answer"])
        for k in ("overall", f"diff/{r['difficulty']}", f"pattern/{r['pattern']}"):
            acc[k][0] += ok
            acc[k][1] += 1
        no_final += p is None
        if n_tokens is not None and n_tokens[i] >= MAX_NEW_TOKENS:
            trunc += 1
    res = {k: round(v[0] / v[1], 4) for k, v in sorted(acc.items())}
    res["frac_no_final"] = round(no_final / len(rows), 4)
    if n_tokens is not None:
        res["frac_truncated"] = round(trunc / len(rows), 4)
        res["mean_tokens"] = round(sum(n_tokens) / len(n_tokens), 1)
    return res


def gpu_name() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
        if torch.backends.mps.is_available():
            return "Apple MPS"
    except Exception:
        pass
    return "cpu"


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def read_run_config(adapter_dir: str | None) -> dict:
    if adapter_dir and (Path(adapter_dir) / "run_config.json").exists():
        return json.load(open(Path(adapter_dir) / "run_config.json"))
    if adapter_dir and (Path(adapter_dir).parent / "run_config.json").exists():
        return json.load(open(Path(adapter_dir).parent / "run_config.json"))
    return {}
