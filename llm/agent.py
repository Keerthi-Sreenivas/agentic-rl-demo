"""
The agent loop for a REAL LLM (Qwen2.5-0.5B-Instruct). Same game as ../env.py:
the model gets arithmetic questions, may call a calculator, and is scored at the end.

How the model uses the tool (it only sees text, so the tool call is text too):
    <calc>347 * 829</calc>        -> we run the calculator and send back the result
    <answer>287663</answer>       -> the final answer; the episode ends

Used by train_grpo.py (training), evaluate.py (scoring) and serve.py (the chat app).
"""
import ast
import operator
import random
import re

import torch

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_DIR = "trained-adapter"
MAX_TURNS = 3
TOOL_COST = 0.1

SYSTEM_PROMPT = (
    "You are a helpful assistant with a calculator tool.\n"
    "To use the calculator, write <calc>EXPRESSION</calc> and stop. You will receive the result.\n"
    "When you know the final answer to a math question, write it as <answer>NUMBER</answer>.\n"
    "Examples of the format:\n"
    "  <calc>12 * 34</calc>\n"
    "  <answer>408</answer>"
)

CALC_RE = re.compile(r"<calc>(.*?)</calc>", re.S)
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.S)
STOP_STRINGS = ["</calc>", "</answer>"]


# ---------------- questions (same mix as the toy) ----------------

def make_question(rng, difficulty=None):
    difficulty = difficulty or rng.choice(["easy", "hard"])
    if difficulty == "easy":
        a, b = rng.randint(1, 9), rng.randint(1, 9)
        return {"difficulty": "easy", "text": f"What is {a} + {b}?", "answer": a + b}
    a, b = rng.randint(100, 999), rng.randint(100, 999)
    return {"difficulty": "hard", "text": f"What is {a} * {b}?", "answer": a * b}


# ---------------- the tool ----------------

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.USub: operator.neg, ast.UAdd: operator.pos}


def calculator(expr):
    """A safe calculator: numbers and + - * / ( ) only. Never runs arbitrary code."""
    expr = expr.split("=")[0]  # "12 * 34 = 400" -> "12 * 34": ignore the model's own guess
    expr = expr.replace("×", "*").replace("÷", "/").replace(",", "").strip()

    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError("unsupported")

    try:
        value = ev(ast.parse(expr, mode="eval").body)
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        return str(value)
    except Exception:
        return "error: the calculator understands numbers and + - * / ( ) only"


def parse_number(text):
    try:
        return float(text.replace(",", "").replace(" ", "").strip())
    except ValueError:
        return None


def score(final_answer, true_answer, tool_calls):
    """+1 for a right answer, minus 0.1 per calculator call. Same rule as the toy."""
    n = parse_number(final_answer) if final_answer is not None else None
    correct = n is not None and abs(n - true_answer) < 1e-6
    return (1.0 if correct else 0.0) - TOOL_COST * tool_calls, correct


# ---------------- generation ----------------

def generate_batch(model, tok, conversations, sample=True, temperature=1.0, max_new_tokens=64):
    """Generate one assistant turn for many conversations at once.
    Returns, per conversation, (prompt_ids, generated_ids, text)."""
    prompts = [tok.apply_chat_template(c, add_generation_prompt=True, tokenize=False) for c in conversations]
    tok.padding_side = "left"
    enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=sample,
            temperature=temperature if sample else None, top_p=1.0 if sample else None, top_k=0 if sample else None,
            stop_strings=STOP_STRINGS, tokenizer=tok, pad_token_id=tok.pad_token_id,
        )
    results = []
    plen = enc["input_ids"].shape[1]
    stop_ids = {tok.pad_token_id, tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    for i in range(len(conversations)):
        prompt_ids = enc["input_ids"][i][enc["attention_mask"][i].bool()].tolist()
        gen = out[i, plen:].tolist()
        cut = len(gen)
        for j, t in enumerate(gen):
            if t in stop_ids:
                cut = j + 1  # keep the end token so the model learns to stop
                break
        gen = gen[:cut]
        text = tok.decode(gen, skip_special_tokens=True)
        results.append((prompt_ids, gen, text))
    return results


def run_episodes(model, tok, questions, sample=True, temperature=1.0):
    """Play many episodes at once, turn by turn, like rollout() in ../env.py."""
    eps = [{"q": q, "conv": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": q["text"]}],
            "segments": [], "tool_calls": 0, "final": None, "done": False, "steps": []} for q in questions]
    for _ in range(MAX_TURNS):
        active = [e for e in eps if not e["done"]]
        if not active:
            break
        outs = generate_batch(model, tok, [e["conv"] for e in active], sample=sample, temperature=temperature)
        for e, (p_ids, g_ids, text) in zip(active, outs):
            e["segments"].append((p_ids, g_ids))
            e["conv"].append({"role": "assistant", "content": text})
            calc, ans = CALC_RE.search(text), ANSWER_RE.search(text)
            if calc and (not ans or calc.start() < ans.start()):
                result = calculator(calc.group(1))
                e["tool_calls"] += 1
                e["conv"].append({"role": "tool", "content": result})
                e["steps"].append(("calc", calc.group(1).strip(), result))
            else:
                e["final"] = ans.group(1).strip() if ans else None
                e["steps"].append(("answer", e["final"], text))
                e["done"] = True
    for e in eps:
        e["reward"], e["correct"] = score(e["final"], e["q"]["answer"], e["tool_calls"])
    return eps


def load_model(device="mps", adapter=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(device)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).to(device)
    model.eval()
    return model, tok
