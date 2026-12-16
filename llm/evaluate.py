"""
Score a model on 100 fixed questions (50 easy, 50 hard), answering greedily.

    .venv/bin/python evaluate.py                  -> untrained Qwen
    .venv/bin/python evaluate.py trained-adapter  -> after GRPO training
"""
import random
import sys
import time

from agent import load_model, make_question, run_episodes


def evaluate(model, tok, n=100, seed=1234, show=4):
    rng = random.Random(seed)
    qs = [make_question(rng, "easy" if i % 2 == 0 else "hard") for i in range(n)]
    eps = []
    for i in range(0, n, 25):
        eps += run_episodes(model, tok, qs[i:i + 25], sample=False)
    report = {}
    for d in ("easy", "hard"):
        es = [e for e in eps if e["q"]["difficulty"] == d]
        report[d] = {
            "right": sum(e["correct"] for e in es) / len(es),
            "calc_per_q": sum(e["tool_calls"] for e in es) / len(es),
            "used_answer_tag": sum(e["final"] is not None for e in es) / len(es),
            "reward": sum(e["reward"] for e in es) / len(es),
        }
    return report, eps[:show]


if __name__ == "__main__":
    adapter = sys.argv[1] if len(sys.argv) > 1 else None
    model, tok = load_model(adapter=adapter)
    t = time.time()
    report, samples = evaluate(model, tok)
    print(f"model: {'trained (' + adapter + ')' if adapter else 'untrained'}   ({time.time() - t:.0f}s)")
    for d, r in report.items():
        print(f"  {d}: right {r['right']:.0%}  calculator calls/question {r['calc_per_q']:.2f}  "
              f"used <answer> {r['used_answer_tag']:.0%}  avg reward {r['reward']:+.2f}")
    for e in samples:
        print("\nQ:", e["q"]["text"], "| true:", e["q"]["answer"], "| reward", round(e["reward"], 2))
        for m in e["conv"][2:]:
            print(f"   [{m['role']}] {m['content'][:160]!r}")
