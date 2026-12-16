"""
Score the untrained and trained model on the same 100 test questions (answering greedily),
print a side-by-side table, and save eval_results.json for the chat app's sidebar.

    .venv/bin/python compare.py
"""
import json
import time

from agent import ADAPTER_DIR, load_model
from evaluate import evaluate

model, tok = load_model(adapter=ADAPTER_DIR)
results, samples = {}, {}
for name in ("untrained", "trained"):
    t = time.time()
    if name == "untrained":
        with model.disable_adapter():
            results[name], samples[name] = evaluate(model, tok, show=6)
    else:
        results[name], samples[name] = evaluate(model, tok, show=6)
    print(f"{name} scored in {time.time() - t:.0f}s")

print(f"\n{'':24}{'untrained':>12}{'trained':>12}")
for d in ("easy", "hard"):
    for key, label in (("right", "right"), ("calc_per_q", "calculator calls"), ("used_answer_tag", "used <answer>"),
                       ("reward", "avg reward")):
        u, t = results["untrained"][d][key], results["trained"][d][key]
        f = (lambda x: f"{x:.0%}") if key in ("right", "used_answer_tag") else (lambda x: f"{x:+.2f}" if key == "reward" else f"{x:.2f}")
        print(f"{d + ' · ' + label:24}{f(u):>12}{f(t):>12}")

for name in ("untrained", "trained"):
    print(f"\n--- {name}: sample answers ---")
    for e in samples[name][:4]:
        print("Q:", e["q"]["text"], "| true", e["q"]["answer"], "| reward", round(e["reward"], 2))
        for m in e["conv"][2:]:
            print(f"   [{m['role']}] {m['content'][:120]!r}")

json.dump(results, open("eval_results.json", "w"), indent=1)
print("\nsaved eval_results.json")
