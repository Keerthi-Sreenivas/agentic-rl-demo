"""
Collect the Qwen results into results.js so index.html can show them.
(Browsers block a page opened from disk from reading .json files, but a <script> file loads fine.)

Reads, if present:
  ../llm/trained-adapter/training_log.json    written by train_grpo.py
  eval-untrained.txt                          output of: evaluate.py > ../qwen-deck/eval-untrained.txt
  eval-trained.txt                            output of: evaluate.py trained-adapter > ../qwen-deck/eval-trained.txt

Run with any Python 3:  python3 make_results.py
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOG = HERE.parent / "llm" / "trained-adapter" / "training_log.json"
LINE = re.compile(r"^\s*(easy|hard): right (\d+)%\s+calculator calls/question ([\d.]+)\s+"
                  r"used <answer> (\d+)%\s+avg reward ([+-]?[\d.]+)", re.M)


def read_eval(path):
    if not path.exists():
        return None
    out = {}
    for d, right, calc, tag, reward in LINE.findall(path.read_text(errors="replace")):
        out[d] = {"right": int(right) / 100, "calc_per_q": float(calc),
                  "used_answer_tag": int(tag) / 100, "reward": float(reward)}
    return out or None


results = {
    "log": json.loads(LOG.read_text()) if LOG.exists() else [],
    "eval": {"untrained": read_eval(HERE / "eval-untrained.txt"),
             "trained": read_eval(HERE / "eval-trained.txt")},
}
(HERE / "results.js").write_text("window.QWEN_RESULTS = " + json.dumps(results, indent=1) + ";\n")
print(f"results.js written: {len(results['log'])} training steps, "
      f"untrained eval {'found' if results['eval']['untrained'] else 'missing'}, "
      f"trained eval {'found' if results['eval']['trained'] else 'missing'}")
