"""
Turn run-traced/trajectories.json into one self-contained page: trajectories.html.
Double-click the result to open it; no server needed.

    .venv/bin/python build_viewer.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
data = json.load(open(os.path.join(HERE, "run-traced", "trajectories.json")))
template = open(os.path.join(HERE, "static", "trajectories_template.html")).read()
# "</" inside JSON would end the <script> tag early, so escape it
blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
out = os.path.join(HERE, "trajectories.html")
open(out, "w").write(template.replace("/*DATA*/null", blob))
eps = sum(len(g["tries"]) for s in data["steps"] for g in s["groups"])
print(f"wrote {out}: {len(data['steps'])} steps, {eps} trajectories, {os.path.getsize(out) / 1e6:.1f} MB")
