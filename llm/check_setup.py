"""Check the setup: library versions, the laptop GPU, and that the model downloads and answers."""
import time

import peft
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

print("torch", torch.__version__, "| transformers", transformers.__version__, "| peft", peft.__version__)
print("Apple GPU (MPS) available:", torch.backends.mps.is_available())

t = time.time()
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to("mps")
print(f"model loaded in {time.time() - t:.1f}s, {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M parameters")

msgs = [{"role": "user", "content": "What is 347 * 829? Reply with just the number."}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to("mps")
t = time.time()
out = model.generate(**ids, max_new_tokens=20, do_sample=False)
print(f"answer: {tok.decode(out[0, ids['input_ids'].shape[1]:], skip_special_tokens=True)!r}  ({time.time() - t:.1f}s)  real answer: {347 * 829}")
