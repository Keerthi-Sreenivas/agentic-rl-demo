"""
GRPO on a real LLM, written out by hand so it lines up with ../train.py.

Each training step:
  1. Pick 8 questions. Let the model play each one 8 times (a group), using the calculator if it wants.
  2. Score every episode: +1 right answer, -0.1 per calculator call.
  3. Advantage = (score - group average) / group spread. Same formula as the toy.
  4. Push up the probability of every token the model wrote in above-average episodes,
     push it down in below-average ones.

Instead of changing all 494M weights we train a small LoRA "adapter" (a few million extra weights
added on top). The untrained model is the same model with the adapter switched off.

    .venv/bin/python train_grpo.py --probe     one batch, show how varied the scores are
    .venv/bin/python train_grpo.py             train, saving to trained-adapter/
"""
import argparse
import json
import random
import time

import torch
from peft import LoraConfig, get_peft_model

from agent import ADAPTER_DIR, load_model, make_question, run_episodes


def token_logprobs(model, tok, segments, device):
    """Log-probability of each generated token, given its prompt. segments: list of (prompt_ids, gen_ids)."""
    seqs = [p + g for p, g in segments]
    L = max(len(s) for s in seqs)
    pad = tok.pad_token_id
    ids = torch.tensor([s + [pad] * (L - len(s)) for s in seqs], device=device)
    att = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs], device=device)
    logits = model(input_ids=ids, attention_mask=att).logits
    out = []
    for i, (p, g) in enumerate(segments):
        lg = logits[i, len(p) - 1:len(p) - 1 + len(g)].float()
        tgt = torch.tensor(g, device=device)
        out.append(torch.log_softmax(lg, -1).gather(1, tgt[:, None]).squeeze(1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--questions", type=int, default=8, help="questions per step")
    ap.add_argument("--group", type=int, default=8, help="tries per question (the G in GRPO)")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--micro", type=int, default=8, help="segments per backward pass (memory)")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=ADAPTER_DIR, help="folder for the trained adapter")
    ap.add_argument("--trace", default=None, help="save every episode to this JSON file")
    args = ap.parse_args()
    trace = {"config": vars(args), "steps": []}
    PROBES = [{"difficulty": "hard", "text": "What is 347 * 829?", "answer": 347 * 829},
              {"difficulty": "easy", "text": "What is 6 + 7?", "answer": 13},
              {"difficulty": "hard", "text": "What is 912 * 455?", "answer": 912 * 455},
              {"difficulty": "easy", "text": "What is 3 + 5?", "answer": 8}]

    def ep_record(e, adv=None):
        return {"q": e["q"]["text"], "difficulty": e["q"]["difficulty"], "truth": e["q"]["answer"],
                "messages": [{"role": m["role"], "content": m["content"]} for m in e["conv"][2:]],
                "final": e["final"], "correct": bool(e["correct"]), "tool_calls": e["tool_calls"],
                "reward": round(e["reward"], 3), "advantage": None if adv is None else round(adv, 3)}

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    model, tok = load_model()
    device = model.device
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                             "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    log = []
    if args.trace:
        model.eval()
        trace["before"] = [ep_record(e) for e in run_episodes(model, tok, PROBES, sample=False)]

    for step in range(1, (1 if args.probe else args.steps) + 1):
        t0 = time.time()
        qs = [make_question(rng) for _ in range(args.questions)]
        model.eval()
        eps = run_episodes(model, tok, [q for q in qs for _ in range(args.group)], sample=True,
                           temperature=args.temperature)
        t_gen = time.time() - t0

        # ---- group-relative advantages ----
        weighted = []  # (segment, advantage)
        useful_groups = 0
        step_groups = []
        for gi in range(args.questions):
            group = eps[gi * args.group:(gi + 1) * args.group]
            r = torch.tensor([e["reward"] for e in group])
            if r.std() < 1e-6:
                # everyone scored the same: nothing to learn from this group
                step_groups.append({"mean": round(r.mean().item(), 3), "signal": False,
                                    "tries": [ep_record(e, 0.0) for e in group]})
                continue
            useful_groups += 1
            adv = (r - r.mean()) / (r.std(unbiased=False) + 1e-6)
            step_groups.append({"mean": round(r.mean().item(), 3), "signal": True,
                                "tries": [ep_record(e, a) for e, a in zip(group, adv.tolist())]})
            for e, a in zip(group, adv.tolist()):
                for seg in e["segments"]:
                    if seg[1]:
                        weighted.append((seg, a))

        # ---- policy-gradient update ----
        loss_val = 0.0
        if weighted and not args.probe:
            model.train()
            n_tok = sum(len(s[1]) for s, _ in weighted)
            opt.zero_grad()
            for i in range(0, len(weighted), args.micro):
                chunk = weighted[i:i + args.micro]
                lps = token_logprobs(model, tok, [s for s, _ in chunk], device)
                loss = -sum((lp * a).sum() for lp, (_, a) in zip(lps, chunk)) / n_tok
                loss.backward()
                loss_val += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        # ---- report ----
        def stat(d, key):
            es = [e for e in eps if e["q"]["difficulty"] == d]
            return sum(float(e[key]) for e in es) / max(1, len(es))
        row = {"step": step, "reward": sum(e["reward"] for e in eps) / len(eps),
               "right_easy": stat("easy", "correct"), "right_hard": stat("hard", "correct"),
               "calc_easy": stat("easy", "tool_calls"), "calc_hard": stat("hard", "tool_calls"),
               "answer_tag": sum(e["final"] is not None for e in eps) / len(eps),
               "useful_groups": useful_groups, "secs": round(time.time() - t0, 1), "gen_secs": round(t_gen, 1)}
        log.append(row)
        if args.trace:
            model.eval()
            probes = run_episodes(model, tok, PROBES, sample=False)  # greedy answers after this step's update
            trace["steps"].append({**row, "groups": step_groups, "probes": [ep_record(e) for e in probes]})
            if step % 5 == 0 or step == args.steps:
                json.dump(trace, open(args.trace, "w"))
        print(f"step {step:3}  reward {row['reward']:+.2f}  right easy {row['right_easy']:.0%} hard {row['right_hard']:.0%}  "
              f"calc/q easy {row['calc_easy']:.2f} hard {row['calc_hard']:.2f}  <answer> {row['answer_tag']:.0%}  "
              f"groups with signal {useful_groups}/{args.questions}  {row['secs']}s", flush=True)
        if args.probe:
            from collections import Counter
            print("reward counts:", Counter(round(e["reward"], 2) for e in eps))
            for e in eps[:: args.group][:4]:
                print("  ", e["q"]["text"], "->", [m["content"][:80] for m in e["conv"][2:]])
        elif step % 10 == 0 or step == args.steps:
            model.save_pretrained(args.out)
            json.dump(log, open(f"{args.out}/training_log.json", "w"), indent=1)
            print(f"  saved {args.out}/", flush=True)


if __name__ == "__main__":
    main()
