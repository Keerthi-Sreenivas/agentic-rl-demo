"""
THE LEARNER  (owner: Person B)

A policy (the agent's habits) plus GRPO, the reinforcement-learning recipe used to train
reasoning and agent LLMs. GRPO = Group Relative Policy Optimization:
  1. Give the SAME question to the agent G times (a "group").
  2. Score every attempt with the reward.
  3. Advantage = how much better than the group's average this attempt did.
  4. Make the actions in above-average attempts more likely, below-average less likely.
     Every action in the episode shares the final score (that is "credit assignment").

Run:  python3 train.py
Experiments:
      python3 train.py --tool-cost 1.5    (tools get expensive)
      python3 train.py --hack             (reward tool use directly: reward hacking)
      python3 train.py --group 1          (no group to compare against)
Standard library only, runs in seconds on a laptop.
"""
import argparse
import math
import random

from env import ACTIONS, make_question, rollout


class Policy:
    """A table of preference scores: state -> one score per action.
    Softmax turns scores into probabilities. A real LLM agent replaces this table
    with a neural network, but the update rule below is the same idea."""

    def __init__(self):
        self.logits = {(d, h): [0.0, 0.0] for d in ("easy", "hard") for h in (False, True)}

    def probs(self, state):
        z = self.logits[state]
        m = max(z)
        e = [math.exp(x - m) for x in z]
        return [x / sum(e) for x in e]

    def act(self, state, rng):
        return 0 if rng.random() < self.probs(state)[0] else 1

    def best(self, state):
        p = self.probs(state)
        return 0 if p[0] >= p[1] else 1


def evaluate(policy, cfg, n=2000, seed=123):
    rng = random.Random(seed)
    stats = {"easy": [0, 0, 0.0, 0], "hard": [0, 0, 0.0, 0]}  # count, correct, reward, calls
    for _ in range(n):
        q = make_question(rng)
        out = rollout(policy, q, rng, cfg)
        s = stats[q["difficulty"]]
        s[0] += 1
        s[1] += out["correct"]
        s[2] += out["reward"]
        s[3] += out["tool_calls"]
    return {d: (s[1] / s[0], s[2] / s[0], s[3] / s[0]) for d, s in stats.items()}


def print_eval(policy, cfg, label):
    ev = evaluate(policy, cfg)
    print(f"\n== {label} ==")
    for d in ("easy", "hard"):
        acc, rew, calls = ev[d]
        print(f"  {d:4}: accuracy {acc:5.1%}   avg reward {rew:+.2f}   tool calls/episode {calls:.2f}")
    print("  policy: P(call calculator | state)")
    for d in ("easy", "hard"):
        for h in (False, True):
            tag = "has tool result" if h else "no tool result "
            print(f"    {d:4} / {tag}: {policy.probs((d, h))[1]:5.1%}")


def train(cfg):
    rng = random.Random(cfg.seed)
    policy = Policy()
    print_eval(policy, cfg, "BEFORE training (coin-flip habits)")

    for it in range(1, cfg.iters + 1):
        update = {s: [0.0, 0.0] for s in policy.logits}
        batch_rewards = []
        for _ in range(cfg.batch):
            q = make_question(rng)
            group = [rollout(policy, q, rng, cfg) for _ in range(cfg.group)]
            rewards = [g["reward"] for g in group]
            mean = sum(rewards) / len(rewards)
            std = (sum((r - mean) ** 2 for r in rewards) / len(rewards)) ** 0.5
            batch_rewards += rewards
            for g in group:
                advantage = (g["reward"] - mean) / (std + 1e-6)  # 0 if the whole group scored the same
                for state, a in g["steps"]:
                    p = policy.probs(state)
                    for k in range(len(ACTIONS)):
                        # gradient of log-probability of the action taken, for a softmax policy
                        update[state][k] += advantage * ((1.0 if k == a else 0.0) - p[k])
        n = cfg.batch * cfg.group
        for s in policy.logits:
            for k in range(len(ACTIONS)):
                policy.logits[s][k] += cfg.lr * update[s][k] / n * cfg.group
        if it % (cfg.iters // 10) == 0:
            avg = sum(batch_rewards) / len(batch_rewards)
            print(f"  iter {it:4}  avg reward {avg:+.3f}   "
                  f"P(calc | hard) {policy.probs(('hard', False))[1]:5.1%}   "
                  f"P(calc | easy) {policy.probs(('easy', False))[1]:5.1%}")

    print_eval(policy, cfg, "AFTER training")
    print("\n== Sample episodes from the trained agent ==")
    demo_rng = random.Random(7)
    for _ in range(4):
        for line in rollout(policy, make_question(demo_rng), demo_rng, cfg)["transcript"]:
            print(line)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--batch", type=int, default=16, help="questions per update")
    ap.add_argument("--group", type=int, default=8, help="attempts per question (the G in GRPO)")
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--tool-cost", type=float, default=0.1)
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--hack", action="store_true", help="add +0.5 reward per tool call")
    ap.add_argument("--seed", type=int, default=0)
    train(ap.parse_args())
