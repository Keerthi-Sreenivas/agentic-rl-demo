"""
THE ENVIRONMENT  (owner: Person A)

This file is the "world" the agent lives in: the questions, the tool, and the reward.
In Agentic RL, most of the real design work happens here, not in the learning algorithm.

The agent gets an arithmetic question. Each turn it picks ONE action:
  - "answer"      : reply now. Uses the calculator result if it has one,
                    otherwise guesses from its own "memory".
  - "calculator"  : call a calculator tool, get the exact result, take another turn.

Easy questions (3 + 4): the agent's memory is right 95% of the time.
Hard questions (347 * 829): memory is right only 10% of the time.
Each tool call costs a little reward. Nobody tells the agent any of this.
"""

ACTIONS = ("answer", "calculator")
MEMORY_ACCURACY = {"easy": 0.95, "hard": 0.10}


def make_question(rng):
    if rng.random() < 0.5:
        a, b = rng.randint(1, 9), rng.randint(1, 9)
        return {"difficulty": "easy", "text": f"{a} + {b}", "answer": a + b}
    a, b = rng.randint(100, 999), rng.randint(100, 999)
    return {"difficulty": "hard", "text": f"{a} * {b}", "answer": a * b}


def calculator(text):
    """The tool. In a real agent this would be a web search, a code runner, an API..."""
    a, op, b = text.split()
    return int(a) + int(b) if op == "+" else int(a) * int(b)


def guess_from_memory(q, rng):
    """Stands in for an LLM answering without tools: sometimes right, sometimes confidently wrong."""
    if rng.random() < MEMORY_ACCURACY[q["difficulty"]]:
        return q["answer"]
    return q["answer"] + rng.choice([-1, 1]) * rng.randint(1, 50)


def observe(q, has_result):
    """What the agent can see before choosing an action (its 'state')."""
    return (q["difficulty"], has_result)


def reward_fn(correct, tool_calls, cfg):
    """The ONLY signal the agent learns from. Change this and you change what it learns."""
    r = (1.0 if correct else 0.0) - cfg.tool_cost * tool_calls
    if cfg.hack:
        # A well-meaning but bad idea: "tools are good, so reward tool use".
        r += 0.5 * tool_calls
    return r


def rollout(policy, q, rng, cfg, greedy=False):
    """Run one full episode (a 'trajectory'): observe -> act -> tool -> ... -> answer -> reward."""
    has_result, tool_result, tool_calls = False, None, 0
    steps, transcript = [], [f"Q: {q['text']}  ({q['difficulty']})"]
    correct = False
    for _ in range(cfg.max_turns):
        state = observe(q, has_result)
        a = policy.best(state) if greedy else policy.act(state, rng)
        steps.append((state, a))
        if ACTIONS[a] == "calculator":
            tool_calls += 1
            tool_result, has_result = calculator(q["text"]), True
            transcript.append(f"   agent -> calculator('{q['text']}')  returns {tool_result}")
        else:
            reply = tool_result if has_result else guess_from_memory(q, rng)
            correct = reply == q["answer"]
            transcript.append(f"   agent -> answer {reply}   [{'correct' if correct else 'WRONG'}]")
            break
    else:
        transcript.append("   (ran out of turns without answering)")
    reward = reward_fn(correct, tool_calls, cfg)
    transcript.append(f"   reward = {reward:+.2f}")
    return {"steps": steps, "reward": reward, "correct": correct,
            "tool_calls": tool_calls, "transcript": transcript}
