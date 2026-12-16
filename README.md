# Agentic RL in 30 minutes: teach an agent WHEN to use a tool

## The idea in plain words
An agent gets arithmetic questions. Each turn it either answers or calls a calculator.
It already knows easy sums (3 + 4) but usually gets big multiplications (347 * 829) wrong.
Each calculator call costs a bit of reward. Nobody tells it any of this. It tries,
gets scored, and slowly keeps the habits that scored well.

After training it answers easy questions straight away and uses the calculator
for hard ones. That adaptive tool use is what Agentic RL trains in real LLM agents.

## Fundamentals (the 6 words to know)
1. **Environment**: the world the agent acts in (questions + tool + rules). `env.py`
2. **State**: what the agent can see before acting (difficulty, do I have a tool result?).
3. **Action / tool call**: what it does each turn (answer or calculator).
4. **Trajectory (rollout)**: one full episode, several turns long, from question to answer.
5. **Reward**: one score at the end (+1 correct, minus 0.1 per tool call). The only thing it learns from.
6. **Policy + GRPO**: the policy is the agent's habits. GRPO tries the same question 8 times,
   compares each try to the group average, and makes the better-than-average actions more likely.
   Every action in a trajectory shares the final score ("credit assignment").

## Who does what
| Person A: environment and reward (`env.py`) | Person B: learner (`train.py`) |
|---|---|
| Explain the task, tool, state and reward to B | Explain policy, group, advantage and update to A |
| Run the `--hack` experiment, explain why it breaks | Run the `--group 1` experiment, explain why nothing learns |
| Stretch: add a second tool (e.g. a "lookup" tool) or a 3rd difficulty | Stretch: add a state feature (turn number) and see if hacking changes |

Training runs on one laptop: `cd ~/Desktop/agentic-rl-demo && python3 train.py` (under 1 second, no installs).

## 30-minute plan
- **0-5 min, together**: read "The idea" and the 6 words above.
- **5-15 min, split**: each person reads their own file and runs the default training.
- **15-25 min, split**: each runs their experiments (table below) and writes the result in the doc.
- **25-30 min, together**: each explains their file and result to the other. Then answer:
  "In a real LLM agent, what replaces the table, the calculator, and the reward?"

## Experiments (verified results on this laptop)
| Command | What happens | Lesson |
|---|---|---|
| `python3 train.py` | Calculator use on hard questions goes 50% -> 99.5%, on easy 50% -> 0.6%. Hard accuracy 50% -> 99.7% | The agent learns *when* a tool is worth it |
| `python3 train.py --tool-cost 1.5` | It stops using the calculator; hard accuracy falls to 10% | The reward decides behaviour, even when that behaviour is bad for users |
| `python3 train.py --hack` | Reward goes UP (+1.67) while accuracy goes DOWN (~60%); it calls the tool ~2.7 times per question | Reward hacking: reward tool *use* and you get tool spam |
| `python3 train.py --group 1` | Nothing changes, policy stays at 50% | GRPO needs a group to compare against; equal scores give zero signal |

## How this maps to a real LLM agent
- The table of preferences -> the LLM's weights
- "answer" / "calculator" -> the tokens it generates, including tool-call JSON
- `rollout()` -> a multi-turn chat where tool results are fed back in
- `reward_fn()` -> a checker (unit tests pass? answer matches?) or a grader model
- Next step: the same GRPO loop on a real LLM, in `llm/` below

## Interactive slides
Open `slides.html` in a browser. It covers the story, regular RL vs Agentic RL, a play-the-agent demo,
the agent loop, and live GRPO training in the page.

## Part 2: a real LLM (`llm/`)
The same game with **Qwen2.5-0.5B-Instruct** as the agent, trained with GRPO on a laptop GPU (Apple M5 Pro, PyTorch MPS).
The model calls the calculator by writing `<calc>347 * 829</calc>` and gives its final answer as `<answer>287663</answer>`.
Training adds a small LoRA adapter (8.8M weights); "untrained" is the same model with the adapter switched off.

| File | What it does |
|---|---|
| `llm/agent.py` | Questions, the calculator tool, scoring, and the multi-turn agent loop |
| `llm/train_grpo.py` | Hand-written GRPO loop (mirrors `train.py`) |
| `llm/evaluate.py`, `llm/compare.py` | Score untrained vs trained on 100 test questions |
| `llm/serve.py`, `llm/static/index.html` | ChatGPT-style app comparing both models side by side |
| `llm/trajectories.html` | Interactive viewer of all 2,560 training trajectories (open directly) |
| `llm/trained-adapter/` | The trained LoRA adapter + per-step training log |
| `llm/run-traced/` | Every training episode (`trajectories.json`) from a re-run with the same seed |

**Results** (40 GRPO steps, 2,560 practice episodes, ~11-13 min; 100 test questions, greedy decoding;
"right" = correct number inside `<answer>` tags):

| | untrained | trained |
|---|---|---|
| right, easy | 0% | 100% |
| right, hard | 0% | 100% |
| calculator calls per question | 1.00 | 1.00 |

What it learned: to finish in the answer format, and to trust the calculator's result instead of repeating its own guess.
What it did not learn: skipping the calculator on easy sums. Once every try in a group scored +0.90, the group had no
signal, so the 0.1 cost per call never got a chance to matter.

**Run it**

```
cd llm
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python train_grpo.py
.venv/bin/python compare.py
./run_chat.sh
```

The model (~1 GB) downloads from Hugging Face on first run. The chat app listens on http://127.0.0.1:8777 only.
