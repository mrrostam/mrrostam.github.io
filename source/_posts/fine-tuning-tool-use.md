---
published: false
title: "Fine-Tuning Small LLMs, Part 5: Teaching Tool Use and Function Calling"
date: 2025-12-13
tags:
  - machine-learning
  - llm
  - fine-tuning
  - function-calling
  - pytorch
categories:
  - Machine Learning
---

Throughout this series, I've been fine-tuning a small model to output structured JSON. That's a useful proof of concept, but the real payoff of structured output is *tool use*: teaching a model to route user requests to the right function with the right arguments.

This is one of the main reasons people fine-tune small models locally. You want a lightweight model that can reliably call your APIs, query your databases, or trigger your automations, without sending every request to a cloud provider.

This post applies SFT (from [Part 1](/2025/11/01/sft-lora-fine-tuning/)) to a function-calling task and shows how a 1.1B parameter model can learn to dispatch to 5 different tools with high accuracy.

<!-- more -->

![LLM function calling flow: reason, call tool, observe result](/images/tool-use/tool-calling-flow.png)

## The Task

We define 5 tools:

| Tool | Example Input | Expected Output |
|------|--------------|-----------------|
| `get_weather` | "What's the weather in Tokyo?" | `{"tool": "get_weather", "args": {"city": "Tokyo"}}` |
| `search_web` | "Search for quantum computing" | `{"tool": "search_web", "args": {"query": "quantum computing"}}` |
| `send_email` | "Email alice about meeting" | `{"tool": "send_email", "args": {"to": "alice@example.com", "subject": "meeting"}}` |
| `set_reminder` | "Remind me to call dentist at 3pm" | `{"tool": "set_reminder", "args": {"task": "call dentist", "time": "3pm"}}` |
| `calculate` | "Calculate 15% tip on $85" | `{"tool": "calculate", "args": {"expression": "15% tip on $85"}}` |

The model needs to learn three things simultaneously:
1. **Tool selection**: which tool to call based on the user's intent
2. **Argument extraction**: pull the right values from natural language
3. **Schema compliance**: output valid JSON with the correct field names

## Generating Training Data

The data generator creates 200 examples across all 5 tools with varied phrasings:

```python
TOOLS = [
    {
        "name": "get_weather",
        "queries": ["What's the weather in {city}?", "Weather forecast for {city}"],
        "cities": ["Vancouver", "Tokyo", "London", "New York", "Berlin"],
        "make_args": lambda city: {"city": city},
    },
    {
        "name": "search_web",
        "queries": ["Search for {topic}", "Find information about {topic}"],
        "topics": ["quantum computing", "LoRA fine-tuning", "rust programming"],
        "make_args": lambda topic: {"query": topic},
    },
    # ... send_email, set_reminder, calculate
]
```

Each example maps a natural language instruction to a structured tool call. The training format is the same as Part 1:

```
### Instruction:
What's the weather in Tokyo?

### Response:
{"tool": "get_weather", "args": {"city": "Tokyo"}}<eos>
```

## Training

We reuse the exact same SFT training script from Part 1. No changes needed:

```bash
uv run tools-gendata
uv run tools-train --dataset data/tools_train.json --epochs 3 --batch-size 8
```

Training loss progression:

| Step | Loss | Epoch |
|------|------|-------|
| 10 | 2.410 | 0.4 |
| 20 | 1.609 | 0.8 |
| 30 | 0.982 | 1.2 |
| 40 | 0.647 | 1.6 |
| 50 | 0.484 | 2.0 |
| 60 | 0.429 | 2.4 |
| 70 | 0.380 | 2.8 |

The loss is higher than the simple JSON task from Part 1 (0.38 vs 0.20 at epoch 3). This makes sense: tool calling is harder. The model needs to learn 5 different output schemas and map varied natural language to the right one.

## Results

**Base model** (no fine-tuning):

```
>>> What's the weather in Tokyo?
The weather in Tokyo is usually hot and humid, with temperatures ranging from 20°C to 30°C...

>>> Send an email to alice@example.com about meeting tomorrow
Subject: Meeting with tomorrow...

>>> Remind me to call dentist at 3pm
Sure, I'll call the dentist at 3pm. Thank you for reminding me!
```

The base model tries to *answer* the questions rather than dispatch them to tools.

**After SFT** (3 epochs, 200 examples):

```
>>> What's the weather in Tokyo?
✅ {"tool": "get_weather", "args": {"city": "Tokyo"}}

>>> Send an email to alice@example.com about meeting tomorrow
✅ {"tool": "send_email", "args": {"to": "alice@example.com", "subject": "meeting tomorrow"}}

>>> Search for quantum computing
✅ {"tool": "search_web", "args": {"query": "quantum computing"}}

>>> Remind me to call dentist at 3pm
✅ {"tool": "set_reminder", "args": {"task": "call dentist", "time": "3pm"}}

>>> Calculate 15% tip on $85
❌ {"tool": "calculate", "args": {"expression": "15% tip on $85"}}
   {"tool": "send", "args": {"to": "my_email", ...}}
```

**Tool call accuracy: 4/5.** The model correctly identifies the tool and extracts arguments for 4 out of 5 test cases. The `calculate` case partially works (correct first tool call) but the model continues generating a second, spurious call. This is the same "doesn't know when to stop" issue from Part 1, and could be addressed with more training data, a stop token strategy, or post-processing.

## What Makes Tool Calling Harder

Compared to the generic JSON task in Part 1, tool calling requires:

1. **Disambiguation**: "Email alice about the meeting" and "Search for email best practices" both mention "email" but map to different tools. The model needs to understand intent, not just keywords.

2. **Argument extraction**: the model needs to identify which parts of the input are arguments and map them to the right field names. "Remind me to *call dentist* at *3pm*" requires extracting two separate arguments.

3. **Schema variety**: 5 different output schemas vs. 1 in Part 1. Each tool has different required fields.

200 examples across 5 tools means roughly 40 examples per tool. For a production system you'd want more, especially for tools with complex argument structures.

## Scaling This Up

To make this production-ready:

- **More training data**: 500+ examples per tool, with more varied phrasings
- **Tool descriptions in the prompt**: include a system message listing available tools and their schemas, so the model can generalize to new tools
- **Stop token handling**: train with explicit stop tokens or use post-processing to truncate after the first complete JSON object
- **DPO on top**: generate multiple tool calls, have a reward model (or human) pick the best one, then run DPO to refine

## The Series So Far

| Part | Topic | Key Idea |
|------|-------|----------|
| [Part 1](/2025/11/01/sft-lora-fine-tuning/) | SFT + LoRA | Teach new behavior via imitation |
| [Part 2](/2025/11/13/dpo-preference-optimization/) | DPO | Teach preferences without RL |
| [Part 3](/2025/11/26/merging-lora-serving-locally/) | Merge + Serve | Package for deployment |
| [Part 4](/2025/12/05/reward-modeling-from-scratch/) | Reward Model | Score responses explicitly |
| Part 5 (this post) | Tool Use | Practical application of SFT |

What started as "can I teach a small model to output JSON?" turned into a full tour of the modern LLM fine-tuning stack. The core lesson: these techniques work at small scale. You don't need a cluster or millions of examples. A laptop, 200 examples, and 30 seconds of training gets you surprisingly far.

## References

1. Schick, T., et al. "Toolformer: Language Models Can Teach Themselves to Use Tools." NeurIPS 2023. [arXiv:2302.04761](https://arxiv.org/abs/2302.04761)
2. Patil, S. G., et al. "Gorilla: Large Language Model Connected with Massive APIs." [arXiv:2305.15334](https://arxiv.org/abs/2305.15334)
3. Qin, Y., et al. "ToolLLM: Facilitating Large Language Models to Master 16000+ Real-world APIs." ICLR 2024. [arXiv:2307.16789](https://arxiv.org/abs/2307.16789)
4. [Berkeley Function Calling Leaderboard (BFCL)](https://gorilla.cs.berkeley.edu/leaderboard.html): Live benchmark for evaluating LLM function-calling accuracy across models.
5. Hu, E. J., et al. "LoRA: Low-Rank Adaptation of Large Language Models." ICLR 2022. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
6. The full code for this series is available at [github.com/mrrostam/sft-lora](https://github.com/mrrostam/sft-lora)
