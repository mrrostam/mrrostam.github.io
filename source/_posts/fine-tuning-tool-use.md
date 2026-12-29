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

I asked my fine-tuned TinyLlama to calculate a 15% tip on $85. It produced a calculator call, and then, unprompted, a second call to a tool named `send`:

```
>>> Calculate 15% tip on $85
{"tool": "calculate", "args": {"expression": "15% tip on $85"}}
{"tool": "send", "args": {"to": "my_email", ...}}     (second call abbreviated)
```

That was the most useful result I got from fine-tuning a 1.1B model on 200 function-calling examples. The first four parts of this series taught the model to emit JSON with [SFT](/2025/11/01/sft-lora-fine-tuning/) and [DPO](/2025/11/13/dpo-preference-optimization/), [merged and served it](/2025/11/26/merging-lora-serving-locally/), and [scored it with a reward model](/2025/12/05/reward-modeling-from-scratch/). This time I wanted the JSON to be a request to run a specific function with specific arguments, which is the main reason I want a small local model at all.

<!-- more -->

## What counts as a correct tool call?

I defined five tools:

| Tool | Example Input | Expected Output |
|------|--------------|-----------------|
| `get_weather` | "What's the weather in Tokyo?" | `{"tool": "get_weather", "args": {"city": "Tokyo"}}` |
| `search_web` | "Search for quantum computing" | `{"tool": "search_web", "args": {"query": "quantum computing"}}` |
| `send_email` | "Email alice about meeting" | `{"tool": "send_email", "args": {"to": "alice@example.com", "subject": "meeting"}}` |
| `set_reminder` | "Remind me to call dentist at 3pm" | `{"tool": "set_reminder", "args": {"task": "call dentist", "time": "3pm"}}` |
| `calculate` | "Calculate 15% tip on $85" | `{"tool": "calculate", "args": {"expression": "15% tip on $85"}}` |

A response is correct if it contains exactly one valid JSON object, names the right tool, and has the right arguments. That's stricter than it sounds, and two of my own targets don't fully meet it. The email row produces an address, `alice@example.com`, that isn't in the input; a real system would need a contact lookup to get there. And the calculator target passes the natural-language phrase through as the "expression". A calculator expecting arithmetic would want something like `0.15 * 85`. So even the calculator's first call, which matches my target exactly, would fail against a real calculator.

## Teaching TinyLlama five functions

The data is synthetic, built from templates. Each tool has a few phrasings and a few argument values, and the generator samples a tool, a phrasing and a value, then builds the target JSON:

```python
import json
import random

TOOLS = [
    {
        "name": "get_weather",
        "queries": ["What's the weather in {city}?", "Weather forecast for {city}"],
        "slot": "city",
        "values": ["Vancouver", "Tokyo", "London", "New York", "Berlin"],
        "make_args": lambda city: {"city": city},
    },
    {
        "name": "search_web",
        "queries": ["Search for {topic}", "Find information about {topic}"],
        "slot": "topic",
        "values": ["quantum computing", "LoRA fine-tuning", "rust programming"],
        "make_args": lambda topic: {"query": topic},
    },
    # ... send_email, set_reminder, calculate
]

def generate(n=200, seed=0):
    # sketch of the sampling logic; the repo version differs in details
    random.seed(seed)
    out = []
    for _ in range(n):
        tool = random.choice(TOOLS)
        value = random.choice(tool["values"])
        query = random.choice(tool["queries"]).format(**{tool["slot"]: value})
        call = {"tool": tool["name"], "args": tool["make_args"](value)}
        out.append({"instruction": query, "output": json.dumps(call)})
    return out
```

Look at how small that space is. If the lists shown are complete, weather has 2 phrasings times 5 cities, so 10 distinct prompts, and search has 6. Sampling roughly 40 examples per tool from 10 possibilities means every weather prompt appears several times. Keep that in mind for the results.

The training format is the one from [Part 1](/2025/11/01/sft-lora-fine-tuning/), with the response terminated by EOS so the model learns where to stop:

```
### Instruction:
What's the weather in Tokyo?

### Response:
{"tool": "get_weather", "args": {"city": "Tokyo"}}<eos>
```

The training loop stayed the same as Part 1: TinyLlama-1.1B-Chat with the same LoRA setup. Only the dataset changed:

```bash
uv run tools-gendata
uv run tools-train --dataset data/tools_train.json --epochs 3 --batch-size 8
```

The logged training loss went from 2.410 at step 10 to 0.380 at step 70, which is epoch 2.8. Step 50 lands exactly on epoch 2.0, so an epoch was 25 steps: all 200 examples at batch size 8, with no held-out split.

## What changed after three epochs?

Before fine-tuning, the model tries to *answer* requests instead of dispatching them. My favorite:

```
>>> Remind me to call dentist at 3pm
Sure, I'll call the dentist at 3pm. Thank you for reminding me!
```

After fine-tuning, on five test prompts:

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

Four of the five prompts produced the expected complete response. The email prompt is a nice one: the address and the subject both come from the input, and "meeting tomorrow" is a longer subject than the training example.

## Did it learn the task or memorize the templates?

I can't tell from this run. "What's the weather in Tokyo?" and "Search for quantum computing" are exact prompts the generator produces, and with 200 samples from such a small space they were almost certainly in the training data. Four out of five on prompts the model has probably seen is a demonstration that the format was learned, not an accuracy number.

A real test needs prompts the model hasn't seen in three ways: new phrasings ("Is it raining in Lisbon?"), new argument values (a city not in the list), and overlapping keywords. "Email alice about the meeting" and "Search for email best practices" both contain "email", and only one should call `send_email`. If the model routes on keywords, the second one will go to the wrong tool. I'd hold out a set like that before generating any training data, so none of it leaks in.

## When the first JSON object is right

Back to the calculator. The first object matches my target exactly. A naive parser that grabs the first `{...}` would accept it and call the calculator. But the response as a whole contains two objects, and the second one calls a tool that doesn't exist with arguments I never defined.

This looks like a stopping problem: the model should have emitted EOS after the first object and kept going instead. The training targets do end in EOS, so the fix isn't as simple as "add a stop token." If this run used the Part 1 loop, EOS was certainly in the loss, and heavily over-represented, since padding used the same token ID and was not masked. So the next things to check are the label masking and whether generation is configured to stop on EOS. More examples of the calculator tool would also help; in this data it has about 40.

Whatever the training fix, I wouldn't let any model output near a real function without validating the whole thing first:

```python
import json

SCHEMAS = {
    "get_weather": {"city"},
    "search_web": {"query"},
    "send_email": {"to", "subject"},
    "set_reminder": {"task", "time"},
    "calculate": {"expression"},
}

def parse_call(text):
    decoder = json.JSONDecoder()
    text = text.strip()
    obj, end = decoder.raw_decode(text)          # raises if the start isn't JSON
    if text[end:].strip():
        raise ValueError("extra content after the tool call")
    tool, args = obj.get("tool"), obj.get("args")
    if tool not in SCHEMAS:
        raise ValueError(f"unknown tool {tool!r}")
    if not isinstance(args, dict) or set(args) != SCHEMAS[tool]:
        raise ValueError(f"bad arguments for {tool}: {args!r}")
    return tool, args
```

`raw_decode` parses one JSON value and tells you where it ended, so trailing content is easy to detect. On the calculator output, this raises on the extra content. On the other four, it returns the call. Argument *values* still need checking per tool: an email address that looks like an address, an expression the calculator can parse.

## From generating calls to running them

So far the model only writes a request. Nothing executes it, and the model never sees a result:

![LLM function calling flow: reason, call tool, observe result](/images/tool-use/tool-calling-flow.png)

The figure shows the full loop: the model calls a tool, the program runs it, and the result goes back to the model so it can decide what to do next. (The call in the figure is schematic; my `calculate` takes a single expression string.) This post covers the first arrow. In [Building an Agent Loop from Scratch](/2026/02/08/building-agent-loop-from-scratch/), I give the model real Python functions to call and feed the results back in.

## References

1. [Berkeley Function Calling Leaderboard (BFCL)](https://gorilla.cs.berkeley.edu/leaderboard.html): a live benchmark for function-calling accuracy, and a good place to see what a real tool-call evaluation looks like.
2. Schick, T., et al. "Toolformer: Language Models Can Teach Themselves to Use Tools." NeurIPS 2023. [arXiv:2302.04761](https://arxiv.org/abs/2302.04761)
3. Hu, E. J., et al. "LoRA: Low-Rank Adaptation of Large Language Models." ICLR 2022. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
4. The full code for this series is available at [github.com/mrrostam/sft-lora](https://github.com/mrrostam/sft-lora)
