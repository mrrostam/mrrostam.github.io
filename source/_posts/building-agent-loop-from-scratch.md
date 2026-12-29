---
published: false
title: "Building an Agent Loop from Scratch"
date: 2026-02-08
tags:
  - machine-learning
  - llm
  - agents
  - pytorch
categories:
  - Machine Learning
---

In [Part 5](/2025/12/13/fine-tuning-tool-use/), I asked my fine-tuned TinyLlama to calculate a 15% tip on $85. It wrote a calculator call, then kept going and wrote a second call to a tool that didn't exist. What I wanted was for it to stop, wait for Python to do the math, and come back with $12.75.

That's the gap between emitting a tool call and using a tool. Something has to execute the call, hand the result back to the model, and decide when the whole thing is finished. That something is the agent loop, and it's a surprisingly small amount of Python. I wrote one without a framework so I could see exactly what gets sent to the model on every turn.

<!-- more -->

## Who actually calls the tool?

The format I used is ReAct ([Yao et al., 2023](https://arxiv.org/abs/2210.03629)). The model writes a `Thought:` and an `Action:`. Python runs the action and appends an `Observation:` with the result. Then the model gets another turn, and either acts again or writes a `Final Answer:`.

![ReAct agent loop: think, act, observe, repeat](/images/agent/react-loop.png)

One correction to the diagram: the arrow from Observe straight to Final Answer is misleading. In the code, the observation always goes back to the model, and it's the model's next turn that decides whether to answer or act again.

The division of labor is the important part. Here's a full exchange, with who wrote each line:

```
Thought: I need to calculate 15 * 7 + 23          <- model
Action: calculate("15 * 7 + 23")                  <- model
Observation: 128                                  <- Python
Thought: I have the answer.                       <- model
Final Answer: 128                                 <- model
```

The model never computes 128. It asks for it, and Python supplies it. That means the model must stop generating right after the `Action:` line. If it keeps going and writes its own `Observation:`, it's making up the tool's result. My Part 5 model had a related problem: it didn't stop after the call and wrote a second one.

Note also that this is a different protocol from Part 5. That model was trained to emit JSON objects, and this prompt asks for `Action: tool(argument)` text. I tested base TinyLlama here, not the Part 5 checkpoint.

## Building the loop in Python

The tools are plain Python functions. Weather, search and time are fakes that return fixed strings, so the loop can be tested without any APIs:

```python
import ast
import operator as op
import re

OPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
       ast.USub: op.neg, ast.UAdd: op.pos}

def safe_calculate(expr):
    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
            return OPS[type(node.op)](ev(node.operand))
        raise ValueError(f"unsupported expression: {expr!r}")
    return str(ev(ast.parse(expr, mode="eval").body))

TOOLS = {
    "calculate": safe_calculate,
    "get_weather": lambda city: f"Weather in {city}: 22°C, partly cloudy",        # fake
    "search_web": lambda query: f"Top result for '{query}': Wikipedia article on {query}",  # fake
    "get_time": lambda _="": "Current time: 2026-03-06 12:00 PST",               # fixed fixture
}
```

My first version used `eval(expr, {"__builtins__": {}}, {})` for the calculator. Don't. The expression comes from a model, and an empty `__builtins__` is not a sandbox; there are well-known ways out of it. Walking the AST and allowing only numbers and arithmetic operators is a few more lines and closes the hole. I left out `**` on purpose, since `9**9**9` is a valid expression that will hang your process.

The prompt lists every tool the loop can run (my first version forgot `get_time`) and shows the format:

```python
TOOL_DESCRIPTIONS = """Available tools:
- calculate(expression): Evaluate an arithmetic expression
- get_weather(city): Get weather for a city
- search_web(query): Search the web
- get_time(): Get the current time"""

def build_prompt(question, history):
    prompt = f"""{TOOL_DESCRIPTIONS}

Use this format:
Thought: <reasoning>
Action: <tool_name>(<argument>)
Observation: <result>
... (repeat Thought/Action/Observation as needed)
Final Answer: <answer>

Question: {question}
"""
    return prompt + "".join(line + "\n" for line in history)
```

Generation has to stop before the model can write its own observation. Recent versions of Transformers support stop strings directly; I also truncate afterwards, because the stop string itself is included in the output:

```python
def generate(model, tokenizer, prompt, max_new_tokens=128):
    inputs = tokenizer(prompt, return_tensors="pt")
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                         stop_strings=["Observation:"], tokenizer=tokenizer)
    text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return text.split("Observation:")[0].strip()
```

The parser pulls the tool name and argument out of the `Action:` line. Matching up to the *last* closing parenthesis on the line means nested expressions like `calculate("2 * (3 + 4)")` survive; a pattern like `\(([^)]*)\)` would cut them off at the first `)`:

```python
ACTION_RE = re.compile(r"^Action:\s*(\w+)\((.*)\)\s*$", re.MULTILINE)
FINAL_RE = re.compile(r"Final Answer:\s*(.*)", re.DOTALL)

def parse_action(text):
    m = ACTION_RE.search(text)
    if not m:
        return None, None
    return m.group(1), m.group(2).strip().strip("\"'")
```

And the loop itself:

```python
def run_agent(question, model, tokenizer, max_turns=5):
    history = []
    for turn in range(max_turns):
        response = generate(model, tokenizer, build_prompt(question, history))
        history.append(response)

        final = FINAL_RE.search(response)
        if final:
            return final.group(1).strip()

        tool, arg = parse_action(response)
        if tool is None:
            observation = "Could not parse an action. Use: Action: tool_name(argument)"
        elif tool not in TOOLS:
            observation = f"Unknown tool '{tool}'. Available: {', '.join(TOOLS)}"
        else:
            try:
                observation = TOOLS[tool](arg)
            except Exception as e:
                observation = f"Error: {e}"
        history.append(f"Observation: {observation}")

    return "Agent did not reach a final answer."
```

Three decisions are hiding in there. A malformed action becomes an observation the model can read, instead of being silently dropped; otherwise, with greedy decoding, the model sees the same prompt and makes the same mistake every turn until the budget runs out. A tool exception becomes an observation too, instead of crashing the program. And `max_turns=5` counts model turns, not tool calls. It exists so a confused model can't loop forever, and it has a cost: if the model calls a tool on the fifth turn, it never gets to read the result. A limit stops runaway generation; it doesn't make the answer correct.

## Following one question through two passes

On the first pass, the model receives the tool list, the format and the question, and nothing else. A well-behaved model generates:

```
Thought: I need to calculate 15 * 7 + 23
Action: calculate("15 * 7 + 23")
```

and generation stops at the stop string. Python parses `calculate` and `15 * 7 + 23`, runs it, and gets `128`. The second prompt is the first prompt plus three new lines:

```
Thought: I need to calculate 15 * 7 + 23
Action: calculate("15 * 7 + 23")
Observation: 128
```

Now the model has the number in front of it, and the natural continuation is `Final Answer: 128`. That's the entire mechanism. The "memory" of the agent is just the growing prompt, and every turn re-reads all of it. That trace is what the loop is designed to produce. Whether a 1.1B model produces it is the next question.

## Can TinyLlama follow the format?

I tried base TinyLlama 1.1B, with no fine-tuning for this format, on four questions, one per tool: "What is 15 * 7 + 23?", the weather in Vancouver, a search for LoRA fine-tuning, and the current time.

It struggled. It often produced the right tool name but mangled the format around it, so the parser couldn't extract a call, or it skipped the tools entirely and tried to answer directly. Those are the two failure modes the code above is built to survive: unparseable actions get turned into feedback. A direct answer without `Final Answer:` gets the same feedback, so a model that keeps answering directly burns through all five turns.

I didn't record per-question outcomes, so I can't give you a success rate. If you run this yourself, these are the columns I'd log for each question: the expected tool, the call that was parsed (if any), whether it executed, whether the final answer used the observation, and how many turns it took. For the fake tools, the right test is whether the final answer faithfully repeats what the tool returned, not whether Vancouver is really 22°C.

Multi-step questions are a different level of difficulty. "What's the weather in the capital of France?" needs the model to find the capital first, then query the weather. With my fake search tool, which never actually returns "Paris", the model would have to supply that from its own knowledge anyway, so this setup can't test real multi-step retrieval.

## What a framework would have to handle

Most of the code above isn't the loop. It's the handling around the loop: stopping generation at the right point, parsing actions robustly, turning errors into feedback, and bounding the number of turns. A malformed action is the most common failure for a small model, and it's also where this version is weakest. One feedback message is all the model gets.

In the [next post](/2026/02/20/agents-from-scratch-vs-langchain-vs-langgraph/), I compare this plain-Python version with LangChain and LangGraph, to see which of these problems the frameworks solve for me and how much code I still have to write.

## References

1. Yao, S., et al. "ReAct: Synergizing Reasoning and Acting in Language Models." ICLR 2023. [arXiv:2210.03629](https://arxiv.org/abs/2210.03629)
2. Python documentation on [`eval`](https://docs.python.org/3/library/functions.html#eval) and [`ast`](https://docs.python.org/3/library/ast.html)
3. The full code for this post is available at [github.com/mrrostam/sft-lora](https://github.com/mrrostam/sft-lora)
