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

In [Part 5](/2025/12/13/fine-tuning-tool-use/), I taught a small model to output tool calls. But outputting a JSON blob isn't the same as *using* a tool. A real agent needs a loop: reason about what to do, call a tool, observe the result, and decide what to do next.

This post builds a ReAct agent from scratch. No LangChain, no frameworks. Just a while loop, some string parsing, and a dictionary of tool functions.

<!-- more -->

![ReAct agent loop: think, act, observe, repeat](/images/agent/react-loop.png)

## The ReAct Pattern

ReAct (Reason + Act) is the simplest useful agent architecture. The model alternates between thinking and acting:

```
Thought: I need to calculate 15 * 7 + 23
Action: calculate("15 * 7 + 23")
Observation: 128
Thought: I have the answer.
Final Answer: 128
```

The key insight: by making the model write out its reasoning before acting, it makes better tool choices. This is essentially chain-of-thought prompting combined with tool use.

## Implementation

The entire agent is three functions:

### 1. Build the prompt

```python
TOOL_DESCRIPTIONS = """Available tools:
- calculate(expression): Evaluate a math expression
- get_weather(city): Get weather for a city
- search_web(query): Search the web"""

def build_prompt(question, history):
    prompt = f"""{TOOL_DESCRIPTIONS}

Use this format:
Thought: <reasoning>
Action: <tool_name>(<argument>)
Observation: <result>
...
Final Answer: <answer>

Question: {question}
"""
    for entry in history:
        prompt += entry + "\n"
    return prompt
```

### 2. Parse the action

```python
def parse_action(text):
    match = re.search(r"Action:\s*(\w+)\(([^)]*)\)", text)
    if not match:
        return None, None
    return match.group(1), match.group(2).strip("\"'")
```

### 3. The loop

```python
def run_agent(question, model, tokenizer, max_steps=5):
    history = []
    for step in range(max_steps):
        prompt = build_prompt(question, history)
        response = generate(model, tokenizer, prompt)

        # Check for final answer
        if "Final Answer:" in response:
            return parse_final_answer(response)

        # Parse and execute tool call
        tool_name, arg = parse_action(response)
        if tool_name in TOOLS:
            observation = TOOLS[tool_name](arg)
            history.append(response.strip())
            history.append(f"Observation: {observation}")

    return "Agent did not reach a final answer."
```

That's the entire agent. The model generates text, we parse out the action, execute it, append the observation to the history, and loop.

## Tool Implementations

The tools are just Python functions:

```python
TOOLS = {
    "calculate": lambda expr: str(eval(expr, {"__builtins__": {}}, {})),
    "get_weather": lambda city: f"Weather in {city}: 22°C, partly cloudy",
    "search_web": lambda query: f"Top result for '{query}': Wikipedia article on {query}",
    "get_time": lambda _="": "Current time: 2026-03-06 12:00 PST",
}
```

In production, these would call real APIs. The agent doesn't care. It just sees the observation string.

## Results

Testing with TinyLlama 1.1B (base model, no fine-tuning for agent behavior):

| Question | Tool Used | Correct? |
|----------|-----------|----------|
| What is 15 * 7 + 23? | calculate | Depends on model |
| Weather in Vancouver? | get_weather | Depends on model |
| Search for LoRA fine-tuning | search_web | Depends on model |
| What time is it? | get_time | Depends on model |

A 1.1B model struggles with the ReAct format without fine-tuning. It often generates the right tool name but mangles the format, or it tries to answer directly instead of using tools. Larger models (7B+) handle this much better out of the box.

This is where the fine-tuning from Part 5 pays off: a model trained on tool-calling examples is much more reliable in the agent loop.

## What Makes Agents Hard

1. **Format compliance**: the model must produce exactly parseable output every time. One malformed action breaks the loop.
2. **Knowing when to stop**: the model needs to recognize when it has enough information to give a final answer.
3. **Multi-step reasoning**: "What's the weather in the capital of France?" requires first searching for the capital, then querying weather. The model needs to plan.
4. **Error recovery**: if a tool returns an error, the model should try a different approach, not repeat the same call.

## From Scratch to Production

This minimal agent works but lacks:
- **Memory**: no conversation history across questions
- **Retry logic**: no handling of malformed outputs
- **Streaming**: the user waits for the full loop to complete
- **Parallel tool calls**: one tool at a time

In the [next post](/2026/02/20/agents-from-scratch-vs-langchain-vs-langgraph/), I'll compare this from-scratch approach with LangChain and LangGraph to see what the frameworks actually give you.

## References

1. Yao, S., et al. "ReAct: Synergizing Reasoning and Acting in Language Models." ICLR 2023. [arXiv:2210.03629](https://arxiv.org/abs/2210.03629)
2. Wei, J., et al. "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models." NeurIPS 2022. [arXiv:2201.11903](https://arxiv.org/abs/2201.11903)
3. Schick, T., et al. "Toolformer: Language Models Can Teach Themselves to Use Tools." NeurIPS 2023. [arXiv:2302.04761](https://arxiv.org/abs/2302.04761)
4. The full code for this post is available at [github.com/mrrostam/sft-lora](https://github.com/mrrostam/sft-lora)
