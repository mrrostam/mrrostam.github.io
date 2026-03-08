---
published: false
title: "Agents: From Scratch vs LangChain vs LangGraph"
date: 2026-02-20
tags:
  - machine-learning
  - llm
  - agents
  - langchain
  - langgraph
categories:
  - Machine Learning
---

In the [previous post](/2026/02/08/building-agent-loop-from-scratch/), I built a ReAct agent in about 50 lines of Python. It works, but it's fragile. LangChain and LangGraph exist to solve that fragility. The question is: what do they actually give you, and what do they cost?

This post runs the same agent task three ways: from scratch, with LangChain, and with LangGraph. Same model, same tools, same questions. I compare the code complexity, reliability, and performance.

<!-- more -->

![Agent implementation comparison: from scratch vs LangChain vs LangGraph](/images/agent-compare/agent-comparison.png)

## The Three Approaches

### 1. From Scratch (50 lines)

The approach from the previous post: a while loop, regex parsing, and a dictionary of tools.

```python
def run_agent(question, model, tokenizer, max_steps=5):
    history = []
    for step in range(max_steps):
        prompt = build_prompt(question, history)
        response = generate(model, tokenizer, prompt)
        if "Final Answer:" in response:
            return parse_final_answer(response)
        tool, arg = parse_action(response)
        if tool in TOOLS:
            history.append(response.strip())
            history.append(f"Observation: {TOOLS[tool](arg)}")
    return "No answer"
```

Pros: you understand every line. No dependencies. Easy to debug.
Cons: no error handling, no retries, no streaming, no memory.

### 2. LangChain

LangChain provides `AgentExecutor` with built-in parsing, error handling, and tool management:

```python
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool

tools = [
    Tool(name="calculate", func=calculate, description="Evaluate math"),
    Tool(name="get_weather", func=get_weather, description="Get weather"),
]

agent = create_react_agent(llm, tools, prompt_template)
executor = AgentExecutor(agent=agent, tools=tools, max_iterations=5,
                         handle_parsing_errors=True)
result = executor.invoke({"input": question})
```

Pros: handles parsing errors gracefully, built-in iteration limits, standardized tool interface, large ecosystem of pre-built tools.
Cons: heavy abstraction layer, debugging requires understanding the framework internals, version churn (the API has changed significantly between versions).

### 3. LangGraph

LangGraph models the agent as a state machine (graph):

```python
from langgraph.prebuilt import create_react_agent

agent = create_react_agent(llm, tools)
result = agent.invoke({"messages": [("user", question)]})
```

Pros: explicit state management, supports complex multi-agent workflows, better for branching logic (if tool A fails, try tool B), built-in persistence and streaming.
Cons: overkill for simple agents, steeper learning curve, newer and less documented.

## Code Comparison

| Aspect | From Scratch | LangChain | LangGraph |
|--------|-------------|-----------|-----------|
| Lines of code | ~50 | ~20 | ~10 |
| Dependencies | 0 | langchain, langchain-huggingface | langgraph, langchain |
| Error handling | Manual | Built-in | Built-in |
| Streaming | No | Yes | Yes |
| Memory/state | Manual | Built-in | Built-in |
| Debugging | Easy (print statements) | Medium (callbacks) | Medium (graph visualization) |
| Flexibility | Total | High | Highest |

## Performance Comparison

Running the same 3 questions with TinyLlama 1.1B:

| Question | Scratch | LangChain | LangGraph |
|----------|---------|-----------|-----------|
| Math calculation | ~2s | ~3s | ~3s |
| Weather query | ~2s | ~3s | ~3s |
| Web search | ~2s | ~3s | ~3s |

The frameworks add overhead from abstraction layers, input/output parsing, and callback systems. For a local model, the LLM inference time dominates, so the difference is small. For API-based models where inference is fast, the framework overhead becomes more noticeable.

## When to Use What

**From scratch** when:
- You're learning how agents work
- You need maximum control over the prompt and parsing
- Your agent is simple (single tool, no branching)
- You want zero dependencies

**LangChain** when:
- You need pre-built integrations (vector stores, APIs, document loaders)
- You want standardized tool interfaces
- Error handling and retries matter
- You're building a prototype quickly

**LangGraph** when:
- Your agent has complex control flow (branching, parallel tool calls)
- You need persistent state across conversations
- You're building multi-agent systems
- You need human-in-the-loop approval steps

## The Honest Take

For most simple agent tasks, the from-scratch approach is fine. The frameworks shine when you need reliability at scale: handling malformed outputs, retrying failed tool calls, managing conversation state, and integrating with dozens of external services.

The biggest cost of frameworks isn't performance, it's cognitive overhead. When something breaks, you need to understand the framework's internals to debug it. With the from-scratch approach, the bug is always in your 50 lines of code.

My recommendation: build it from scratch first to understand the mechanics, then adopt a framework when the complexity of your use case justifies it.

## References

1. Yao, S., et al. "ReAct: Synergizing Reasoning and Acting in Language Models." ICLR 2023. [arXiv:2210.03629](https://arxiv.org/abs/2210.03629)
2. [LangChain documentation](https://python.langchain.com/docs/introduction/)
3. [LangGraph documentation](https://langchain-ai.github.io/langgraph/)
4. Chase, H. "LangChain: Building applications with LLMs through composability." [github.com/langchain-ai/langchain](https://github.com/langchain-ai/langchain)
5. The full code for this post is available at [github.com/mrrostam/sft-lora](https://github.com/mrrostam/sft-lora)
