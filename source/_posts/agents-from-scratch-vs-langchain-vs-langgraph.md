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

In the [previous post](/2026/02/08/building-agent-loop-from-scratch/) I built a ReAct agent in plain Python (about 50 lines in its first version), and the hard part wasn't the loop. It was the handling around it: stopping generation before the model invents an observation, parsing `Action: calculate("15 * 7")` out of free text, and deciding what to do when TinyLlama writes `Action: calculate 15 * 7` instead.

So the question for this post is concrete: how much of that handling can I delete if I switch to LangChain or LangGraph, and what do I take on in exchange?

<!-- more -->

## What a framework takes over

An agent loop has four jobs. It turns the model's text into a tool call (parsing), runs the tool (execution), keeps track of the conversation so far (state), and decides what happens next, including after a failure (control flow). My Python version does all four by hand. The frameworks differ in which of these they take over and how much of the fourth they let you see.

One thing to know before comparing: these aren't independent alternatives. LangGraph is a library for building agents as explicit state machines, and since version 1.0, LangChain's own agents are built on top of it. The meaningful comparison is between three levels of abstraction: a hand-written loop, a high-level prebuilt agent, and a graph you define yourself.

## One model, three implementations

All three used TinyLlama 1.1B and the same simulated tools from the previous post: a calculator, plus weather and search functions that return fixed strings. I asked each the same three questions: a math calculation, a weather query and a web search.

The loop below is the improved one from the previous post, with parse feedback and exception handling. The timings further down came from a simpler first version that had neither:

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
        else:
            try:
                observation = TOOLS[tool](arg)
            except Exception as e:
                observation = f"Error: {e}"
        history.append(f"Observation: {observation}")
    return "Agent did not reach a final answer."
```

Every failure path is in front of you. When something goes wrong, you print `history` and see exactly what the model saw. The cost is that every one of those branches is yours to write and maintain. "No dependencies" isn't quite true either: it still needs PyTorch and Transformers to run the model. It just has no agent framework.

## LangChain's parser

The LangChain version I wrote uses the pre-1.0 `AgentExecutor` API:

```python
# langchain < 1.0 (in 1.0 these moved to the langchain-classic package)
from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import Tool

tools = [
    Tool(name="calculate", func=calculate, description="Evaluate an arithmetic expression"),
    Tool(name="get_weather", func=get_weather, description="Get weather for a city"),
    Tool(name="search_web", func=search_web, description="Search the web"),
]

agent = create_react_agent(llm, tools, prompt_template)
executor = AgentExecutor(agent=agent, tools=tools, max_iterations=5,
                         handle_parsing_errors=True)
result = executor.invoke({"input": question})
```

Here `llm` is TinyLlama wrapped through `langchain-huggingface`, and `prompt_template` is a ReAct prompt with the tool descriptions. The interesting flag is `handle_parsing_errors=True`. When the model's output doesn't match the expected `Action:` format, the executor doesn't crash. It sends the parse error back to the model as the observation and gives it another turn, which is the same thing my hand-written `"Could not parse an action"` branch does. That's parsing recovery. It is not a retry for tools that fail while running; that's a separate concern you still handle yourself.

If you're starting today, note that LangChain 1.0 moved `AgentExecutor` and friends into `langchain-classic` and replaced them with `create_agent`, which builds a LangGraph graph under the hood. Pin your versions; this API has changed more than once.

## Giving LangGraph a recovery path

LangGraph's prebuilt agent is the shortest version of all:

```python
from langgraph.prebuilt import create_react_agent  # deprecated in langgraph 1.0 in favor of langchain's create_agent

agent = create_react_agent(llm, tools)
result = agent.invoke({"messages": [("user", question)]})
```

Short, but it hides the one thing that makes LangGraph worth learning. The prebuilt agent also expects a chat model that emits structured tool calls, which is a different mechanism from parsing ReAct text with a regex. The more instructive version is to write the graph yourself. Here's a sketch that reuses the helpers from the previous post and makes the recovery path an explicit node:

```python
# Sketch: an explicit ReAct graph with a "repair" branch for malformed actions
from typing import Optional, TypedDict
from langgraph.graph import StateGraph, END

class AgentState(TypedDict):
    question: str
    history: list[str]
    answer: Optional[str]
    turns: int

def call_model(s):
    response = generate(model, tokenizer, build_prompt(s["question"], s["history"]))
    return {"history": s["history"] + [response], "turns": s["turns"] + 1}

def route(s):
    last = s["history"][-1]
    if FINAL_RE.search(last):
        return "finish"
    if s["turns"] >= 5:
        return "give_up"
    tool, _ = parse_action(last)
    return "run_tool" if tool in TOOLS else "repair"

def run_tool(s):
    tool, arg = parse_action(s["history"][-1])
    try:
        obs = TOOLS[tool](arg)
    except Exception as e:
        obs = f"Error: {e}"
    return {"history": s["history"] + [f"Observation: {obs}"]}

def repair(s):
    hint = "Observation: Could not parse an action. Use: Action: tool_name(argument)"
    return {"history": s["history"] + [hint]}

def finish(s):
    return {"answer": FINAL_RE.search(s["history"][-1]).group(1).strip()}

g = StateGraph(AgentState)
for name, fn in [("model", call_model), ("run_tool", run_tool), ("repair", repair), ("finish", finish)]:
    g.add_node(name, fn)
g.set_entry_point("model")
g.add_conditional_edges("model", route,
                        {"run_tool": "run_tool", "repair": "repair", "finish": "finish", "give_up": END})
g.add_edge("run_tool", "model")
g.add_edge("repair", "model")
g.add_edge("finish", END)
app = g.compile()

result = app.invoke({"question": question, "history": [], "answer": None, "turns": 0})
```

It does the same work as my for-loop. What changes is that the control flow is data: you can draw the graph, add a node that tries a different tool when one fails, or pause before `run_tool` for a human to approve. LangGraph can also save the state after every node (checkpointing), so a run can be resumed or inspected later. None of that is enabled in this snippet; it's what the structure makes possible.

## What actually happened

| Aspect | From Scratch | LangChain | LangGraph |
|--------|-------------|-----------|-----------|
| Lines of code | ~50 | ~20 | ~10 |
| Agent framework packages | none | langchain, langchain-huggingface | langgraph, langchain |
| Parse-error recovery | none in the timed version; hand-written now | `handle_parsing_errors` | prebuilt / your own node |

The line counts deserve a caveat. My ~50 is the first version, and includes the prompt builder, parser and generation helper. The ~20 and ~10 for the frameworks are the snippets above, and leave out model setup and the prompt. The frameworks save real code, but less than those ratios suggest.

Timing on the three questions:

| Question | Scratch | LangChain | LangGraph |
|----------|---------|-----------|-----------|
| Math calculation | ~2s | ~3s | ~3s |
| Weather query | ~2s | ~3s | ~3s |
| Web search | ~2s | ~3s | ~3s |

The frameworks were about a second slower per question. I originally attributed that to abstraction overhead. I didn't profile it, though, and the more likely cause is that the framework prompts are longer and the runs may have taken a different number of model calls; with a local model, inference dominates everything. Treat these as rough wall-clock numbers from three questions, not a benchmark. I also can't confirm from my notes how the prebuilt LangGraph run handled tool calls with TinyLlama, given that it expects structured tool-call output.

What I didn't measure is the thing that matters most: how often each version actually finished the task with the right answer. With TinyLlama struggling to follow the ReAct format at all, the same model failure hits all three implementations. A framework can recover from a malformed action more gracefully, but it can't make the model produce a good one.

## Which one would I use?

For an agent this small, the Python loop. I can see every prompt, and when something breaks, the cause is in front of me. It isn't always in my code; it's often the model, the tokenizer or the generation settings. But I don't have to dig through an executor to find out which.

I'd move to LangChain for its integrations: when I want a vector store, a document loader or a hosted model behind a standard interface without writing the glue myself. I'd move to LangGraph when the control flow stops being a simple loop: a failed tool call that should take a different path, a step that needs human approval, or a run that has to survive a restart.

What none of the three fixes is the model. If TinyLlama keeps getting the format wrong, the obvious next experiment is to put a tool-calling LoRA like the one from [Part 5](/2025/12/13/fine-tuning-tool-use/) back into the loop and count how often it finishes.

## References

1. Yao, S., et al. "ReAct: Synergizing Reasoning and Acting in Language Models." ICLR 2023. [arXiv:2210.03629](https://arxiv.org/abs/2210.03629)
2. [LangChain documentation](https://python.langchain.com/docs/introduction/) and the [LangChain v1 migration guide](https://docs.langchain.com/oss/python/migrate/langchain-v1)
3. [LangGraph documentation](https://langchain-ai.github.io/langgraph/)
4. The full code for this post is available at [github.com/mrrostam/sft-lora](https://github.com/mrrostam/sft-lora)
