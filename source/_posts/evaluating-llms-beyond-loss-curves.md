---
published: false
title: "Evaluating LLMs Beyond Loss Curves"
date: 2026-01-27
tags:
  - machine-learning
  - llm
  - evaluation
  - pytorch
categories:
  - Machine Learning
---

> "Gradient descent takes a step in the direction of the gradient to minimize the loss."

Imagine a model gives that answer. It contains every keyword I listed for gradient descent (gradient, loss, minimize, step), so a keyword check would rate it highly, and it gets the one thing that matters backwards: gradient descent steps *against* the gradient.

Most posts in this series end with a loss curve and a few generated answers that I picked myself. You have no way of knowing how often the model got it wrong. So I built a small evaluation harness I could rerun after every fine-tune, with four kinds of score, and ran it on TinyLlama. The most useful thing it taught me was where those scores can't be trusted.

<!-- more -->

## What does a lower loss actually buy me?

Training loss is the average negative log-probability of the reference tokens. A lower loss means the model puts more probability on exactly the text in your dataset. It doesn't tell you whether a freshly generated answer is correct, whether it's useful, or whether the model will hold up on a rephrased question. Those are properties of generated outputs, so you have to generate outputs and score them.

## Four ways to score an answer

I started with the cheapest check I could write and worked up.

**Exact match.** Does the output equal the reference?

```python
def exact_match(prediction, reference):
    return prediction.strip() == reference.strip()
```

It's unambiguous and brutally strict. For "What is 2+2?", the answer `4` passes, and `4.`, `The answer is 4`, and `Four` all fail. It works for short factual answers when you control the output format, and it's useless for anything open-ended.

**Keyword coverage.** What fraction of the expected keywords appear?

```python
import re

def keyword_coverage(text, keywords):
    if not keywords:
        raise ValueError("need at least one keyword")
    text = text.lower()
    hits = sum(1 for k in keywords if re.search(rf"\b{re.escape(k.lower())}\b", text))
    return hits / len(keywords)
```

For "Explain gradient descent" I used five keywords, among them "gradient", "loss", "minimize" and "step". An answer that mentions three of them scores 60%. The word-boundary regex matters: plain substring matching would count "loss" inside "lossless". Coverage tells you whether the answer is on topic. As the opening example shows, it can't tell you whether it's right.

**LLM-as-judge.** Ask a model to grade the answer:

```python
JUDGE_PROMPT = """You are grading an answer to a question.

Question: {question}
Reference answer: {reference}
Answer to grade: {answer}

Score the answer from 1 to 5:
5 = correct and complete, 4 = correct with minor omissions,
3 = partly correct, 2 = mostly wrong, 1 = wrong or off-topic.
Reply with "Score: N" on the first line."""

def judge(generate, question, reference, answer):
    reply = generate(JUDGE_PROMPT.format(question=question, reference=reference, answer=answer))
    m = re.match(r"\s*Score:\s*([1-5])\b", reply)   # reply = generated text only
    return int(m.group(1)) if m else None             # count invalid replies separately
```

Two details make this less fragile than it looks. The judge gets a reference answer and a definition for each score, so a 3 means something. And the parser only looks at the generated continuation for an explicit `Score: N`. A loose `re.search(r"[1-5]", ...)` over the full output can match the "1" in "1 to 5" from the echoed prompt, or a digit in the explanation. Return `None` for unparseable replies and count them; a judge that ignores the format 20% of the time is telling you something.

The big risk is bias. A model grading its own answers tends to rate them generously, and judges in general have known biases toward longer and more confident-sounding answers ([Zheng et al., 2023](https://arxiv.org/abs/2306.05685)). A separate, stronger judge helps. Before trusting any judge, I'd grade 20 or so answers myself and check how often we agree.

**Token log-probability.** How likely did the model find its own answer? I take the mean log-probability of the generated tokens:

```python
import torch

@torch.no_grad()
def mean_logprob(model, tokenizer, prompt, max_new_tokens=128):
    inputs = tokenizer(prompt, return_tensors="pt")
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                         output_scores=True, return_dict_in_generate=True)
    prompt_len = inputs["input_ids"].shape[1]
    gen_ids = out.sequences[0, prompt_len:]
    logps = [torch.log_softmax(s[0], -1)[t] for s, t in zip(out.scores, gen_ids)]
    return torch.stack(logps).mean().item()
```

This uses the token IDs the model actually generated. Re-tokenizing `prompt + response` as one string, which is what my first version did, can split tokens differently at the boundary, and computing the prompt length with `tokenizer(prompt)["input_ids"].shape` fails outright, since without `return_tensors` you get a Python list.

I originally called this "confidence calibration". It isn't. Calibration is a property of many predictions together: among all the answers a model gives 80% confidence, about 80% should be correct ([Guo et al., 2017](https://arxiv.org/abs/1706.04599)). Measuring it needs correctness labels and a lot of examples. Mean log-probability is just how unsurprised the model was by its own text, and a model can be very unsurprised by a fluent, familiar falsehood.

## What TinyLlama scored

I ran the first version of the harness on base TinyLlama, with no fine-tuning, on five questions. These numbers come from that version (substring keyword matching, a judge prompt without a reference answer or rubric, and log-probabilities computed by re-tokenizing prompt plus response), and I haven't rerun them with the code above:

| Question | Keyword | Mean log-prob | Judge | Exact |
|----------|---------|------------|-------|-------|
| What is 2+2? | 100% | -1.2 | 4/5 | varies |
| Capital of France? | 100% | -0.8 | 5/5 | varies |
| 100°C to Fahrenheit? | 80% | -1.5 | 3/5 | varies |
| What does CPU stand for? | 100% | -0.9 | 4/5 | varies |
| Explain gradient descent | 60% | -2.1 | 3/5 | N/A |

Exact match came out differently across runs, which means generation was sampled, and "varies" isn't a result. The fix is either greedy decoding, so each question gets one True or False, or reporting matches out of N samples. I'd do both.

The open-ended question scores lowest on keywords and log-probability and ties for lowest with the judge, and the short factual ones score higher. With five questions and no human correctness labels, that's an illustration, not a pattern I can claim. I also can't say whether log-probability tracks correctness here, because nothing in the table measures correctness directly.

## Where the scores disagree

The useful part of running several scores is finding the questions where they disagree, then reading those answers. The disagreement tells you where to look. It doesn't tell you what's wrong.

Take the Fahrenheit question. Keyword coverage is 80% and the judge gives 3/5. That could be a correct answer phrased in a way that missed one keyword, or a wrong number surrounded by the right words. Keywords are the wrong tool for this question anyway. The answer is a number, 212°F, and a check that extracts the number and compares it would be both simpler and stricter.

Or take high log-probability with low keyword coverage. The tempting reading is "confidently wrong". It could equally be a correct paraphrase that uses different words from my keyword list. High judge score with an exact-match failure might be a correct paraphrase, or a judge mistake. Every combination has at least two explanations, and only reading the answer tells you which.

That's the main lesson of this small harness for me. The scores are cheap filters for deciding which answers to read, not replacements for reading them.

## What I'll rerun after every fine-tune

The most valuable thing to keep from this exercise is the question set, with reference answers and the outputs from each model version. After each fine-tune, I rerun the same questions with greedy decoding and look at the answers that changed. Five questions is far too few for that. A few dozen per task, including the ones that fooled the scorers, is where I'd start. For general capabilities, there's no point writing your own benchmark; [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) runs the standard ones like MMLU ([Hendrycks et al., 2021](https://arxiv.org/abs/2009.03300)).

Some tasks let you skip judging entirely. If a model writes a calculator call, you can execute it and check the result. In the next post, [Building an Agent Loop from Scratch](/2026/02/08/building-agent-loop-from-scratch/), I give the model tools it can actually run.

## References

1. Zheng, L., et al. "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena." NeurIPS 2023. [arXiv:2306.05685](https://arxiv.org/abs/2306.05685)
2. Hendrycks, D., et al. "Measuring Massive Multitask Language Understanding." ICLR 2021. [arXiv:2009.03300](https://arxiv.org/abs/2009.03300)
3. Guo, C., et al. "On Calibration of Modern Neural Networks." ICML 2017. [arXiv:1706.04599](https://arxiv.org/abs/1706.04599)
4. [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness): EleutherAI's framework for evaluating language models on standard benchmarks.
5. The full code for this post is available at [github.com/mrrostam/sft-lora](https://github.com/mrrostam/sft-lora)
