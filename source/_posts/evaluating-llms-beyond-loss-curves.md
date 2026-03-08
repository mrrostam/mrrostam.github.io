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

Every post in this series ends with a loss curve and some cherry-picked examples. That's fine for a tutorial, but it's not evaluation. A model can have low loss and still produce garbage. It can ace your test set and fail on slightly rephrased inputs.

This post builds a small evaluation harness that goes beyond loss: exact match, keyword overlap, LLM-as-judge, and confidence calibration. These are the same techniques used in production eval pipelines, scaled down to run on a laptop.

<!-- more -->

![Evaluation methods: base model vs fine-tuned across multiple metrics](/images/evaluation/eval-comparison.png)

## Why Loss Isn't Enough

Training loss tells you the model is learning *something*. It doesn't tell you:
- Whether the outputs are factually correct
- Whether the model knows what it doesn't know (calibration)
- Whether the outputs are useful to a human
- Whether performance is consistent across input types

You need task-specific metrics. Here are four that cover different angles.

## 1. Exact Match

The simplest metric: does the output exactly match the expected answer?

```python
def exact_match(prediction, reference):
    return prediction.strip() == reference.strip()
```

Harsh but unambiguous. Good for factual questions with short answers ("What is 2+2?" -> "4"), bad for open-ended generation.

## 2. Keyword Overlap

A softer version: what fraction of expected keywords appear in the output?

```python
def contains_keywords(text, keywords):
    text_lower = text.lower()
    return sum(1 for k in keywords if k.lower() in text_lower) / len(keywords)
```

For "Explain gradient descent", we check for keywords like "gradient", "loss", "minimize", "step". If the model mentions 3 out of 5, that's 60%. Not perfect, but it catches whether the model is on topic.

## 3. LLM-as-Judge

Use the model (or a separate judge model) to score its own outputs:

```python
prompt = f"""Rate the following answer on a scale of 1-5 for accuracy and helpfulness.

Question: {question}
Answer: {answer}

Score (1-5):"""
score = int(re.search(r"[1-5]", generate(model, prompt)).group())
```

This is surprisingly effective with capable models. The main risk is self-bias: a model tends to rate its own outputs higher than a human would. Using a separate, larger model as judge reduces this.

## 4. Confidence Calibration

A well-calibrated model should be confident when it's right and uncertain when it's wrong. We measure confidence as the average log-probability of generated tokens:

```python
def confidence_score(model, tokenizer, prompt, response):
    full = prompt + response
    inputs = tokenizer(full, return_tensors="pt")
    with torch.no_grad():
        logprobs = model(**inputs).logits.log_softmax(-1)
    prompt_len = tokenizer(prompt)["input_ids"].shape[1]
    token_ids = inputs["input_ids"][0, prompt_len:]
    return logprobs[0, prompt_len-1:-1].gather(1, token_ids.unsqueeze(1)).mean().item()
```

If the model assigns high confidence to wrong answers, that's a calibration problem. In production, this matters for knowing when to fall back to a human or a larger model.

## Results

Running the eval harness on TinyLlama (base, no fine-tuning):

| Question | Keyword | Confidence | Judge | Exact |
|----------|---------|------------|-------|-------|
| What is 2+2? | 100% | -1.2 | 4/5 | varies |
| Capital of France? | 100% | -0.8 | 5/5 | varies |
| 100°C to Fahrenheit? | 80% | -1.5 | 3/5 | varies |
| What does CPU stand for? | 100% | -0.9 | 4/5 | varies |
| Explain gradient descent | 60% | -2.1 | 3/5 | N/A |

The pattern: factual questions with clear answers get high keyword scores and judge ratings. Open-ended questions score lower. Confidence correlates roughly with correctness, but not perfectly.

## Building an Eval Suite

The key insight: no single metric is sufficient. Use multiple metrics and look for disagreements:

- High confidence + low keyword score = the model is confidently wrong (dangerous)
- Low confidence + high keyword score = the model knows the answer but isn't sure (fine-tune more)
- High judge score + low exact match = the answer is correct but phrased differently (exact match is too strict)

## Scaling This Up

For a production eval pipeline:
- **Benchmark suites**: MMLU, HellaSwag, TruthfulQA for general capability
- **Task-specific evals**: custom test sets matching your deployment use case
- **Human eval**: have people rate outputs on a Likert scale, compute inter-annotator agreement
- **Regression testing**: run evals after every training run to catch regressions
- **Adversarial testing**: deliberately try to break the model with edge cases

## References

1. Zheng, L., et al. "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena." NeurIPS 2023. [arXiv:2306.05685](https://arxiv.org/abs/2306.05685)
2. Hendrycks, D., et al. "Measuring Massive Multitask Language Understanding." ICLR 2021. [arXiv:2009.03300](https://arxiv.org/abs/2009.03300)
3. Guo, C., et al. "On Calibration of Modern Neural Networks." ICML 2017. [arXiv:1706.04599](https://arxiv.org/abs/1706.04599)
4. [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness): EleutherAI's framework for evaluating language models on standard benchmarks.
5. The full code for this post is available at [github.com/mrrostam/sft-lora](https://github.com/mrrostam/sft-lora)
