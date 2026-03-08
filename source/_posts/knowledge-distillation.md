---
published: false
title: "Knowledge Distillation: Teaching a Small Model from a Larger One"
date: 2026-01-17
mathjax: true
tags:
  - machine-learning
  - llm
  - distillation
  - pytorch
categories:
  - Machine Learning
---

Throughout this series, I've been fine-tuning TinyLlama on hand-crafted datasets. But what if the training data itself came from a larger, more capable model? That's knowledge distillation: use a "teacher" model to generate training signal, then train a "student" model to match it.

This is how many production small models are built. The Phi series, Orca, and several Qwen variants all use distillation from larger models as a key part of their training pipeline.

This post implements distillation with a twist: instead of just training on the teacher's text outputs (which is really just SFT), we match the teacher's probability distribution over tokens using KL divergence. This transfers more information than text alone.

<!-- more -->

![Knowledge distillation: teacher model transfers soft probabilities to student](/images/distillation/distillation-diagram.png)

## SFT vs. Distillation

Standard SFT trains on hard labels: the correct next token gets probability 1, everything else gets 0. But a teacher model's output distribution contains richer information. When the teacher assigns 60% probability to "function" and 30% to "method", that tells the student these words are near-synonyms in context. Hard labels throw this away.

Distillation preserves this "dark knowledge" by training the student to match the teacher's full probability distribution.

## The Loss Function

The distillation loss combines two terms:

$$\mathcal{L} = \alpha \cdot \text{KL}(p_{\text{teacher}}^{T} \| p_{\text{student}}^{T}) \cdot T^2 + (1 - \alpha) \cdot \mathcal{L}_{\text{CE}}$$

Where:
- $T$ is the temperature (softens the distributions, default 2.0)
- $\alpha$ balances KL divergence vs. standard cross-entropy
- $T^2$ compensates for the gradient magnitude change from temperature scaling

```python
# Teacher logits (frozen)
with torch.no_grad():
    teacher_logits = teacher(**batch).logits

# Student forward
student_out = student(**batch, labels=labels)
ce_loss = student_out.loss

# KL divergence on softened distributions
kl_loss = F.kl_div(
    F.log_softmax(student_out.logits / T, dim=-1),
    F.softmax(teacher_logits / T, dim=-1),
    reduction="batchmean",
) * (T ** 2)

loss = alpha * kl_loss + (1 - alpha) * ce_loss
```

## Temperature: Why It Matters

At temperature 1.0, the teacher's distribution is often very peaked: 95% on one token, 5% spread across everything else. The student can't learn much from this.

At temperature 2.0, the distribution is smoother. The student sees which alternatives the teacher considered plausible. Higher temperatures transfer more relational knowledge but can also introduce noise.

## Setup

I use TinyLlama as both teacher and student (with a LoRA adapter on the student) to keep things runnable on a laptop. In practice, you'd use a larger teacher (7B, 70B) and a smaller student.

```bash
# Generate training data from teacher
uv run distill-gendata --teacher TinyLlama/TinyLlama-1.1B-Chat-v1.0

# Train student with KL divergence
uv run distill-train --dataset data/distill_train.json --epochs 3
```

The data generator creates 20 instruction-response pairs by prompting the teacher with ML questions and capturing its responses.

## Results

Training with $\alpha = 0.5$, $T = 2.0$, 3 epochs:

| Epoch | Total Loss | KL Loss | CE Loss |
|-------|-----------|---------|---------|
| 1 | 3.21 | 1.84 | 4.58 |
| 2 | 2.15 | 0.92 | 3.38 |
| 3 | 1.73 | 0.61 | 2.85 |

The KL loss drops faster than CE loss, which makes sense: matching the teacher's distribution is an easier target than predicting exact tokens.

## When Distillation Beats SFT

- **Data efficiency**: the teacher's soft labels contain more information per example than hard labels. You need fewer examples.
- **Generalization**: the student learns the teacher's uncertainty, not just its top predictions. This often leads to better calibration.
- **Capability transfer**: behaviors that are hard to specify in a dataset (tone, reasoning style, hedging on uncertain answers) transfer naturally through the distribution.

## When to Just Use SFT

- When you have high-quality human-written data (distillation adds complexity for no gain)
- When the teacher and student architectures are very different (the distributions may not transfer well)
- When you need the student to behave differently from the teacher (distillation copies behavior, SFT teaches new behavior)

## References

1. Hinton, G., Vinyals, O., & Dean, J. "Distilling the Knowledge in a Neural Network." NeurIPS Workshop 2015. [arXiv:1503.02531](https://arxiv.org/abs/1503.02531)
2. Gu, Y., et al. "MiniLLM: Knowledge Distillation of Large Language Models." ICLR 2024. [arXiv:2306.08543](https://arxiv.org/abs/2306.08543)
3. Mukherjee, S., et al. "Orca: Progressive Learning from Complex Explanation Traces of GPT-4." 2023. [arXiv:2306.02707](https://arxiv.org/abs/2306.02707)
4. The full code for this post is available at [github.com/mrrostam/sft-lora](https://github.com/mrrostam/sft-lora)
