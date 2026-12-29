---
published: false
title: "Knowledge Distillation in PyTorch: Training on Token Probabilities"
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

Suppose a language model gives the next token `function` a 60% probability and `method` 30%. If I save its generated answer and fine-tune another model on that text, the student only ever sees `function`. It never learns that `method` was a close second.

Knowledge distillation trains on both, along with every other token the teacher considered. This post implements the classic version from [Hinton et al. (2015)](https://arxiv.org/abs/1503.02531) in PyTorch for causal LMs, and runs it on TinyLlama.

<!-- more -->

![Knowledge distillation: teacher model transfers soft probabilities to student](/images/distillation/distillation-diagram.png)

## What the teacher knows about the next token

Ordinary SFT uses hard labels. At each position, the target is the token that actually came next, with probability 1, and everything else gets 0. The loss is cross-entropy against that one-hot vector.

A teacher model gives you more: a full probability distribution over the vocabulary at every position. In the example above, the hard label says "`function`, nothing else". The teacher's distribution says "`function` is likely, `method` is also quite plausible here, and these other 32,000 tokens mostly aren't." That relative information about the wrong answers is what Hinton et al. called dark knowledge. It doesn't mean the two words are synonyms, only that the teacher considers both reasonable continuations in this context.

It helps to be precise about terms. Training a student on text the teacher generated is also distillation, usually called sequence-level distillation, and mechanically it's just SFT on teacher outputs. What this post does is token-level distillation: matching the teacher's probabilities at every position. That needs the teacher's logits, not just its text.

## What temperature changes

Real teacher distributions are often much more peaked than 60/30: something like 95% on one token and 5% spread across everything else. At that point the soft target looks almost like a one-hot label, and the information about the runner-ups is buried in tiny probabilities.

Temperature fixes that by dividing the logits by $T$ before the softmax. Here's the same three-token distribution at three temperatures:

| Token | $T = 1$ | $T = 2$ | $T = 4$ |
|---|---:|---:|---:|
| `function` | 0.60 | 0.47 | 0.40 |
| `method` | 0.30 | 0.33 | 0.34 |
| other | 0.10 | 0.19 | 0.26 |

Raising the temperature gives lower-ranked tokens more weight, so the student is pushed harder to match the teacher's opinion about them. The ranking never changes. Too high, though, and everything flattens toward uniform and the target stops saying much. $T$ is a hyperparameter; I used 2.

## Combining KL divergence and cross-entropy

The distillation loss mixes two terms:

<div>
$$
\mathcal{L} = \alpha \cdot T^2 \cdot \text{KL}\left(p_{\text{teacher}}^{T} \Vert p_{\text{student}}^{T}\right) + (1 - \alpha) \cdot \mathcal{L}_{\text{CE}}
$$
</div>

The KL term pulls the student's softened distribution toward the teacher's. The cross-entropy term is ordinary SFT on the real next tokens, which keeps the student anchored to the data. $\alpha$ sets the balance.

The $T^2$ is easy to skip and shouldn't be. The gradient of the softened KL with respect to the student's logits scales roughly as $1/T^2$, so without the correction, raising the temperature would also silently shrink the KL term's influence relative to cross-entropy. Multiplying by $T^2$ keeps the balance set by $\alpha$ roughly independent of $T$.

In code, the two things to get right are alignment and normalization. Logits at position $t$ predict token $t+1$, so both sets of logits need to be shifted the same way the labels are. And the KL should be averaged over the same valid positions as the cross-entropy, or the weighting $\alpha$ won't mean what you think:

```python
import torch
import torch.nn.functional as F

teacher.eval()  # no_grad alone doesn't turn off dropout

def distill_loss(student, teacher, input_ids, attention_mask, labels, T=2.0, alpha=0.5):
    with torch.no_grad():
        t_logits = teacher(input_ids=input_ids, attention_mask=attention_mask).logits
    s_logits = student(input_ids=input_ids, attention_mask=attention_mask).logits

    # Shift so position t predicts token t+1; drop prompt/padding positions (-100)
    s_logits, t_logits = s_logits[:, :-1], t_logits[:, :-1]
    targets = labels[:, 1:]
    mask = targets != -100

    ce = F.cross_entropy(s_logits[mask], targets[mask])

    s_logp = F.log_softmax(s_logits[mask] / T, dim=-1)
    t_logp = F.log_softmax(t_logits[mask] / T, dim=-1)
    kl = F.kl_div(s_logp, t_logp, log_target=True, reduction="none").sum(-1).mean()

    kl_scaled = (T ** 2) * kl
    return alpha * kl_scaled + (1 - alpha) * ce, kl_scaled, ce
```

The `.sum(-1).mean()` is the important line. It sums the KL over the vocabulary, which gives one KL value per position, then averages over valid positions, exactly as `cross_entropy` does. The tempting shortcut, `F.kl_div(..., reduction="batchmean")` on the full `[batch, seq, vocab]` tensor, sums over every position and divides only by batch size. That makes the KL term grow with sequence length and quietly changes the effective $\alpha$.

> **Correction (2026-12-28):** The loss code first published with this post did exactly that: `batchmean` on the unshifted, unmasked `[batch, seq, vocab]` logits. The results table below comes from that code.

This also assumes the teacher and student share a tokenizer. Elementwise KL only makes sense if index 1234 means the same token in both vocabularies. Two different architectures can share one; two similar architectures can have incompatible IDs. That, more than architecture, decides whether you can do token-level distillation directly.

## The experiment

To keep it runnable on a laptop, I used TinyLlama-1.1B-Chat as both teacher and student, with a LoRA adapter on the student. So this is self-distillation, and it makes nothing smaller. What it does demonstrate is the mechanics: the loss, the masking, and how the KL behaves. Swapping in a larger teacher with the same tokenizer is a one-line change.

```bash
# Generate training data from teacher
uv run distill-gendata --teacher TinyLlama/TinyLlama-1.1B-Chat-v1.0

# Train student with KL divergence
uv run distill-train --dataset data/distill_train.json --epochs 3
```

The data generator prompts the teacher with ML questions and saves 20 instruction-response pairs. Training used $\alpha = 0.5$ and $T = 2$ for 3 epochs.

With identical starting weights, there's a neat sanity check available. LoRA starts with its `B` matrix at zero, so at step 0 the student computes exactly what the teacher does, and with dropout off the KL should be essentially zero. In this setup, the KL term doesn't so much teach the student as keep it from drifting away from the original model while the cross-entropy term pulls it toward the data.

## Did the student learn anything useful?

| Epoch | Total Loss | KL Loss | CE Loss |
|-------|-----------|---------|---------|
| 1 | 3.21 | 1.84 | 4.58 |
| 2 | 2.15 | 0.92 | 3.38 |
| 3 | 1.73 | 0.61 | 2.85 |

The columns are consistent: total is half KL plus half CE in every row, so the KL column already includes the $T^2$ factor. Both terms fall. KL drops by about two thirds and CE by about 38%.

I originally wrote that KL falls faster because matching the teacher is an easier target. The table doesn't support that. The two terms have different scales and different minimums, and in absolute terms CE actually fell more. Comparing their rates of decline says nothing about which task is easier.

Something else in the table deserves a closer look. Given the sanity check above, I'd expect the KL to start near zero, and an epoch-1 average of 1.84 is higher than that. Some of it is drift introduced during training, but I didn't log the KL before the first step, and the KL in this table was computed with the `batchmean` normalization described above, so it is summed over positions and not comparable to a per-token value. If you reproduce this, log the step-0 KL first. If it isn't close to zero for identical models, something in your masking, shifting or dropout settings is off.

What the table can't tell you is whether the student got better at anything. Twenty examples and three epochs is a demonstration of the loss, not an evaluation. To claim distillation helped, I'd need an SFT baseline trained on the same 20 teacher responses (sequence-level distillation) and a set of held-out questions to compare their answers. I didn't run that.

## When I'd use distillation

Token-level distillation costs an extra teacher forward pass per training step and needs access to the teacher's logits, which rules out most API-only models. It also needs a shared vocabulary. When those conditions hold and the teacher is substantially better than the student, matching its full distribution gives the student more signal per example than its text alone. When you only have the teacher's text, sequence-level distillation, plain SFT on teacher outputs, is the option you have, and it's how a lot of instruction data for small models gets made.

## What's next

My teacher and student both have 1.1 billion parameters, so this experiment didn't make TinyLlama any smaller. There's a more direct way to shrink a model I've already fine-tuned: store its weights in fewer bits. In the [next post](/2026/01/20/quantizing-your-own-model/), I convert my merged TinyLlama checkpoint to GGUF, quantize it with llama.cpp and measure the result.

## References

1. Hinton, G., Vinyals, O., & Dean, J. "Distilling the Knowledge in a Neural Network." NeurIPS Workshop 2015. [arXiv:1503.02531](https://arxiv.org/abs/1503.02531)
2. Gu, Y., et al. "MiniLLM: Knowledge Distillation of Large Language Models." ICLR 2024. [arXiv:2306.08543](https://arxiv.org/abs/2306.08543). Uses the reverse KL, which makes the student focus on the teacher's main modes instead of covering all of them.
3. The full code for this post is available at [github.com/mrrostam/sft-lora](https://github.com/mrrostam/sft-lora)
