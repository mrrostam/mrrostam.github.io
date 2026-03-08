---
title: "Reward Modeling: Scoring LLM Outputs"
date: 2025-12-05
updated: 2025-12-19
mathjax: true
toc: true
tags:
  - machine-learning
  - llm
  - rlhf
  - pytorch
categories:
  - Machine Learning
---

In [the DPO post](/2025/11/13/dpo-preference-optimization/), I used DPO to skip the reward model entirely. DPO's whole selling point is that you don't need one. But building a reward model completes the picture of how RLHF actually works, and it lets us do something interesting: compare the explicit reward model's scores to DPO's implicit reward and see if they agree.

<!-- more -->

<!-- toc -->

## What Is a Reward Model?

A reward model takes a (prompt, response) pair and outputs a scalar score representing how "good" the response is. In the RLHF pipeline, this score is what PPO optimizes against.

Architecturally, you take a pretrained language model, strip the LM head, and replace it with a single linear layer that projects the last hidden state to a scalar:

![Reward model architecture: transformer body to last-token hidden state to scalar reward](/images/reward/architecture.png)

The key detail: we extract the hidden state at the **last non-padding token**, not the last position. That single number is the reward.

## The Bradley-Terry Loss

Given a preferred response $y_w$ and a dispreferred response $y_l$, the loss is:

{% raw %}
$$\mathcal{L}_{\text{RM}} = -\log \sigma(r_\phi(x, y_w) - r_\phi(x, y_l))$$
{% endraw %}

This pushes the model to assign a higher score to the preferred response. It is the same loss used in Elo rating systems: the probability that "player A beats player B" depends on the difference in their ratings. And it is the same Bradley-Terry model that [DPO builds on](/2025/11/13/dpo-preference-optimization/).

## Implementation

### The Reward Head

```python
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

class RewardModel(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.model = base_model.model  # transformer body, no LM head
        self.reward_head = nn.Linear(base_model.config.hidden_size, 1, bias=False)

    def forward(self, input_ids, attention_mask):
        hidden = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        # Use last non-padding token
        seq_lengths = attention_mask.sum(dim=1) - 1
        last_hidden = hidden[torch.arange(hidden.size(0)), seq_lengths]
        return self.reward_head(last_hidden).squeeze(-1)
```

`base_model.model` gives us the transformer body without the language modeling head. We add our own `reward_head` that maps from hidden dimension (2048 for TinyLlama) to a single scalar.

### Training

The training loop processes preference pairs and applies the Bradley-Terry loss:

```python
import torch.nn.functional as F

base = AutoModelForCausalLM.from_pretrained(
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0", dtype=torch.float32
)
model = RewardModel(base).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)

for epoch in range(2):
    model.train()
    correct, total = 0, 0
    for batch in train_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        r_chosen = model(batch["chosen_ids"], batch["chosen_mask"])
        r_rejected = model(batch["rejected_ids"], batch["rejected_mask"])

        loss = -F.logsigmoid(r_chosen - r_rejected).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        correct += (r_chosen > r_rejected).sum().item()
        total += r_chosen.shape[0]

    print(f"Epoch {epoch+1}  Train acc={correct/total:.3f}")
```

Beyond the loss, we track **pairwise accuracy**: what fraction of the time does the reward model correctly rank the chosen response above the rejected one?

## Results

Training on the same 500 preference pairs from [the DPO post](/2025/11/13/dpo-preference-optimization/) (JSON preferred over free-text), split 80/20:

![Reward model training loss on log scale: drops 3 orders of magnitude in 2 steps](/images/reward/training-loss.png)

The loss drops from 0.52 to near-zero in about 5 steps, reaching 100% pairwise accuracy on both train and validation by the end of epoch 1. On a log scale you can see the loss continues to decrease through epoch 2, but the model has already learned the preference perfectly.

This makes sense: the distinction between JSON and free-text is unambiguous. A more nuanced preference task (e.g., "helpful vs. slightly less helpful") would be much harder and would not converge this fast.

## Comparing Explicit vs. Implicit Rewards

Here is the interesting part. DPO defines an implicit reward:

{% raw %}
$$r_{\text{implicit}}(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$$
{% endraw %}

We can compute this from the DPO-trained model and compare it to the explicit reward model's scores. I tested on three prompts, including Kafka which was not in the training data:

![Explicit reward model scores vs DPO implicit reward across three prompts](/images/reward/explicit-vs-implicit.png)

The absolute scales differ (the explicit reward model produces scores in the +/-10 range, while the implicit reward is in +/-3), but the **ranking is identical**: both consistently score JSON responses above free-text, even on unseen topics. This is exactly what the DPO paper predicts: DPO learns the same preference ordering as a reward model, just without training one explicitly.

A subtlety worth noting: computing the implicit reward correctly requires summing log-probability ratios over **response tokens only**, not the full sequence. If you average over the prompt tokens too, the signal gets diluted and the rankings can flip.

## The Full RLHF Picture

Now we have all the pieces:

| Post | What | Role in RLHF |
|------|------|-------------|
| [SFT](/2025/11/01/sft-lora-fine-tuning/) | Supervised fine-tuning | Step 1: teach base behavior |
| This post | Reward model | Step 2: learn to score responses |
| (PPO) | Policy optimization | Step 3: optimize against reward |
| [DPO](/2025/11/13/dpo-preference-optimization/) | Direct preference optimization | Steps 2+3 combined |

DPO replaces the reward model + PPO with a single loss. But understanding the reward model helps you appreciate what DPO is doing under the hood.

## When to Use an Explicit Reward Model

- **Best-of-N sampling**: generate N responses, score them all, return the highest
- **Data filtering**: score a large dataset and keep only high-reward examples for SFT
- **Online RLHF with PPO**: when you need a reward signal during generation
- **Debugging**: inspect what the model has learned to value

## References

1. Ouyang, L., et al. "Training language models to follow instructions with human feedback." NeurIPS 2022. [arXiv:2203.02155](https://arxiv.org/abs/2203.02155)
2. Rafailov, R., et al. "Direct Preference Optimization: Your Language Model is Secretly a Reward Model." NeurIPS 2023. [arXiv:2305.18290](https://arxiv.org/abs/2305.18290)
3. Bradley, R. A. & Terry, M. E. "Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons." Biometrika, 1952.
4. The full code for this post is available at [github.com/mrrostam/blog-code/reward](https://github.com/mrrostam/blog-code/tree/main/reward)
