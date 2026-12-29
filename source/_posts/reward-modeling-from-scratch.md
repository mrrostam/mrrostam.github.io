---
title: "Reward Modeling: Does an Explicit Scorer Agree with DPO?"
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

My reward model hit 100% validation accuracy within the first epoch. Every preferred answer in its training data was JSON and every rejected one was prose, though, so a classifier that checked for an opening brace might have done just as well.

The more interesting question was whether it would agree with the model I trained with [DPO](/2025/11/13/dpo-preference-optimization/). DPO skips the reward model, but the DPO paper's title says your language model is secretly one. So I trained an explicit reward model on the same preference pairs and scored the same answers with both.

<!-- more -->

<!-- toc -->

## What does a reward model learn?

A reward model maps a (prompt, response) pair to a single number, trained so that responses people preferred score higher than ones they rejected. In classic RLHF, PPO then optimizes the policy against that number.

My preference data is the set from the DPO post: 500 synthetic pairs where the prompt is "Describe X in structured format.", the chosen answer is JSON like `{"name": "Python", "category": "programming language", "features": ["dynamic typing", "GC"]}`, and the rejected answer is the same facts in a prose template.

The training signal is the Bradley-Terry model again. The probability that $y_w$ beats $y_l$ is a sigmoid of the score difference, and the loss is its negative log:

<div>
$$
\mathcal{L}_{\text{RM}} = -\log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big)
$$
</div>

Only the difference matters. If the chosen answer scores 1 point higher, the model says it wins with probability $\sigma(1) \approx 0.73$. At 3 points it's about 0.95. Adding the same constant to both scores changes nothing, which is why reward values from different prompts aren't directly comparable. Keep that in mind for the comparison later.

## Turning TinyLlama into a scorer

The architecture is a language model with the vocabulary head replaced by a linear layer that outputs one number:

![Reward model architecture: transformer body to last-token hidden state to scalar reward](/images/reward/architecture.png)

Which hidden state goes into the head? In a causal transformer, each position only attends to tokens before it, so the last real token is the only position that has seen the entire prompt and response. That's the one we use. With right padding, the final *position* in a batch row is usually a pad token, so we index the last non-padding token instead:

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
        # Index of the last non-padding token (assumes right padding)
        seq_lengths = attention_mask.sum(dim=1) - 1
        last_hidden = hidden[torch.arange(hidden.size(0)), seq_lengths]
        return self.reward_head(last_hidden).squeeze(-1)
```

The head maps TinyLlama's 2048-dimensional hidden state to a scalar. The `attention_mask.sum() - 1` trick only works if padding is on the right, so set `tokenizer.padding_side = "right"` explicitly. With left padding it would pick a hidden state somewhere in the middle of the sequence, and the model would still train, just on the wrong signal.

One thing to be aware of: the diagram labels the transformer body as frozen, but the training code below passes `model.parameters()` to the optimizer, which includes the whole body. As written, it fine-tunes all 1.1B parameters plus the head. Freezing the body and training only the head is a much cheaper variant, and with a signal this easy it would probably also work.

## Training on 500 preference pairs

Each step scores the chosen and rejected answers and applies the loss. I also counted how often the chosen answer scored higher, which is pairwise accuracy:

```python
import torch.nn.functional as F

base = AutoModelForCausalLM.from_pretrained(
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0", dtype=torch.float32
)
model = RewardModel(base).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)

for epoch in range(2):
    model.train()
    for batch in train_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        r_chosen = model(batch["chosen_ids"], batch["chosen_mask"])
        r_rejected = model(batch["rejected_ids"], batch["rejected_mask"])
        loss = -F.logsigmoid(r_chosen - r_rejected).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


@torch.no_grad()
def pairwise_accuracy(model, loader):
    model.eval()
    correct = total = 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        r_c = model(batch["chosen_ids"], batch["chosen_mask"])
        r_r = model(batch["rejected_ids"], batch["rejected_mask"])
        correct += (r_c > r_r).sum().item()
        total += r_c.numel()
    return correct / total
```

Measure accuracy in a separate pass like this, after the epoch, rather than accumulating it during training. A running count mixes predictions from early and late in the epoch, which is a different number from the accuracy of the final checkpoint. The training loop I actually ran used a running count, so the training accuracy reported below is that kind of number.

The split was 80/20, so 400 pairs for training and 100 for validation, for 2 epochs at learning rate $10^{-5}$.

## Why validation accuracy hit 100%

![Reward model training loss on log scale: drops 3 orders of magnitude in 2 steps](/images/reward/training-loss.png)

The loss starts at 0.52 and falls below $10^{-3}$ by the second step. From around step 35 it sits on a floor below $10^{-6}$ with a few small spikes. Pairwise accuracy reached 100% on both train and validation by the end of epoch 1.

I wouldn't read that as the model having learned what a good answer is. Every chosen response starts with `{` and every rejected one starts with a topic name followed by "is a". The shortcut is available from the first token, and a 1.1B model finds it almost immediately. On top of that, the generator samples topics, features and templates with replacement, so the 80/20 split almost certainly put identical pairs in both sets. That 100% tells you the model separates the two formats in this data, not much more.

## Does DPO agree?

DPO's implicit reward is the $\beta$-scaled log-probability ratio between the trained policy and the reference:

<div>
$$
r_{\text{implicit}}(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}
$$
</div>

Computing it reuses `get_log_probs` from the DPO post, which sums log-probabilities over the response tokens only:

```python
@torch.no_grad()
def implicit_reward(policy, ref_model, input_ids, attention_mask, prompt_len, beta=0.1):
    pi = get_log_probs(policy, input_ids, attention_mask, prompt_len)
    ref = get_log_probs(ref_model, input_ids, attention_mask, prompt_len)
    return beta * (pi - ref)
```

Why response tokens only? For a sum, including the prompt would add the same amount to the chosen and rejected scores, which cancels in the difference. The real problem is averaging. If you divide by sequence length and the JSON and prose answers have different lengths, the denominators differ and the ranking can flip. Sum over the response, as the equation says.

I scored a JSON and a prose answer for three prompts with both models. Python and Redis are in the training topics; Kafka isn't:

![Explicit reward model scores vs DPO implicit reward across three prompts](/images/reward/explicit-vs-implicit.png)

| Prompt | Explicit JSON | Explicit prose | DPO JSON | DPO prose |
|---|---:|---:|---:|---:|
| Python | 10.1 | −8.1 | 3.0 | −2.7 |
| Redis | 9.8 | −9.4 | 3.1 | −1.9 |
| Kafka | 9.7 | −8.9 | 2.7 | −1.3 |

## What the three examples actually tell us

Both models preferred JSON in all three pairwise comparisons, including Kafka. Take Kafka: the explicit model's margin is $9.7 - (-8.9) = 18.6$, and DPO's is $2.7 - (-1.3) = 4.0$. Through the sigmoid, both are confident. You shouldn't compare the magnitudes, though. The explicit scores live in roughly $\pm 10$ and the implicit ones in roughly $\pm 3$, and the implicit scale is set by $\beta = 0.1$. Change $\beta$ and the DPO numbers rescale.

The two models don't produce the same ordering across all six answers. The explicit model scores Python's JSON above Redis's; DPO puts Redis's slightly higher. As above, Bradley-Terry only pins down differences within a prompt, so cross-prompt comparisons aren't meaningful for either model.

I first wrote that this is "exactly what the DPO paper predicts." That's too strong. The paper shows that the KL-constrained RLHF objective can be rewritten in terms of the policy, which is why the implicit reward exists. It doesn't promise that two separately trained finite models will agree on new inputs. Three examples where the answer is "JSON wins" are consistent with the shared objective and tell us little about how often the two would disagree on harder pairs.

## Where an explicit reward model earns its keep

DPO is the simpler training method when all you want is a better policy. A separate scorer is useful when you want to score things outside of training. The common case is best-of-N reranking: sample N answers from the policy, score each, return the best. The same scorer can filter a dataset before SFT or provide the reward for online RL.

What I still don't know is whether either model would prefer a correct answer over a convincing piece of JSON with wrong facts, like [the SFT model's](/2025/11/01/sft-lora-fine-tuning/) description of Go. Neither saw a pair like that. It matters more when the JSON is a function call, where a wrong field means calling the wrong thing. That's a question I want to come back to when the model starts picking between tools and filling in their arguments.

## References

1. Ouyang, L., et al. "Training language models to follow instructions with human feedback." NeurIPS 2022. [arXiv:2203.02155](https://arxiv.org/abs/2203.02155)
2. Rafailov, R., et al. "Direct Preference Optimization: Your Language Model is Secretly a Reward Model." NeurIPS 2023. [arXiv:2305.18290](https://arxiv.org/abs/2305.18290)
3. Bradley, R. A. & Terry, M. E. "Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons." Biometrika, 1952.
4. The full code for this post is available at [github.com/mrrostam/blog-code/reward](https://github.com/mrrostam/blog-code/tree/main/reward)
