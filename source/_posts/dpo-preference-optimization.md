---
title: "Teaching a Small LLM to Prefer JSON Over Prose with DPO"
date: 2025-11-13
updated: 2025-11-28
mathjax: true
toc: true
tags:
  - machine-learning
  - llm
  - fine-tuning
  - rlhf
  - pytorch
categories:
  - Machine Learning
---

After three epochs of DPO, TinyLlama's validation loss was down to 0.003. I asked it to describe Kafka, a topic that wasn't in my training data, and got back a JSON object that parsed cleanly. Then I noticed it had dropped the `category` field my application expects and invented a `description` field instead.

![Base model produces prose, DPO model produces structured JSON for an unseen topic](/images/dpo/before-after.png)

In [the previous post](/2025/11/01/sft-lora-fine-tuning/) I taught the same model to answer in JSON with supervised fine-tuning, which meant writing the exact answer for every prompt. This time I only told it which of two answers I liked better. That's preference optimization, and DPO is the simplest way to do it.

<!-- more -->

<!-- toc -->

## One prompt, two answers

Each training example is a prompt with a chosen answer $y_w$ and a rejected answer $y_l$:

![A single preference pair: structured JSON is chosen over free-form prose (illustrative example)](/images/dpo/preference-pair.png)

The classic way to learn from pairs like this is RLHF: fit a reward model to the preferences, then run PPO, which keeps sampling fresh answers from the policy, scoring them, and updating. DPO ([Rafailov et al., 2023](https://arxiv.org/abs/2305.18290)) trains directly on the saved pairs. No reward model, no sampling during training.

My pairs were synthetic. The chosen answer is the JSON object from the SFT post, and the rejected answer fills one of two prose templates with the same facts:

```python
import json
import random

REJECTED_TEMPLATES = [
    "{name} is a popular {category}. It supports {feat}.",
    "{name} is a {category} known for {feat} and more.",
]

def generate_preference_data(n=500, seed=42):
    random.seed(seed)
    examples = []
    for _ in range(n):
        name, category, features = random.choice(TOPICS)
        feat = random.sample(features, k=2)
        prompt = f"### Instruction:\nDescribe {name} in structured format.\n\n### Response:\n"
        chosen = json.dumps({"name": name, "category": category, "features": feat})
        rejected = random.choice(REJECTED_TEMPLATES).format(
            name=name, category=category, feat=", ".join(feat)
        )
        examples.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})
    return examples
```

This is an easy discrimination task: any answer starting with `{` beats any answer starting with a capital letter. Notice also what the data never asks: every chosen answer is JSON with the right fields, and every rejected answer is prose. No pair ever compares a correct JSON object against a JSON object with a missing field. That turns out to matter.

## What the DPO loss measures

DPO starts from the Bradley-Terry model, which turns a difference in scores into a preference probability:

<div>
$$
p(y_w \succ y_l \mid x) = \sigma\big(r(x, y_w) - r(x, y_l)\big)
$$
</div>

RLHF learns $r$ and then maximizes it while a KL penalty keeps the policy close to a reference model. The DPO paper shows that this KL-constrained problem has a closed-form optimum, and that you can rewrite the reward in terms of the policy itself. Substituting back into Bradley-Terry gives a loss you can minimize with ordinary gradient descent:

<div>
$$
\mathcal{L}_{\text{DPO}} = -\mathbb{E}\left[\log \sigma\left(\beta \left(\log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right)\right]
$$
</div>

Read it from the inside out. $\pi_{\text{ref}}$ is a frozen copy of the starting model. The first log-ratio says how much more likely the chosen answer has become since training started; the second says the same for the rejected answer. The loss rewards the gap between them, scaled by $\beta$, which controls how far the policy is allowed to drift from the reference.

A worked example. At step 0 the policy equals the reference, both log-ratios are zero, and the loss is $-\log \sigma(0) = \ln 2 \approx 0.693$. Now suppose training raises the chosen answer's log-probability by 2 nats and lowers the rejected one by 3 nats, relative to the reference. With $\beta = 0.1$ the argument is $0.1 \times (2 - (-3)) = 0.5$, and the loss drops to $-\log \sigma(0.5) \approx 0.47$. To push it near zero, the gap has to grow to tens of nats. Nothing in the loss cares *where* the extra probability goes, only that chosen gains on rejected.

## Training TinyLlama on 500 preference pairs

The first thing we need is the log-probability of a whole answer given the prompt. A causal LM's logits at position $t$ predict token $t+1$, so we shift by one, gather the log-probability of each actual next token, and sum over the response:

```python
import torch
import torch.nn.functional as F

def get_log_probs(model, input_ids, attention_mask, prompt_len):
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)
    target_ids = input_ids[:, 1:]
    per_token = log_probs.gather(2, target_ids.unsqueeze(2)).squeeze(2)

    # Mask out prompt tokens and padding (assumes right padding)
    response_mask = attention_mask[:, 1:].clone()
    for i in range(response_mask.shape[0]):
        response_mask[i, :prompt_len[i] - 1] = 0
    return (per_token * response_mask).sum(dim=1)
```

The `prompt_len - 1` is the shift again. After shifting, position `prompt_len - 1` is the last prompt token predicting the first response token, which is the first prediction we want to keep. We sum rather than average because the loss is about the probability of the entire sequence, and $\log \pi(y \mid x)$ is the sum of per-token log-probabilities. If your batches are left-padded, the mask has to account for the padding offset too.

With that, the loss is a few lines:

```python
def dpo_loss(policy, ref_model, batch, beta=0.1):
    pi_chosen = get_log_probs(policy, batch["chosen_ids"], batch["chosen_mask"], batch["prompt_len"])
    pi_rejected = get_log_probs(policy, batch["rejected_ids"], batch["rejected_mask"], batch["prompt_len"])

    with torch.no_grad():
        ref_chosen = get_log_probs(ref_model, batch["chosen_ids"], batch["chosen_mask"], batch["prompt_len"])
        ref_rejected = get_log_probs(ref_model, batch["rejected_ids"], batch["rejected_mask"], batch["prompt_len"])

    logits = beta * ((pi_chosen - pi_rejected) - (ref_chosen - ref_rejected))
    return -F.logsigmoid(logits).mean()
```

The last two lines are the equation above. The reference forward passes run without gradients; the policy passes need them, since we backpropagate through the policy like any other fine-tuning.

The policy is TinyLlama-1.1B-Chat with fresh LoRA adapters on `q_proj` and `v_proj`, using the `LoRALinear` layer from [the SFT post](/2025/11/01/sft-lora-fine-tuning/). The reference is a second, frozen copy of the same checkpoint. To be clear, this is a separate experiment from the SFT one: both start from the same chat model, and I did not load the SFT adapter first.

```python
from transformers import AutoModelForCausalLM
from sft_lora.sft.train import inject_lora  # the pure PyTorch LoRA from the SFT post

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
ref_model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).to(device).eval()
policy = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
inject_lora(policy)  # freezes base, adds trainable A/B to q_proj and v_proj
policy.to(device)

optimizer = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=5e-5)

for epoch in range(3):
    policy.train()
    for batch in train_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        loss = dpo_loss(policy, ref_model, batch, beta=0.1)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

I used $\beta = 0.1$ and a learning rate of $5 \times 10^{-5}$, lower than the $2 \times 10^{-4}$ I used for SFT. I didn't sweep it, so I can't tell you how sensitive the result is to that choice. Data was 500 pairs split 400/100, trained for 3 epochs on Apple MPS.

## Why the loss starts at 0.693

![DPO training loss over 120 steps, starting at ln(2) and converging near zero by epoch 2](/images/dpo/training-loss.png)

The curve covers 120 steps. It starts at $\ln 2 \approx 0.693$, as the worked example predicts for identical policy and reference. That's a useful sanity check: if your first loss is far from 0.693, check that the policy and reference really start from the same weights and that dropout is off. It's not a complete check, though. Broken masking still gives 0.693 at step 0, because both models are wrong in the same way.

By step 30, three quarters of the way through the first epoch, the loss has already fallen from 0.693 to about 0.12. Validation loss kept falling across all three epochs and ended at 0.003.

What that number measures is narrow: on held-out pairs from the same generator, the policy now ranks the JSON answer far above the prose answer, relative to the reference. It says nothing directly about what the model generates when you sample from it. With an easy synthetic task and only three validation checkpoints, I wouldn't read anything about overfitting or generalization into it either.

## Did it actually learn the schema?

Back to Kafka. The original chat model answers with a paragraph of prose. After DPO, it answers with JSON. Here's how that JSON compares with the training schema:

| Field | Training schema | Kafka output |
|---|---|---|
| `name` | present | present |
| `category` | present | missing |
| `features` | present | present |
| `description` | absent | present |

The output parses, and a downstream `obj["category"]` would raise a `KeyError`. This is exactly what the training data allowed. The loss pushed probability away from prose and toward JSON, and every pair said "JSON beats prose." No pair said "this JSON beats that JSON." The model learned the coarse preference and was free to fill in the details however it liked.

I originally described this as the DPO model being "more creative" than the SFT one. That comparison doesn't hold up: the SFT post's figure shows Go and this one shows Kafka, so I never compared the two on the same prompt. What the two figures do show is two different failures. SFT kept the schema and got the facts wrong. DPO got the format and broke the schema. JSON validity, schema compliance and factual accuracy are three separate checks, and a low training loss guarantees none of them.

If you want to measure this properly, generate on held-out topics with identical prompts and greedy decoding for each model, and count separately:

```python
def classify(output, required=("name", "category", "features")):
    try:
        obj = json.loads(output)
    except json.JSONDecodeError:
        return "not_json"
    return "ok" if all(k in obj for k in required) else "wrong_fields"
```

I didn't run that evaluation for this post, so the Kafka example is a demonstration, not a benchmark.

## When I would use DPO for this task

For my JSON pipeline, I'd still validate every response against the schema, and I'd think about constrained decoding if the format has to be exact. DPO did move the model from prose to JSON with nothing but pairwise judgments, which is useful when writing ideal answers is harder than picking the better of two. To make it care about the fields, the data has to contain pairs that differ in the fields: a correct object as chosen, a near-miss object as rejected.

## Where did the reward model go?

DPO never trains a reward model, but the trained policy implies one:

<div>
$$
r(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}
$$
</div>

It's the $\beta$-scaled log-ratio from the loss: how much the policy has raised or lowered an answer relative to the reference. Since preferences only depend on reward differences, this is defined up to a constant per prompt. In [a later post](/2025/12/05/reward-modeling-from-scratch/) I build an explicit reward model and compare its scores with this implicit one.

## References

1. Rafailov, R., et al. "Direct Preference Optimization: Your Language Model is Secretly a Reward Model." NeurIPS 2023. [arXiv:2305.18290](https://arxiv.org/abs/2305.18290)
2. Ouyang, L., et al. "Training language models to follow instructions with human feedback." NeurIPS 2022. [arXiv:2203.02155](https://arxiv.org/abs/2203.02155)
3. Bradley, R. A. & Terry, M. E. "Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons." Biometrika, 1952.
4. The full code for this post is available at [github.com/mrrostam/blog-code/dpo](https://github.com/mrrostam/blog-code/tree/main/dpo)
