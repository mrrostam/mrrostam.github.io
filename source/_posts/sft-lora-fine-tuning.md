---
title: "Fine-Tuning TinyLlama with LoRA, Written from Scratch"
date: 2025-11-01
updated: 2026-12-28
mathjax: true
toc: true
tags:
  - machine-learning
  - llm
  - fine-tuning
  - pytorch
categories:
  - Machine Learning
---

I fine-tuned TinyLlama on my Mac to answer in JSON. When I asked it to describe Go, it gave me a perfectly parseable object claiming Go has dynamic typing and an interpreter. My task manager would have accepted that without complaint.

![Side-by-side comparison: base model produces Go code while the fine-tuned model outputs valid JSON for an unseen topic](/images/sft-lora/before-after.png)

Some context. I've been building a personal GTD system on top of small local models. They understood my tasks fine, but they weren't reliable: sometimes they returned prose where the pipeline expected JSON, sometimes they invented values outside the schema. I needed every response to pass `json.loads()`. Supervised fine-tuning with LoRA is the standard fix, and I wanted to understand it properly, so I wrote the LoRA layer and the training loop myself in PyTorch. The pretrained model and tokenizer still come from Hugging Face Transformers; everything that does the adapting is mine.

<!-- more -->

<!-- toc -->

## What I wanted the model to learn

Each training example is a prompt $x$ and the response $y = (y_1, \ldots, y_T)$ I want back. Supervised fine-tuning (SFT) trains the model to predict each response token given the prompt and the response tokens before it:

<div>
$$
\mathcal{L}_{\text{SFT}} = -\sum_{t=1}^{T} \log p_\theta(y_t \mid x, y_{<t})
$$
</div>

This is the pretraining loss, cross-entropy at every position with teacher forcing: during training the model always sees the true previous tokens, never its own guesses. The only differences from pretraining are the data and which tokens count. Note the sum runs over the response only. The prompt is context, not something to imitate.

My task was a toy version of the real one: given "Describe X in structured format.", return a JSON object with a name, a category and two features. I generated 500 examples from a small topic list:

```python
import json
import random

TOPICS = [
    ("Python", "programming language", ["dynamic typing", "GC", "interpreted"]),
    ("Rust", "programming language", ["ownership", "zero-cost abstractions", "no GC"]),
    ("PostgreSQL", "database", ["ACID", "MVCC", "extensible"]),
    ("Redis", "database", ["in-memory", "key-value", "pub/sub"]),
    ("Docker", "devops tool", ["containers", "isolation", "portability"]),
    # ... more topics
]


def generate_dataset(n=500, seed=42):
    random.seed(seed)
    examples = []
    for _ in range(n):
        name, category, features = random.choice(TOPICS)
        feat = random.sample(features, k=2)
        instruction = f"Describe {name} in structured format."
        output = json.dumps({"name": name, "category": category, "features": feat})
        examples.append({"instruction": instruction, "output": output})
    return examples
```

A typical example:

```json
{
  "instruction": "Describe Rust in structured format.",
  "output": "{\"name\": \"Rust\", \"category\": \"programming language\", \"features\": [\"ownership\", \"no GC\"]}"
}
```

Look at how little variety this has. Each topic has three features, so it can only produce six ordered feature pairs, and the same handful of instructions repeat hundreds of times. Keep that in mind when we get to the validation loss.

## How LoRA fits into a linear layer

Full fine-tuning updates every weight, and Adam keeps two extra state tensors per weight, so memory is several times the model size. LoRA ([Hu et al., 2021](https://arxiv.org/abs/2106.09685)) starts from the observation that the weight change needed for a new task tends to have low rank. So it freezes the pretrained matrix $W \in \mathbb{R}^{d \times k}$ and learns the update as a product of two thin matrices:

<div>
$$
h = Wx + \frac{\alpha}{r} BAx, \qquad B \in \mathbb{R}^{d \times r},\ A \in \mathbb{R}^{r \times k},\ r \ll \min(d, k)
$$
</div>

![LoRA Architecture: the frozen weight matrix W is bypassed by a low-rank path through matrices A and B](/images/lora/architecture.png)

The input goes through two paths: the frozen $W$, and a detour that squeezes it down to $r$ dimensions with $A$ and back up with $B$. The outputs are added. Only $A$ and $B$ get gradients, so trainable parameters drop from $d \times k$ to $r(d + k)$ per matrix. For a $4096 \times 4096$ projection at $r = 8$ that's $16.7M \to 65K$, a 256x reduction.

The factor $\alpha / r$ scales the update. A common choice is $\alpha = 2r$; I used $r = 8$, $\alpha = 16$. The scaling means that if you change $r$ later, you don't have to retune the learning rate from zero.

Here is the whole layer:

```python
import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, original: nn.Linear, r=8, alpha=16):
        super().__init__()
        self.original = original
        self.original.weight.requires_grad_(False)
        if original.bias is not None:
            original.bias.requires_grad_(False)

        d_out, d_in = original.weight.shape
        self.A = nn.Parameter(torch.randn(d_in, r) * 0.01)
        self.B = nn.Parameter(torch.zeros(r, d_out))
        self.scale = alpha / r

    def forward(self, x):
        base = self.original(x)
        lora = (x @ self.A @ self.B) * self.scale
        return base + lora
```

Two details matter. First, `B` starts at zero, so at step 0 the LoRA path outputs exactly zero and the wrapped model behaves identically to the original. Training starts from the pretrained behavior instead of a randomly perturbed one. `A` must not also be zero, or the gradient for `B` would be zero too and nothing would ever move.

Second, the code uses PyTorch's row-vector convention (`x @ A @ B`, with `x` of shape `[..., d_in]`), so `A` and `B` here are the transposes of the matrices in the equation. Same math, different layout. The diagram follows the code's layout.

## Training TinyLlama on a Mac

I used TinyLlama-1.1B-Chat and wrapped the query and value projections in every attention block. Those two are what the LoRA paper adapted, and they're the usual starting point:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained(
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0", torch_dtype=torch.float32
)
tokenizer = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")
tokenizer.pad_token = tokenizer.eos_token

for param in model.parameters():
    param.requires_grad_(False)

for layer in model.model.layers:
    layer.self_attn.q_proj = LoRALinear(layer.self_attn.q_proj, r=8, alpha=16)
    layer.self_attn.v_proj = LoRALinear(layer.self_attn.v_proj, r=8, alpha=16)

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"Trainable: {trainable:,} / {total:,} ({100*trainable/total:.3f}%)")
# Trainable: 1,126,400 / 1,101,174,784 (0.102%)
```

You can check that number by hand. TinyLlama has 22 layers with hidden size 2048, and because it uses grouped-query attention, `v_proj` maps 2048 to only 256 dimensions. Per layer that's $8 \times (2048 + 2048)$ for `q_proj` plus $8 \times (2048 + 256)$ for `v_proj`, and $22 \times 8 \times 6400 = 1{,}126{,}400$. In fp32 the adapter is about 4MB.

The part that's easy to get wrong is the labels. Hugging Face models compute the shifted cross-entropy for you when you pass `labels`, and they skip any position labelled `-100`. To match the equation above, both the prompt tokens and the padding need that label:

```python
def build_example(ex, tokenizer, max_length=512):
    prompt = f"### Instruction:\n{ex['instruction']}\n\n### Response:\n"
    prompt_ids = tokenizer(prompt)["input_ids"]
    response_ids = tokenizer(ex["output"], add_special_tokens=False)["input_ids"]
    input_ids = (prompt_ids + response_ids + [tokenizer.eos_token_id])[:max_length]
    labels = ([-100] * len(prompt_ids) + response_ids + [tokenizer.eos_token_id])[:max_length]
    return input_ids, labels


def collate(batch, pad_id):
    width = max(len(ids) for ids, _ in batch)
    input_ids = torch.full((len(batch), width), pad_id)
    labels = torch.full((len(batch), width), -100)
    attention_mask = torch.zeros((len(batch), width), dtype=torch.long)
    for i, (ids, lab) in enumerate(batch):
        input_ids[i, : len(ids)] = torch.tensor(ids)
        labels[i, : len(lab)] = torch.tensor(lab)
        attention_mask[i, : len(ids)] = 1
    return input_ids, attention_mask, labels
```

The response's own EOS stays in the labels, because the model has to learn where to stop. Padding uses the same token ID as EOS here, which is exactly why you mask by position and not by token value.

With that in place, the loop is ordinary PyTorch. I split the 500 examples 400/100, used batch size 8, AdamW at `2e-4` on the LoRA parameters only, and ran 3 epochs, which is 150 optimizer steps:

```python
from functools import partial
from torch.utils.data import DataLoader

data = [build_example(ex, tokenizer) for ex in generate_dataset(n=500)]
train_loader = DataLoader(data[:400], batch_size=8, shuffle=True,
                          collate_fn=partial(collate, pad_id=tokenizer.pad_token_id))

optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad], lr=2e-4
)
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model.to(device)

for epoch in range(3):
    model.train()
    for input_ids, attention_mask, labels in train_loader:
        out = model(input_ids=input_ids.to(device),
                    attention_mask=attention_mask.to(device),
                    labels=labels.to(device))
        optimizer.zero_grad()
        out.loss.backward()
        optimizer.step()
    # validation: the same forward pass under torch.no_grad() on data[400:]
```

> **Correction (2026-12-28):** The loop first published with this post passed `labels=input_ids` with every sequence padded to 512 tokens. That computes the loss over the prompt and over hundreds of padding tokens per example, not just the response. The code above masks both. The results in this post were produced with that published loop, including the loss curve, the Go generation and the adapter merged in the next post,, and I have not rerun them with the fix. Read the loss as described in the next section.

## Did it learn to return JSON?

![Training and validation loss over 150 steps](/images/sft-lora/training-loss.png)

The run was on Apple MPS. Training loss dropped sharply in the first epoch and kept falling through epochs 2 and 3, and validation loss tracked it, ending at 0.05.

That 0.05 looks better than it is, for two reasons. Most positions in each padded sequence were repeated EOS tokens, which are trivial to predict and pull the average down. And the training and validation examples came from the same few topics, so the validation set mostly contained prompts the model had already seen during training. The curve tells you the optimization worked. It can't tell you the model generalizes, and with only three validation points it can't say much about overfitting either.

The real test is generation. I decoded greedily and kept only the new tokens:

```python
def generate(model, tokenizer, prompt, max_new_tokens=128):
    model.eval()
    inputs = tokenizer(
        f"### Instruction:\n{prompt}\n\n### Response:\n", return_tensors="pt"
    ).to(device)
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
```

A cheap way to get the base model's answer from the same object is to zero the LoRA scale, since that makes every wrapped layer compute only $Wx$:

```python
def set_lora_scale(model, scale):
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.scale = scale

set_lora_scale(model, 0.0)
print(generate(model, tokenizer, "Describe Go in structured format."))  # base
set_lora_scale(model, 16 / 8)
print(generate(model, tokenizer, "Describe Go in structured format."))  # adapted
```

That's the comparison in the figure at the top. Go isn't in the training topics. The base model reads "structured format" as "write a Go struct" and produces code. The adapted model produces a clean JSON object with the right keys.

## Why the Go example still fails

Look at the values. Go is statically typed and compiled. The model answered `"dynamic typing"` and `"interpreter"`, which are close to the Python features in the training set.

The model learned *how* to respond and is filling in plausible values for a topic it had no examples of. With 500 examples drawn from a handful of technologies, every training target uses the same small feature vocabulary, so this is the behavior the data rewarded. I can't tell from this run whether fine-tuning changed what TinyLlama already knew about Go, or whether it's simply copying the training vocabulary. To separate those, you'd need a factual baseline for the original model and a regression suite on general knowledge after training.

If I were turning this into a real evaluation, I'd hold out whole topics before generating the data and measure three things on those prompts, for both the base and adapted model:

```python
REQUIRED = {"name": str, "category": str, "features": list}

def check(output):
    try:
        obj = json.loads(output)
    except json.JSONDecodeError:
        return "not_json"
    if not all(isinstance(obj.get(k), t) for k, t in REQUIRED.items()):
        return "bad_schema"
    return "ok"  # factual accuracy still needs a reference answer
```

Parse rate, schema compliance and factual accuracy are separate questions, and this experiment only demonstrates the first two on one prompt. For my task manager, getting through the JSON parser solves one problem. I still have to check that the values make sense.

## What if I just pick the better answer?

Training this adapter meant writing the ideal response for every prompt. Often it's much easier to look at two answers and say which one is better. In the [next post I use Direct Preference Optimization](/2025/11/13/dpo-preference-optimization/) to teach TinyLlama to prefer JSON over prose from exactly those comparisons.

## References

1. Hu, E. J., et al. "LoRA: Low-Rank Adaptation of Large Language Models." ICLR 2022. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
2. The full code for this post is available at [github.com/mrrostam/blog-code/sft-lora](https://github.com/mrrostam/blog-code/tree/main/sft-lora). If you'd rather not write the adapter yourself, Hugging Face [PEFT](https://github.com/huggingface/peft) implements LoRA for any Transformers model.
