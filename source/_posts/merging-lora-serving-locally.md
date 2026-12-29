---
title: "Merging LoRA Adapters and Running the Model Locally"
date: 2025-11-26
updated: 2025-12-10
mathjax: true
toc: true
tags:
  - machine-learning
  - llm
  - fine-tuning
  - deployment
categories:
  - Machine Learning
---

My TinyLlama fine-tune from [the SFT post](/2025/11/01/sft-lora-fine-tuning/) weighs 4.3 MB. To run it, though, I still need the base model, my custom `LoRALinear` class, and the code that installs the adapter into every attention layer. I wanted a checkpoint I could load in a fresh Python process, or hand to llama.cpp, without any of my training code.

Merging does that. It folds the adapter into the base weights once, and what's left is an ordinary model that `AutoModelForCausalLM` can load.

<!-- more -->

<!-- toc -->

## Why two branches can become one

During training, a LoRA layer computes the frozen path and the adapter path separately and adds them:

<div>
$$
h = Wx + \frac{\alpha}{r} BAx
$$
</div>

Both paths are linear in $x$, so you can factor $x$ out and do the addition on the weights instead:

<div>
$$
h = \left(W + \frac{\alpha}{r} BA\right)x = W_{\text{merged}} x
$$
</div>

![Merging folds the LoRA matrices into the base weights, producing a single model](/images/merging/merge-diagram.png)

$BA$ has the same shape as $W$, so the merged layer is a normal linear layer with slightly different numbers in it. The parameter count doesn't change, and neither does inference cost: you do one matrix multiply instead of three. The price is that the adapter is no longer separable. To undo it you'd need the original $W$ (or the adapter, to subtract it).

This only works because nothing nonlinear sits between the two branches. Adapter methods that put an activation inside the side path can't be merged this way.

## Merging TinyLlama in PyTorch

The adapter I'm merging is the SFT one: rank 8, $\alpha = 16$, on `q_proj` and `v_proj` in all 22 layers. Each `LoRALinear` gets replaced by a plain `nn.Linear` holding the merged weight.

One detail to get right first. The diagram and equation use the paper's convention, $A \in \mathbb{R}^{r \times d_{\text{in}}}$ and $B \in \mathbb{R}^{d_{\text{out}} \times r}$. My `LoRALinear` stores them the other way round, `A` as `[d_in, r]` and `B` as `[r, d_out]`, because its forward pass is `x @ A @ B`. Meanwhile `nn.Linear` stores its weight as `[d_out, d_in]` and computes `x @ W.T`. Putting that together:

<div>
$$
x A B = x (AB) = x \big((AB)^\top\big)^\top \quad\Rightarrow\quad \Delta W = \frac{\alpha}{r}(AB)^\top = \frac{\alpha}{r} B^\top A^\top
$$
</div>

If you use PEFT or the paper's orientation, it's `B @ A` with no transposes. With my layout, `B @ A` would give an $r \times r$ matrix and fail loudly. The silent mistake is `A @ B` without the transpose: for a square projection like `q_proj` the shapes still line up, and you merge the transposed update.

```python
import torch
from sft_lora.sft.train import LoRALinear, inject_lora

@torch.no_grad()
def merge_lora(model):
    for name, module in list(model.named_modules()):
        if isinstance(module, LoRALinear):
            orig = module.original
            # nn.Linear weight is [d_out, d_in]; our A is [d_in, r], B is [r, d_out]
            orig.weight += module.scale * (module.B.T @ module.A.T)
            # swap the wrapper for the (now merged) plain linear layer
            parent_name, _, child = name.rpartition(".")
            setattr(model.get_submodule(parent_name), child, orig)
    return model
```

Reusing the original `nn.Linear` avoids allocating a new layer, and `torch.no_grad()` keeps autograd out of it. The merge mutates the model in place, which matters for verification below.

Loading the trained adapter and exporting:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
tokenizer = AutoTokenizer.from_pretrained(name)
tokenizer.pad_token = tokenizer.eos_token
inject_lora(model)  # r=8, alpha=16, q_proj and v_proj

state = torch.load("output/sft/lora_weights.pt", map_location="cpu", weights_only=True)
expected = {n for n, p in model.named_parameters() if p.requires_grad}
missing = expected - state.keys()
assert not missing, f"adapter checkpoint is missing {len(missing)} tensors"
for n, p in model.named_parameters():
    if n in expected:
        p.data.copy_(state[n])

model = merge_lora(model)
model.save_pretrained("output/merged")
tokenizer.save_pretrained("output/merged")
```

Two things here are easy to get wrong. A loop that only copies `if name in state` will happily merge an adapter where half the tensors failed to load, so check the keys. And `save_pretrained` on the model doesn't save the tokenizer; without the second call, loading the directory later fails.

## Did the merge change anything?

I generated the Go prompt from the SFT post with the adapter model and with the merged model. Both produced exactly the same output:

```json
{"name": "Go", "category": "programming language", "features": ["dynamic typing", "interpreter"]}
```

That's also wrong in the same way it was wrong before: Go is statically typed and compiled. A merge test checks that the model behaves the same, not that it's right, and here it faithfully preserved the mistake.

One prompt is a thin test, and "identical" deserves a caveat. The two forms are equal in exact arithmetic, but floating-point addition isn't associative, so computing $Wx + s \cdot BAx$ and $(W + sBA)x$ can give logits that differ in the last few bits. Usually greedy decoding still picks the same tokens, but if two candidates are nearly tied, a tiny difference can flip one token and the rest of the generation diverges. If I were doing this again, I'd capture logits and generations *before* merging (since `merge_lora` mutates the model, you can't compare afterwards on the same object), then reload the exported directory in a fresh process and compare with a tolerance:

```python
# Before merging: record reference logits and greedy outputs
prompts = [...]  # a handful of held-out prompts in the training template
with torch.no_grad():
    ref = [model(**tokenizer(p, return_tensors="pt")).logits for p in prompts]

# ... merge, save, then in a fresh process:
merged = AutoModelForCausalLM.from_pretrained("output/merged", dtype=torch.float32)
with torch.no_grad():
    for p, r in zip(prompts, ref):
        out = merged(**tokenizer(p, return_tensors="pt")).logits
        print((out - r).abs().max().item())  # expect tiny, not zero
```

Also check that no `LoRALinear` is left in the merged model and that the reload works in an environment where `sft_lora` isn't installed. That last check is the whole point of merging.

## Why did my 2.1 GB model become 4.1 GB?

| Artifact | Size |
|----------|------|
| LoRA adapter | 4.3 MB |
| Merged model (fp32) | 4.1 GB |
| Base model (fp16, from HF cache) | 2.1 GB |

The merged model has exactly as many parameters as the base. It's twice the size because I trained and saved in float32, 4 bytes per weight, while the Hugging Face checkpoint is stored in 16-bit (bfloat16). Saving with `dtype=torch.bfloat16` or `torch.float16` brings it back to the base size. Against the 16-bit base, the adapter is about 500x smaller, but remember it's useless without that base.

## Running the checkpoint locally

In a fresh Python process, the exported directory loads like any Hub model. The one thing to preserve is the prompt template the model was trained on:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model = AutoModelForCausalLM.from_pretrained("output/merged", dtype="auto")
tokenizer = AutoTokenizer.from_pretrained("output/merged")

while True:
    user_input = input(">>> ")
    prompt = f"### Instruction:\n{user_input}\n\n### Response:\n"
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=128, do_sample=False)
    print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

For [llama.cpp](https://github.com/ggerganov/llama.cpp) and [Ollama](https://ollama.com/), convert the directory to GGUF, a single-file format those runtimes load directly:

```bash
# Convert to GGUF with 8-bit weights
python llama.cpp/convert_hf_to_gguf.py ./output/merged \
    --outfile model.gguf --outtype q8_0

# Run with llama.cpp, using the training template
./llama-cli -m model.gguf \
    -p "### Instruction:\nDescribe Python in structured format.\n\n### Response:\n"
```

For Ollama, the Modelfile needs the same template, or Ollama will wrap your input in a different format than the model was trained on:

```text
FROM ./model.gguf
TEMPLATE """### Instruction:
{{ .Prompt }}

### Response:
"""
PARAMETER temperature 0
```

```bash
ollama create my-json-model -f Modelfile
ollama run my-json-model "Describe Python in structured format."
```

Q8 roughly halves the fp16 size, to about 1GB for TinyLlama, and Q4 gets to about 600MB. Size and speed for each level are in [the llama.cpp quantization post](/2026/01/20/quantizing-your-own-model/); the quality cost is a separate question I haven't measured yet.

## When I'd keep the adapter separate

If you're serving one fine-tune, merge it. You get one checkpoint, no custom code, and it works with any runtime that loads standard models.

If you have several adapters for different tasks on the same base, keep them separate. One copy of the base in memory plus a few MB per task beats a full model per task, and some servers can switch adapters per request. Keep them separate while you're still iterating on training too, since a merged model can't be un-merged without the original weights.

## What the merge test can't tell us

The adapter and the merged model agree perfectly, including on a wrong answer. Checking that two models behave the same is easy. Checking which of two plausible answers is *better* is the hard part, and that's what a reward model is for. In [Part 4 I build a reward model from scratch](/2025/12/05/reward-modeling-from-scratch/) and compare its scores with what DPO learned.

## References

1. Hu, E. J., et al. "LoRA: Low-Rank Adaptation of Large Language Models." ICLR 2022. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
2. The full code for this post is available at [github.com/mrrostam/blog-code/merge](https://github.com/mrrostam/blog-code/tree/main/merge)
