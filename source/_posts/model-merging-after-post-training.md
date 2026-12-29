---
title: "Model Merging After Post-Training: Task Arithmetic, TIES, DARE, and WiSE-FT"
date: 2026-03-08 10:00:00
mathjax: true
toc: true
tags:
  - machine-learning
  - llm
  - post-training
  - model-merging
  - pytorch
categories:
  - Machine Learning
---

Fine-tuning Qwen2.5-1.5B on text-to-SQL took its tool-calling accuracy from 41% down to 20%. I then took a second LoRA adapter, trained on tool calling, added both weight updates to the base model and scaled them by 0.7. The resulting model scored 50.7% on tool calling and 64% on SQL, without another training run.

That is model merging: arithmetic on weight differences, with no data and no gradients. This post builds the main merge rules in a few lines of PyTorch, runs them on two real adapters, and then uses the same idea on a single adapter to buy back general ability after fine-tuning.

<!-- more -->

## A fine-tune is a weight update

Take the fine-tuned weights and subtract the base weights. What's left is a **task vector** (Ilharco et al., 2023):

<div>
$$\tau = \theta_{\text{fine-tuned}} - \theta_{\text{base}}$$
</div>

Merging is then arithmetic on task vectors:

<div>
$$\theta_{\text{merged}} = \theta_{\text{base}} + \text{combine}(\tau_1, \tau_2, \ldots)$$
</div>

This only makes sense when every fine-tune starts from the same base checkpoint, so that the same coordinate means the same thing in each update.

With LoRA the task vector is already in the adapter file. For every adapted matrix, $\Delta W = \frac{\alpha}{r} B A$. In an [earlier post](/2025/11/26/merging-lora-serving-locally/) I folded one adapter into its base at scale 1 so it could be served as one file. Here I combine two adapters trained on different tasks, or scale one back.

```python
def task_vector(adapter_dir):
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / cfg["r"]
    sd = load_file(adapter_dir / "adapter_model.safetensors")
    vec = {}
    for k, A in sd.items():
        if ".lora_A." not in k:
            continue
        B = sd[k.replace(".lora_A.", ".lora_B.")]
        name = k.replace("base_model.model.", "", 1).replace(".lora_A.weight", ".weight")
        vec[name] = ((B.float().cuda() @ A.float().cuda()) * scale).cpu()  # dense delta, kept in CPU RAM
    return vec
```

My first version kept the dense deltas on the GPU and ran out of memory. The adapters cover every linear layer, about 1.3B weights, so each dense fp32 task vector is about 5 GB and two of them are over 10 GB. Keeping them in CPU RAM and moving one tensor at a time to the GPU fixes it. The merge itself is the same loop for every rule:

```python
def merge_into(model, base_weights, vectors, rule):
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, w0 in base_weights.items():      # one adapted matrix at a time
            delta = rule([v[name].cuda() for v in vectors])
            params[name].copy_((w0.cuda().float() + delta).to(params[name].dtype))  # add in fp32, store bf16
```

## Two specialists on a laptop GPU

Everything runs on a single 16 GB laptop GPU. The base model is Qwen2.5-1.5B-Instruct. I trained two specialists with LoRA (rank 64, alpha 64, all linear layers) for one epoch on 2,000 examples each, using the [SFT recipe](/2025/11/01/sft-lora-fine-tuning/):

- **Tool calling** on [ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE). The model sees a list of functions and a request, and must emit calls like `[get_weather(city="Seattle")]`. Scored by exact match on the parsed set of calls.
- **Text-to-SQL** on [sql-create-context](https://huggingface.co/datasets/b-mc2/sql-create-context). Scored by normalized exact match of the query.

Each task has 300 held-out test examples. To measure forgetting I use MMLU (1,000 questions), ARC-Challenge (500), HellaSwag (500) and GSM8K (250). "General" below is the average of the four.

Each specialist was trained once, and a 300-example score has a 95% interval of roughly ±5.5 points. I didn't save per-example predictions for the merges, so I can't run paired tests on the differences between them. Treat gaps of a point or two between merge methods as inconclusive.

## Five ways to combine two adapters

The methods differ in how they handle two updates that push the same weight in opposite directions, or that are mostly small, noisy values.

**Averaging** (model soups, Wortsman et al., 2022) scales both updates by 0.5: $\theta = \theta_\text{base} + \frac{1}{2}(\tau_1 + \tau_2)$.

**Task arithmetic** (Ilharco et al., 2023) uses one scale $\lambda$ for the sum: $\theta = \theta_\text{base} + \lambda(\tau_1 + \tau_2)$. Averaging is the special case $\lambda = 0.5$. At $\lambda = 1$ each task gets its full update.

**TIES** (Yadav et al., 2023) adds three steps. It trims each task vector to its largest 20% of entries by magnitude, elects a sign for each weight from the larger total mass, and averages only the entries that agree with that sign. My trim works per tensor:

```python
def trim(d, density):
    k = max(1, int(d.numel() * density))
    thresh = d.abs().flatten().kthvalue(d.numel() - k + 1).values
    return d * (d.abs() >= thresh)

def ties(deltas, lam, density=0.2):
    trimmed = torch.stack([trim(d, density) for d in deltas])
    sign = torch.sign(trimmed.sum(0))
    agree = (torch.sign(trimmed) == sign) & (trimmed != 0)
    merged = (trimmed * agree).sum(0) / agree.sum(0).clamp(min=1)
    return lam * merged
```

**DARE** (Yu et al., 2024) randomly drops 90% of each task vector's entries and multiplies the survivors by 10, so the expected update is unchanged. The bet is that sparser vectors collide less when added.

```python
def dare(deltas, lam, p=0.9):
    return lam * sum(d * (torch.rand_like(d) >= p) / (1 - p) for d in deltas)
```

## The full sum costs 12 points on GSM8K

![Tool calling vs SQL accuracy for the base model, each specialist, and five merges](/images/model-merging/multitask.png)

| Model | Tool | SQL | GSM8K | General |
|---|---|---|---|---|
| Base | 41.0 | 43.0 | 64.4 | 66.1 |
| Tool specialist | **55.3** | 45.3 | 62.0 | 65.4 |
| SQL specialist | 20.0 | **66.0** | 57.2 | 63.5 |
| Average (λ=0.5) | 50.7 | 62.3 | 60.4 | 64.9 |
| Task arithmetic, λ=1.0 | 50.3 | 64.7 | 52.8 | 61.8 |
| Task arithmetic, λ=0.7 | 50.7 | 64.0 | 61.2 | **65.0** |
| TIES (λ=1.0, density 0.2) | 50.3 | 64.0 | 60.0 | 64.5 |
| DARE + task arithmetic (λ=0.7, p=0.9) | 52.3 | 63.3 | 55.6 | 63.3 |

(The specialist rows are the adapters merged into the weights in bf16. On the trained task they match the unmerged adapters to within 0.4 points. Off-task scores moved more: the tool specialist's SQL score is 45.3 merged and 46.3 unmerged, and its general average 65.4 against 64.8. The α=1 rows of the WiSE-FT table below and the [SDFT post](/2026/03/08/sdft-self-distillation-fine-tuning/) use the unmerged numbers; the other α values are merged weights.)

The interference between specialists is one-sided. Training on SQL cut tool accuracy from 41% to 20%. Training on tool calling moved SQL from 43.0 to 45.3. Every merge puts the tool update back, and tool accuracy lands between 50.3 and 52.3 for all five.

Task arithmetic at λ=0.7 keeps about 91% of the SQL gain (21 of 23 points) and about 68% of the tool gain (9.7 of 14.3 points), and its general average sits between the two specialists. At λ=1.0 the general average falls to 61.8, below either specialist, and GSM8K drops 12 points from the base. Adding two full updates moves the weights further from the base than either fine-tune did. Scaling to 0.7 brings GSM8K back to 61.2 at almost no cost on either task.

Plain averaging deserves more credit than the table suggests. It matched λ=0.7 on tool calling, finished 1.7 points behind on SQL, and its general average is within 0.1. I tried only these three scales, all on the test set with no separate validation split, so I wouldn't call 0.7 tuned.

TIES and DARE showed no clear advantage. TIES lands within about a point of λ=0.7 on tool calling, SQL and the general average. DARE scored 52.3 on tool calling and 55.6 on GSM8K, but its random mask is one more source of variance, and I ran a single mask. Both methods were designed for cases with more interference to resolve. With two adapters this run gives no reason to reach for them.

## How much of one adapter do you need?

The same arithmetic works on a single fine-tune. **WiSE-FT** (Wortsman et al., 2022) interpolates back toward the base: $\theta = \theta_\text{base} + \alpha \tau$ with $0 < \alpha < 1$. With LoRA this just scales the adapter, so you can try several strengths without retraining.

![WiSE-FT sweep: target-task accuracy and general average as alpha goes from 0 to 1. The green curve is the SDFT adapter on SQL from the companion post](/images/model-merging/wise-ft.png)

| Model | α | Target task | General |
|---|---|---|---|
| SFT, SQL | 0 (base) | 43.0 | 66.1 |
| | 0.25 | 58.0 | 66.2 |
| | 0.5 | 62.3 | 65.1 |
| | 0.75 | 64.0 | 64.5 |
| | 1.0 | 65.7 | 63.6 |
| SFT, tool calling | 0.25 | 48.7 | 65.5 |
| | 0.5 | 51.7 | 65.4 |
| | 0.75 | 54.7 | 64.9 |
| | 1.0 | 55.7 | 64.8 |

The SQL curve is the clearest case. A quarter-strength adapter gets two-thirds of the gain (+15 of +22.7 points), and the general average doesn't move. Going to α=0.5 buys 4 more points of SQL for about 1 point of general ability. The curve flattens as α grows while the general average keeps falling. Note that α is a fraction of the final weight update, not a point partway through training, so this says nothing about when during training the forgetting happened.

Tool calling responds differently. At α=0.25 it keeps about half its gain (+7.7 of +14.7 points), and its fine-tune lost less general ability to begin with, so there is less to buy back. The green curve in the figure is the SDFT adapter from the companion post. Its SQL score peaks at α=0.75 and drops at full strength, so "more α, more target accuracy" doesn't hold for every adapter.

The practical recipe: train once, evaluate a few values of α on a validation set, and pick the one that suits how much forgetting you can afford. That costs minutes of evaluation.

## Why does this work at all?

Two fine-tunes of the same pretrained model can often be linearly interpolated without the loss shooting up between them, so averages of their weights are still good models (Wortsman et al., 2022). That isn't true for two models trained from scratch, and it isn't guaranteed for arbitrary fine-tunes either. I didn't measure the loss along the path here. DARE's result, that 90% of a delta can be dropped, suggests fine-tuning updates are highly redundant, and LoRA restricts them to a low-rank subspace in the first place. Large labs use this too: Llama 3 averages models from different data mixes and hyperparameters at each stage of post-training (Llama Team, 2024).

## Can training prevent the forgetting?

If I had two more adapters to combine tomorrow, I'd start by averaging them, then try a couple of larger scales and check the unrelated benchmarks before trusting the result. The result that changed how I think about fine-tuning, though, is the SQL adapter at quarter strength: two-thirds of the improvement, and the general average didn't move.

That gives any training method designed to prevent forgetting a cheap baseline to beat. In the [next post](/2026/03/08/sdft-self-distillation-fine-tuning/), I put self-distillation fine-tuning to that test.

A later [error-bars post](/2026/06/14/error-bars-small-eval-sets/) re-checked the SDFT and OPD comparisons with paired tests and extra seeds. The merges here aren't included, because I didn't save their per-example predictions, so treat the small gaps between merge methods as unconfirmed.

## References

1. Ilharco, G., et al. "Editing Models with Task Arithmetic." ICLR 2023. [arXiv:2212.04089](https://arxiv.org/abs/2212.04089)
2. Wortsman, M., et al. "Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time." ICML 2022. [arXiv:2203.05482](https://arxiv.org/abs/2203.05482)
3. Wortsman, M., et al. "Robust fine-tuning of zero-shot models." CVPR 2022. [arXiv:2109.01903](https://arxiv.org/abs/2109.01903)
4. Yadav, P., et al. "TIES-Merging: Resolving Interference When Merging Models." NeurIPS 2023. [arXiv:2306.01708](https://arxiv.org/abs/2306.01708)
5. Yu, L., et al. "Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch." ICML 2024. [arXiv:2311.03099](https://arxiv.org/abs/2311.03099)
6. Llama Team. "The Llama 3 Herd of Models." 2024. [arXiv:2407.21783](https://arxiv.org/abs/2407.21783)
