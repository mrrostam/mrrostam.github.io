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

You fine-tuned one model for tool calling and another for text-to-SQL. Now you want one model that does both, without training a third time. Or you fine-tuned one model, it got better at the new task, and it got slightly worse at everything else.

Model merging tackles both problems with plain arithmetic on weights. No data and no gradients: you add, scale, and prune parameter differences. This post runs the main merging methods on a real setup and reports what they actually did.

<!-- more -->

In an [earlier post](/2025/11/26/merging-lora-serving-locally/) I "merged" a LoRA adapter into its base model so it could be served as one file. That's the trivial case: one adapter, scale 1. This post covers the interesting case, where you combine several fine-tunes or scale one of them back.

## Setup

Everything here runs on a single 16 GB laptop GPU.

- **Base model:** Qwen2.5-1.5B-Instruct.
- **Two specialists**, each trained with LoRA (rank 64, alpha 64, all linear layers) for one epoch on 2,000 examples, using the [SFT recipe](/2025/11/01/sft-lora-fine-tuning/):
  - **Tool calling** on [ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE). The model sees a list of functions and a request, and must emit calls like `[get_weather(city="Seattle")]`. Scored by exact match on the parsed set of calls.
  - **Text-to-SQL** on [sql-create-context](https://huggingface.co/datasets/b-mc2/sql-create-context). Scored by normalized exact match of the query.
- **Test sets:** 300 held-out examples per task.
- **General ability**, to measure forgetting: MMLU (1,000 questions), ARC-Challenge (500), HellaSwag (500), and GSM8K (250). "General" below is the average of the four.

One caveat to keep in mind throughout: these are single runs. With 300 test examples, a task score has a standard error of about ±2.8 points, and the general average moves by roughly ±1 point from noise alone. I'll only draw conclusions from differences larger than that.

## A fine-tune is a vector

The idea behind all of these methods: take the fine-tuned weights and subtract the base weights. What's left is a **task vector** (Ilharco et al., 2023):

$$\tau = \theta_{\text{fine-tuned}} - \theta_{\text{base}}$$

Merging then becomes arithmetic on task vectors:

$$\theta_{\text{merged}} = \theta_{\text{base}} + \text{combine}(\tau_1, \tau_2, \ldots)$$

With LoRA the task vector is already sitting in the adapter file. For every adapted matrix, $\Delta W = \frac{\alpha}{r} B A$:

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

Two dense fp32 task vectors for a 1.5B model take about 12 GB, which ran my GPU out of memory on the first try. Keeping them in CPU RAM and moving one tensor at a time to the GPU fixes it.

## The merge rules

All the methods below are a few lines each. They differ in how they deal with **interference**: two task vectors that push the same weight in opposite directions, or that are mostly small noisy values.

**Averaging** (model soups, Wortsman et al., 2022): $\theta = \theta_\text{base} + \frac{1}{2}(\tau_1 + \tau_2)$. Simple, but each task only gets half of its update.

**Task arithmetic** (Ilharco et al., 2023): $\theta = \theta_\text{base} + \lambda(\tau_1 + \tau_2)$. With $\lambda = 1$ each task gets its full update, and you also get the full sum of both. $\lambda$ is a knob you tune.

**TIES** (Yadav et al., 2023) adds three steps to reduce interference:
1. **Trim:** keep only the largest 20% of each task vector's entries by magnitude.
2. **Elect sign:** for each weight, pick the sign with the larger total mass.
3. **Disjoint merge:** average only the entries that agree with the elected sign.

```python
def ties(deltas, lam, density=0.2):
    trimmed = torch.stack([trim(d, density) for d in deltas])
    sign = torch.sign(trimmed.sum(0))
    agree = (torch.sign(trimmed) == sign) & (trimmed != 0)
    merged = (trimmed * agree).sum(0) / agree.sum(0).clamp(min=1)
    return lam * merged
```

**DARE** (Yu et al., 2024) randomly drops 90% of each task vector's entries and multiplies the survivors by 10, so the expected update is unchanged. The claim is that fine-tuning deltas are so redundant that most entries can go. The sparser vectors then collide less when added.

```python
def dare(deltas, lam, p=0.9):
    return lam * sum(d * (torch.rand_like(d) >= p) / (1 - p) for d in deltas)
```

**WiSE-FT** (Wortsman et al., 2022) works on a single fine-tune: interpolate back toward the base, $\theta = \theta_\text{base} + \alpha \tau$ with $0 < \alpha < 1$. It trades some of the new skill for some of the old ability back. With LoRA this is just scaling the adapter.

## Result 1: one model for two tasks

![Tool calling vs SQL accuracy for the base model, each specialist, and five merges](/images/model-merging/multitask.png)

| Model | Tool | SQL | MMLU | ARC-C | HellaSwag | GSM8K | General |
|---|---|---|---|---|---|---|---|
| Base | 41.0 | 43.0 | 59.4 | 74.6 | 66.2 | 64.4 | 66.1 |
| Tool specialist | **55.3** | 45.3 | 59.1 | 74.4 | 66.2 | 62.0 | 65.4 |
| SQL specialist | 20.0 | **66.0** | 58.5 | 73.8 | 64.6 | 57.2 | 63.5 |
| Average | 50.7 | 62.3 | 60.2 | 74.2 | 64.8 | 60.4 | 64.9 |
| Task arithmetic, λ=1.0 | 50.3 | 64.7 | 58.6 | 71.8 | 64.0 | 52.8 | 61.8 |
| Task arithmetic, λ=0.7 | 50.7 | 64.0 | 60.1 | 73.8 | 64.8 | 61.2 | **65.0** |
| TIES (λ=1.0, density 0.2) | 50.3 | 64.0 | 59.8 | 73.4 | 64.8 | 60.0 | 64.5 |
| DARE + task arithmetic (λ=0.7, p=0.9) | 52.3 | 63.3 | 59.4 | 73.8 | 64.6 | 55.6 | 63.3 |

(The specialist rows are the adapters merged into the weights in bf16. They match the adapters served unmerged to within 0.4 points.)

What I take from this:

- **Merging works.** Every merge puts both tasks in one model. Task arithmetic at λ=0.7 keeps about 91% of the SQL gain (21 of 23 points) and about 68% of the tool-calling gain (9.7 of 14.3 points). Its general score (65.0) sits between the two specialists.
- **The specialists hurt each other badly; the merges don't.** The SQL specialist drops tool calling from 41% to 20%. Any merge fixes that, because the tool vector is back in the weights.
- **Full-strength task arithmetic overshoots.** At λ=1.0 the general score falls to 61.8, worse than either specialist, and GSM8K drops 12 points. Adding two full updates moves the weights further from the base than either fine-tune did. Scaling to 0.7 fixes it with almost no cost on either task.
- **TIES and DARE didn't beat tuned task arithmetic here.** TIES lands within noise of λ=0.7. DARE helps tool calling a little (52.3) but GSM8K drops to 55.6. These methods were designed for merging many full fine-tunes, where interference is a bigger problem. Two LoRA updates on unrelated tasks barely interfere, so the simple method is enough. I'd try a scaled sum first and only reach for TIES or DARE once more tasks are involved.

## Result 2: WiSE-FT, buying back general ability

Now take one fine-tune and slide α from 0 (base) to 1 (fully fine-tuned).

![WiSE-FT sweep: target-task accuracy and general average as alpha goes from 0 to 1](/images/model-merging/wise-ft.png)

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

The SQL curve is the clearest case. **A quarter of the update gets two-thirds of the gain** (+15 of +22.7 points) with no measurable forgetting. Going to α=0.5 buys 4 more points of SQL for about 1 point of general ability. The curve flattens as α grows while forgetting keeps accumulating, so the last stretch of fine-tuning is the most expensive part.

Tool calling shows the same shape with a smaller forgetting cost, since that fine-tune forgot less to begin with.

This makes WiSE-FT the cheapest knob in post-training. You train once, then pick α on a validation set to suit how much forgetting you can afford. That costs minutes of evaluation and no training.

In the [companion post on SDFT](/2026/03/08/sdft-self-distillation-fine-tuning/), I train with a method designed to forget less. WiSE-FT on plain SFT turns out to be a tough baseline for it.

## Why does this work at all?

Two observations from the literature explain it:

1. **Fine-tunes from the same base stay in the same basin.** Two fine-tunes of one pretrained model can be linearly interpolated without the loss shooting up between them, so averages of their weights are still good models (Wortsman et al., 2022). That isn't true for two models trained from scratch.
2. **Task updates are small and mostly redundant.** DARE can drop 90% of a delta and still work. LoRA restricts updates to a low-rank subspace in the first place. Small, low-rank updates for unrelated tasks rarely compete for the same directions.

Merging isn't only a hobbyist trick. Llama 3 averages models from different data mixes and hyperparameters at each stage of its post-training (Llama Team, 2024). Merging specialists into one generalist is now a standard step in many post-training pipelines.

## Takeaways

- A LoRA adapter is a task vector. Merging is a few lines of PyTorch.
- To combine specialists, start with task arithmetic and tune λ (0.5–0.8). The full sum (λ=1) can forget more than either input.
- TIES and DARE address interference. With two tasks and LoRA there was little interference to fix.
- WiSE-FT is a free forgetting knob: scaling the update by 0.25–0.5 kept most of the gain while giving back most of the lost general ability.

## References

1. Ilharco, G., et al. "Editing Models with Task Arithmetic." ICLR 2023. [arXiv:2212.04089](https://arxiv.org/abs/2212.04089)
2. Wortsman, M., et al. "Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time." ICML 2022. [arXiv:2203.05482](https://arxiv.org/abs/2203.05482)
3. Wortsman, M., et al. "Robust fine-tuning of zero-shot models." CVPR 2022. [arXiv:2109.01903](https://arxiv.org/abs/2109.01903)
4. Yadav, P., et al. "TIES-Merging: Resolving Interference When Merging Models." NeurIPS 2023. [arXiv:2306.01708](https://arxiv.org/abs/2306.01708)
5. Yu, L., et al. "Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch." ICML 2024. [arXiv:2311.03099](https://arxiv.org/abs/2311.03099)
6. Llama Team. "The Llama 3 Herd of Models." 2024. [arXiv:2407.21783](https://arxiv.org/abs/2407.21783)
