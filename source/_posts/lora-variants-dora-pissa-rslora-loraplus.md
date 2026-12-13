---
title: "LoRA Variants at Default Settings: DoRA, rsLoRA, PiSSA and LoRA+"
date: 2026-08-16 10:00:00
mathjax: true
toc: true
tags:
  - machine-learning
  - llm
  - post-training
  - fine-tuning
  - lora
  - pytorch
  - evaluation
categories:
  - Machine Learning
---

There are many LoRA variants, and each paper reports gains over plain LoRA. I tried four of them on the SQL task with Qwen2.5-1.5B-Instruct:

- **DoRA** splits each weight into a magnitude and a direction.
- **rsLoRA** changes the scaling factor.
- **PiSSA** initializes the adapter from the weight's top singular vectors.
- **LoRA+** gives the two adapter matrices different learning rates.

Each variant got the same budget and the exact settings of the plain-LoRA baseline: rank 64, alpha 64, LR 1e-4. I scored them against the five-seed LoRA band from the [error bars post](/2026/06/14/error-bars-small-eval-sets/).

On SQL, all four landed inside the band. On general ability, three of them collapsed. The general average fell from 64.5 to 57.3 (rsLoRA), 55.5 (PiSSA) and 47.4 (LoRA+), and LoRA+ scored 0.0 on tool calling. DoRA stayed inside the band on every metric but took 2.6 times as long to train.

The main caveat: I didn't tune any variant's learning rate. rsLoRA, PiSSA and LoRA+ each make the effective update larger at the same learning rate, and the training logs show it. This post shows what happens when you switch a variant on without retuning. It doesn't show that any of them is worse than LoRA.

<!-- more -->

## Setup

Everything matches the plain-LoRA baseline from the [rank and learning rate sweep](/2026/07/26/lora-rank-and-learning-rate-sweep/): 2,000 SQL examples, one epoch (125 steps at batch 16), 10 warmup steps then cosine decay, rank 64 with alpha 64 on all linear layers, LR 1e-4, AdamW without weight decay. Each variant ran once with seed 0, so it saw the same batches in the same order as baseline seed 0. Evaluation is SQL and tool calling (300 items each), plus the general average over MMLU, ARC-Challenge, HellaSwag and GSM8K. Tool calling is never trained here. It measures forgetting of a skill the base model had (41.0).

The variants come from PEFT. The code is `lab/lora_variants.py` on top of `lab/peft_train.py`:

| Variant | What it changes | Setting used |
|---|---|---|
| DoRA | Learns a magnitude per output channel plus a LoRA direction | `use_dora=True` |
| rsLoRA | Scale $\alpha / \sqrt{r}$ instead of $\alpha / r$ | `use_rslora=True`, alpha 64 |
| PiSSA | Initializes A and B from the top-$r$ singular vectors of W | `init_lora_weights="pissa"` (full SVD) |
| LoRA+ | B gets a larger learning rate than A | ratio 16 (B at 1.6e-3, A at 1e-4) |

As in the sweep, each variant is a single seed, so the comparisons below are band comparisons, not significance tests. A new seed of the same recipe lands outside a five-seed range one time in three, so I also give the distance from the band mean in standard deviations (z).

## What each variant does

Plain LoRA adds $\frac{\alpha}{r} B A$ to a frozen weight $W$. $B$ starts at zero, so the model starts exactly at the base model (see the [LoRA post](/2025/11/01/sft-lora-fine-tuning/)).

**DoRA** ([Liu et al., 2024](https://arxiv.org/abs/2402.09353)) rewrites the adapted weight as a magnitude times a unit direction:

<div>
$$
W' = m \odot \frac{W + \frac{\alpha}{r} B A}{\Vert W + \frac{\alpha}{r} B A \Vert_c}
$$
</div>

Here $\Vert \cdot \Vert_c$ is the norm taken separately for each output channel, and $m$ is a learned vector with one entry per output channel, initialized to those norms for $W$. Only the direction gets the low-rank update. That adds 645,120 parameters to the 73.9M of the adapter. It also means computing those norms for the adapted weight in every forward pass.

**rsLoRA** ([Kalajdzievski, 2023](https://arxiv.org/abs/2312.03732)) argues that the $\alpha / r$ scale shrinks the update too much at high rank, and replaces it with $\alpha / \sqrt{r}$. At rank 64 with alpha 64, the scale goes from 1 to 8. At a single rank, that is exactly plain LoRA with alpha 512. The paper's point is about comparing ranks. Run at one rank with an unchanged alpha, rsLoRA just multiplies the adapter's output by 8.

**PiSSA** ([Meng et al., 2024](https://arxiv.org/abs/2404.02948)) takes the singular value decomposition $W = U S V^\top$ and puts the top $r$ components into the adapter:

<div>
$$
B = U_r S_r^{1/2}, \qquad A = S_r^{1/2} V_r^\top, \qquad W_{\text{res}} = W - B A
$$
</div>

The residual $W_{\text{res}}$ is frozen. The model still starts at the base model, but now the trainable part holds the most important directions of each weight matrix instead of a zero update. The full SVD took 50.5 s at startup.

**LoRA+** ([Hayou et al., 2024](https://arxiv.org/abs/2402.12354)) argues that $A$ and $B$ should have different learning rates, with $B$ faster. I used a ratio of 16: $B$ trained at 1.6e-3 and $A$ at 1e-4.

## Results

![Three panels of dot plots, one seed per variant, against the five plain-LoRA seeds' range. SQL: DoRA 66.0, rsLoRA 66.7, PiSSA 68.0, LoRA+ 64.3, all inside the range. Tool calling: DoRA 24.0 and rsLoRA 22.0 inside, PiSSA 10.7 and LoRA+ 0.0 far below. General average: DoRA 64.2 inside, rsLoRA 57.3, PiSSA 55.5 and LoRA+ 47.4 far below](/images/lora-variants/scores.png)

| Model | SQL | Tool | MMLU | ARC-C | HellaSwag | GSM8K | General | Train time |
|---|---|---|---|---|---|---|---|---|
| Base model | 43.0 | 41.0 | 59.4 | 74.6 | 66.2 | 64.4 | 66.15 | |
| **Plain LoRA, 5 seeds (mean)** | **65.7** | **22.3** | **59.3** | **73.9** | **65.2** | **59.8** | **64.5** | 193 s |
| *5-seed range* | *63.7–68.0* | *19.7–24.3* | *59.0–59.5* | *73.6–74.4* | *64.4–66.0* | *56.8–61.6* | *63.6–65.2* | |
| DoRA | 66.0 | 24.0 | 59.3 | 73.8 | 65.4 | 58.4 | 64.2 | 520 s |
| rsLoRA | 66.7 | 22.0 | 54.5 | 68.0 | 63.0 | 43.6 | 57.3 | 198 s |
| PiSSA | 68.0 | 10.7 | 54.4 | 67.4 | 62.8 | 37.6 | 55.5 | 198 s |
| LoRA+ | 64.3 | 0.0 | 50.2 | 63.8 | 60.0 | 15.6 | 47.4 | 198 s |

### SQL: no variant moved it

All four SQL scores are inside the band. PiSSA's 68.0 equals the best baseline seed (z = +1.3). Its paired test excluded zero against only 1 of the 5 baseline seeds. None of the others excluded zero against any seed. On the trained task, I can't tell the variants from plain LoRA.

### General ability: three collapses

rsLoRA, PiSSA and LoRA+ lost 7 to 17 points of general average relative to the band mean: z = −11.8, −14.6 and −27.7. The paired interval excluded zero against all five baseline seeds for each of them. Every one of the four benchmarks fell outside the band for all three. GSM8K fell the most: 43.6, 37.6 and 15.6, against a band of 56.8 to 61.6 and 64.4 for the base model.

This is a single seed per variant. But the smallest of these drops is more than ten band standard deviations, so I'm confident it isn't seed noise. These configurations, at these settings, forgot much more than plain LoRA.

### Tool calling: LoRA+ to zero

LoRA+ scored 0.0 on tool calling, 12.7 SDs below the band mean. Each run saves five tool-calling outputs, so this is an example, not a rate. Asked for a wallet lookup, LoRA+ wrote `SELECT * FROM Get Wallet Assets By Chain WHERE chain = "ethereum" AND address = ...`. It answered tool-calling prompts with SQL. The same failure appeared in the sweep for rank 1 at LR 2e-3.

PiSSA (10.7, z = −6.6) failed differently. Some of its outputs began with "Response assistant:" and went on in prose, one of them with a SQL query in the middle. rsLoRA kept tool calling inside the band (22.0) while losing 7 points of general average. So the forgetting isn't uniform across skills.

### DoRA: same scores, 2.6 times the cost

DoRA was inside the band on every benchmark: SQL 66.0, tool 24.0, general 64.2. Training took 520 s, against 198 s for the other variants in the same session (2.6 times) and 193 s for the baseline seeds. Throughput fell from 974 to 372 tokens/s. Peak memory barely moved (4.86 against 4.85 GB). The extra time comes from recomputing the per-channel norms of $W + BA$ at every forward pass.

Evaluation was slower too: 1,609 s against 330 to 381 s for the others, because I evaluated the adapter unmerged. For serving, you'd merge DoRA into the base weights like any LoRA, and the inference overhead goes away. The training overhead stays.

On this task, at this budget, DoRA gave nothing measurable for 2.6 times the training time. One seed can't rule out a gain smaller than the band width, about 4 points on SQL.

## Were the settings fair? No

I set out to compare the variants at a shared, fixed budget. Looking at the code and the logs afterwards, that shared setting wasn't neutral. It was the plain-LoRA setting, and three of the variants change the effective step size:

- **rsLoRA multiplies the adapter output by 8** (scale $64 / \sqrt{64}$ instead of $64 / 64$). Adam moves each parameter by about the learning rate, whatever the gradient scale, so each step changes the weights about 8 times as much as plain LoRA. A fair rsLoRA run at rank 64 would lower alpha or the learning rate. With alpha 8 it would be identical to the baseline.
- **LoRA+ trains B at 16 times the learning rate.** At the start $B = 0$, and the update to the weights is $\delta B \cdot A$, so B's learning rate sets the size of the early updates. The LoRA+ paper treats the base learning rate as something to tune along with the ratio. I didn't tune it.
- **PiSSA starts with large adapter matrices.** In plain LoRA, $B$ starts at zero and $A$ is small. In PiSSA both hold the square roots of the largest singular values. A step on $A$ or $B$ is multiplied by the other, much larger, matrix, so the same learning rate moves $W$ much more. And it moves the directions that matter most.
- **DoRA** doesn't change the step size much, and it is the one variant that stayed in the band.

The training loss shows this directly. All runs saw the same batches in the same order. The first update happens at the warmup's first learning rate, 1e-5:

![Training loss over the first 20 of 125 steps. All runs start near 0.46. After one update, plain LoRA (seed 0) is at 0.435, DoRA at 0.352, rsLoRA at 0.142, PiSSA at 0.113 and LoRA+ at 0.098. Plain LoRA's five seeds reach about 0.1 by step 5. From about step 7 on, LoRA+ in particular has higher loss than plain LoRA, peaking at 0.294 at step 10](/images/lora-variants/early-loss.png)

| Run | Loss at step 0 | Loss after 1 update | Mean, steps 10–29 | Mean, last 25 steps |
|---|---|---|---|---|
| Plain LoRA (seed 0) | 0.457 | 0.435 | 0.090 | 0.054 |
| DoRA | 0.459 | 0.352 | 0.088 | 0.053 |
| rsLoRA | 0.457 | 0.142 | 0.102 | 0.048 |
| PiSSA | 0.459 | 0.113 | 0.107 | 0.051 |
| LoRA+ | 0.457 | 0.098 | 0.139 | 0.051 |

One update at a tenth of the target learning rate cut rsLoRA's, PiSSA's and LoRA+'s loss by 69 to 79% (step 0 and step 1 use different batches, but every run sees the same two batches). Plain LoRA barely moved: seed 0 needed three or four steps to get there, and the other seeds needed up to five. That is the signature of a much larger effective step. Over steps 10 to 29 the same three runs had *higher* loss than plain LoRA, LoRA+ the most, which is typical of a learning rate that is too high. By the end all five runs sit at about 0.05. The final training loss gives no hint that three of them lost 7 to 17 points of general ability.

There is a link to the [sweep](/2026/07/26/lora-rank-and-learning-rate-sweep/). Plain LoRA pushed to a high learning rate also wrecked tool calling (0.3 for rank 1 at 2e-3, 3.7 for rank 16 at 5e-4). But it lost less general ability (62.8 to 62.9) than these variants. So "too large an effective step" explains the direction of the damage. It doesn't explain the size, or why rsLoRA kept tool calling while losing general ability. I'd treat it as the leading hypothesis, not a demonstrated cause.

## What a fair comparison needs

To make claims about the methods themselves, I'd run:

- **rsLoRA at several ranks** with alpha chosen so that rank 64 matches the baseline scale, which is its actual claim. Or sweep its learning rate down from 1e-4.
- **LoRA+ with a learning-rate sweep** for A (for example 1e-5 to 1e-4) at ratio 16, and a smaller ratio.
- **PiSSA with a learning-rate sweep** below 1e-4.
- **A second seed for every configuration** that looks close to the band after tuning.

Each run takes about 10 minutes including evaluation. A small grid per variant is an afternoon of GPU time.

## What I'd take away

- **On SQL at rank 64, no variant beat plain LoRA.** All four were within seed noise on the trained task.
- **Without retuning, rsLoRA, PiSSA and LoRA+ forgot far more.** The general average fell by 7 to 17 points, and LoRA+ lost tool calling entirely. These results are about the configurations I ran, not the methods. All three take larger effective steps at the plain-LoRA learning rate.
- **DoRA is the safe drop-in** among these four: same results as plain LoRA, at 2.6 times the training time, with no learning-rate surprise.
- **Watch more than the training loss and the target metric.** Both looked fine for every variant. Only the off-task evaluations showed the damage.

## Limitations

- One seed per variant, one learning rate, one rank, one task, one model.
- The variants weren't tuned. The settings favor the method the defaults were chosen for: plain LoRA.
- PiSSA's adapter was converted to a plain rank-128 LoRA on the original base for evaluation, as PEFT supports. I didn't check the conversion against evaluating the PiSSA model directly.
- Only five tool-calling outputs are saved per run, so the failure modes are examples.

This post closes the LoRA mini-series. The [QLoRA post](/2026/07/05/qlora-7b-on-a-16gb-laptop-gpu/) showed what fits on 16 GB, and the [rank sweep](/2026/07/26/lora-rank-and-learning-rate-sweep/) showed how rank and learning rate interact.

## References

- Hu, E. J., et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- Liu, S.-Y., et al. (2024). DoRA: Weight-Decomposed Low-Rank Adaptation. ICML 2024. [arXiv:2402.09353](https://arxiv.org/abs/2402.09353)
- Kalajdzievski, D. (2023). A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA. [arXiv:2312.03732](https://arxiv.org/abs/2312.03732)
- Meng, F., Wang, Z., & Zhang, M. (2024). PiSSA: Principal Singular Values and Singular Vectors Adaptation of Large Language Models. NeurIPS 2024. [arXiv:2404.02948](https://arxiv.org/abs/2404.02948)
- Hayou, S., Ghosh, N., & Yu, B. (2024). LoRA+: Efficient Low Rank Adaptation of Large Models. ICML 2024. [arXiv:2402.12354](https://arxiv.org/abs/2402.12354)
