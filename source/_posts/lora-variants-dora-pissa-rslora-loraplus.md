---
title: "LoRA Variants Without Retuning: DoRA, rsLoRA, PiSSA and LoRA+"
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

I asked my SQL-fine-tuned model to look up the assets in an Ethereum wallet. It answered `SELECT * FROM Get Wallet Assets By Chain WHERE chain = "ethereum" AND address = ...`. That adapter, trained with LoRA+, had scored 64.3% on SQL, inside my usual LoRA range. On the 300 tool-calling test questions it scored 0.0.

LoRA+ was one of four LoRA variants I switched on with the same settings as my plain-LoRA baseline: rank 64, alpha 64, LR 1e-4, on Qwen2.5-1.5B-Instruct. All four landed in plain LoRA's SQL range. Three of them lost 7 to 17 points on general benchmarks. I didn't retune anything, so this post is about how well plain-LoRA settings transfer to each variant, not about which method is better.

<!-- more -->

## What changes when you switch variants?

Plain LoRA adds $\frac{\alpha}{r} B A$ to a frozen weight $W$. $B$ starts at zero, so the model starts exactly at the base model (see the [LoRA post](/2025/11/01/sft-lora-fine-tuning/)). All four variants are flags in PEFT:

| Variant | What it changes | Setting used |
|---|---|---|
| DoRA | Learns a magnitude per output channel plus a LoRA direction | `use_dora=True` |
| rsLoRA | Scale $\alpha / \sqrt{r}$ instead of $\alpha / r$ | `use_rslora=True`, alpha 64 |
| PiSSA | Initializes A and B from the top-$r$ singular vectors of W | `init_lora_weights="pissa"` (full SVD) |
| LoRA+ | B gets a larger learning rate than A | ratio 16 (B at 1.6e-3, A at 1e-4) |

**DoRA** ([Liu et al., 2024](https://arxiv.org/abs/2402.09353)) rewrites the adapted weight as a magnitude times a unit direction:

<div>
$$
W' = m \odot \frac{W + \frac{\alpha}{r} B A}{\Vert W + \frac{\alpha}{r} B A \Vert_c}
$$
</div>

Here $\Vert \cdot \Vert_c$ is the norm taken separately for each output channel, and $m$ is a learned vector with one entry per output channel, initialized to those norms for $W$. Only the direction gets the low-rank update. The catch is that those norms have to be recomputed for the adapted weight in every forward pass.

**rsLoRA** ([Kalajdzievski, 2023](https://arxiv.org/abs/2312.03732)) argues that $\alpha / r$ shrinks the update too much at high rank, and uses $\alpha / \sqrt{r}$ instead. At rank 64 with alpha 64, the scale goes from 1 to 8. At a single rank that is exactly plain LoRA with alpha 512. The paper's point is about comparing ranks. Run at one rank with an unchanged alpha, rsLoRA just multiplies the adapter's output by 8.

**PiSSA** ([Meng et al., 2024](https://arxiv.org/abs/2404.02948)) takes the singular value decomposition $W = U S V^\top$ and moves the top $r$ components into the adapter:

<div>
$$
B = U_r S_r^{1/2}, \qquad A = S_r^{1/2} V_r^\top, \qquad W_{\text{res}} = W - B A
$$
</div>

The residual $W_{\text{res}}$ is frozen. The model still starts at the base model, but the trainable part now holds the largest singular components of each weight instead of a zero update.

**LoRA+** ([Hayou et al., 2024](https://arxiv.org/abs/2402.12354)) argues that $B$ should learn faster than $A$. I used a ratio of 16.

## The experiment

Everything matches the plain-LoRA baseline from the [rank and learning rate sweep](/2026/07/26/lora-rank-and-learning-rate-sweep/): 2,000 SQL examples, one epoch (125 steps at batch 16), 10 warmup steps then cosine decay, rank 64 with alpha 64 on all linear layers, LR 1e-4, AdamW without weight decay. Each variant ran once with seed 0, so it saw the same batches in the same order as baseline seed 0. I score SQL and tool calling (300 items each) and the general average over MMLU, ARC-Challenge, HellaSwag and GSM8K. Tool calling is never trained, so it measures forgetting of a skill the base model had (41.0).

The reference is the five-seed plain-LoRA band from the [error bars post](/2026/06/14/error-bars-small-eval-sets/). Each variant is a single seed, so these are comparisons against a band, not significance tests. The code is `lab/lora_variants.py` on top of `lab/peft_train.py`.

## Same SQL scores, very different forgetting

![Three panels of dot plots, one seed per variant, against the five plain-LoRA seeds' range. SQL: DoRA 66.0, rsLoRA 66.7, PiSSA 68.0, LoRA+ 64.3, all inside the range. Tool calling: DoRA 24.0 and rsLoRA 22.0 inside, PiSSA 10.7 and LoRA+ 0.0 far below. General average: DoRA 64.2 inside, rsLoRA 57.3, PiSSA 55.5 and LoRA+ 47.4 far below](/images/lora-variants/scores.png)

| Model | SQL | Tool | GSM8K | General | Train time |
|---|---|---|---|---|---|
| Base model | 43.0 | 41.0 | 64.4 | 66.15 | |
| **Plain LoRA, 5 seeds (mean)** | **65.7** | **22.3** | **59.8** | **64.5** | 193 s |
| *5-seed range* | *63.7–68.0* | *19.7–24.3* | *56.8–61.6* | *63.6–65.2* | |
| DoRA | 66.0 | 24.0 | 58.4 | 64.2 | 520 s |
| rsLoRA | 66.7 | 22.0 | 43.6 | 57.3 | 198 s |
| PiSSA | 68.0 | 10.7 | 37.6 | 55.5 | 198 s + 50.5 s SVD |
| LoRA+ | 64.3 | 0.0 | 15.6 | 47.4 | 198 s |

All four SQL scores are inside the band. PiSSA's 68.0 equals the best baseline seed, and its paired test excluded zero against only 1 of the 5 baseline seeds; none of the others did against any seed. So there was no clear SQL improvement from any variant in these runs.

The general average tells a different story. rsLoRA, PiSSA and LoRA+ fell 7 to 17 points below the band mean, the smallest of those drops more than ten baseline standard deviations. The paired interval excluded zero against all five baseline seeds for each of them, and all three scored below the plain-LoRA range on every one of the four benchmarks. GSM8K fell the most: 43.6, 37.6 and 15.6, against a band of 56.8 to 61.6. I have no seed spread for the variants themselves, but these drops are far outside anything plain LoRA did.

Tool calling split them further. LoRA+ went to zero, and all five of its saved tool-calling samples were SQL queries like the wallet one above (each run keeps only five, so they show failure modes, not rates). The same failure appeared in the sweep for rank 1 at LR 2e-3. PiSSA (10.7) failed differently: some outputs drifted into prose, one with a SQL query in the middle. rsLoRA still scored 22.0 on tool calling, inside the band, even as its GSM8K score fell to 43.6. PiSSA's adapter was converted to a plain rank-128 LoRA on the original base for evaluation, as PEFT supports. I didn't check the conversion against evaluating the PiSSA model directly.

DoRA was the only variant inside the baseline range on every benchmark: SQL 66.0, tool 24.0, general 64.2. It took 520 s to train, 2.6 times the 198 s of the other variants in the same session and 2.7 times the baseline seeds' 193 s. Peak memory barely moved (4.86 against 4.85 GB); the extra time is the per-channel norm computation. Evaluation was slower too (1,609 s against 330 to 381 s), but I evaluated it unmerged. Merged into the base weights for serving, DoRA has no inference overhead. One seed can't rule out a gain smaller than the band width, about 4 points on SQL, but I saw nothing for the extra training time.

## Why the first few updates matter

Looking at the code afterwards, the shared setting wasn't neutral. It was the plain-LoRA setting, and three variants change how big an update the same learning rate produces.

At rank 64, rsLoRA multiplies the adapter output by 8. With the same optimizer settings, that can produce much larger early updates. A matched rsLoRA run at rank 64 would lower alpha or the learning rate; with alpha 8 it would be identical to the baseline. LoRA+ trains $B$ at 16 times the learning rate. At the start $B = 0$, so the first changes to the weights are $\delta B \cdot A$, and $B$'s learning rate sets their size. The LoRA+ paper treats the base learning rate as something to tune along with the ratio. PiSSA starts with both matrices holding the square roots of the largest singular values, where plain LoRA starts with $B = 0$ and a small $A$. A step on one matrix is multiplied by the other, much larger one, so the same learning rate can move $W$ much more. DoRA doesn't change the scale, and it stayed in the band.

The training loss is consistent with this. All runs saw the same batches in the same order, and the first update uses the warmup's first learning rate: 1e-5, or for LoRA+, 1e-5 on $A$ and 1.6e-4 on $B$.

![Training loss over the first 20 of 125 steps. All runs start near 0.46. After one update, plain LoRA (seed 0) is at 0.435, DoRA at 0.352, rsLoRA at 0.142, PiSSA at 0.113 and LoRA+ at 0.098. Plain LoRA's five seeds reach about 0.1 by step 5. From about step 7 on, LoRA+ in particular has higher loss than plain LoRA, peaking at 0.294 at step 10](/images/lora-variants/early-loss.png)

| Run | Loss at step 0 | Loss after 1 update | Mean, steps 10–29 | Mean, last 25 steps |
|---|---|---|---|---|
| Plain LoRA (seed 0) | 0.457 | 0.435 | 0.090 | 0.054 |
| DoRA | 0.459 | 0.352 | 0.088 | 0.053 |
| rsLoRA | 0.457 | 0.142 | 0.102 | 0.048 |
| PiSSA | 0.459 | 0.113 | 0.107 | 0.051 |
| LoRA+ | 0.457 | 0.098 | 0.139 | 0.051 |

One update at a tenth of the target learning rate cut rsLoRA's, PiSSA's and LoRA+'s loss by 69 to 79%. Steps 0 and 1 use different batches, but every run sees the same two. Plain LoRA seed 0 needed three or four steps to get that low. Over steps 10 to 29 the same three runs had *higher* loss than plain LoRA, LoRA+ the most, which is what a too-high learning rate usually looks like. By the end, all five runs sit at about 0.05. The final training loss gives no hint that three of them lost 7 to 17 points of general ability. I didn't measure the actual weight changes, so this is evidence of different dynamics, not a measurement of step size.

## What the loss curve can't tell me

The [sweep](/2026/07/26/lora-rank-and-learning-rate-sweep/) offers a partial counterexample. Plain LoRA pushed to a high learning rate also wrecked tool calling (0.3 for rank 1 at 2e-3, 3.7 for rank 16 at 5e-4), but it lost less general ability (62.8 to 62.9) than these variants. So "too large an effective step" fits the direction of the damage. It doesn't explain the size, or why rsLoRA kept tool calling while losing general ability. I treat it as the leading hypothesis.

A fair comparison of the methods would sweep each variant's learning rate down from 1e-4, test rsLoRA across several ranks with alpha set so that rank 64 matches the baseline scale (its actual claim), try LoRA+ with a lower base rate and a smaller ratio, and repeat anything that lands near the band with a second seed.

## What I'd check before switching adapters

If I'd picked an adapter on SQL accuracy and training loss, both of which looked fine for every variant, I could have shipped a model that couldn't make a single correct tool call. Next time I switch on a variant, I'd retune its learning rate first and keep a small off-task evaluation running alongside the target task. Among these four, DoRA was the only one that worked as a drop-in at plain-LoRA settings, at 2.6 times the training time.

That closes the LoRA part of the series, which started with fitting a 7B model on 16 GB in the [QLoRA post](/2026/07/05/qlora-7b-on-a-16gb-laptop-gpu/). In the [next post](/2026/09/06/reinforce-rloo-grpo-gsm8k/), I write REINFORCE, RLOO and GRPO from scratch and train on GSM8K with a reward that only checks the final number. One GRPO run reached 54.0% at step 150 and scored 0.0% fifty steps later.

## References

- Hu, E. J., et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- Liu, S.-Y., et al. (2024). DoRA: Weight-Decomposed Low-Rank Adaptation. ICML 2024. [arXiv:2402.09353](https://arxiv.org/abs/2402.09353)
- Kalajdzievski, D. (2023). A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA. [arXiv:2312.03732](https://arxiv.org/abs/2312.03732)
- Meng, F., Wang, Z., & Zhang, M. (2024). PiSSA: Principal Singular Values and Singular Vectors Adaptation of Large Language Models. NeurIPS 2024. [arXiv:2404.02948](https://arxiv.org/abs/2404.02948)
- Hayou, S., Ghosh, N., & Yu, B. (2024). LoRA+: Efficient Low Rank Adaptation of Large Models. ICML 2024. [arXiv:2402.12354](https://arxiv.org/abs/2402.12354)
