---
title: "LoRA Rank and Learning Rate: A Sweep from Rank 1 to 256"
date: 2026-07-26 10:00:00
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

I got a rank-1 LoRA adapter to score 64.0% on SQL, close to the 65.7% I'd been getting with rank 64. All it took was 20 times the learning rate. Then I checked tool calling, a skill the model had before training. It got one question right out of 300.

Every LoRA run in this series has used rank 64, alpha 64, all linear layers and learning rate 1e-4. I picked those once and never checked them. This post sweeps rank from 1 to 256 and the learning rate at three ranks, and tries attention-only against MLP-only adapters, on SQL with Qwen2.5-1.5B-Instruct.

<!-- more -->

## Why rank changes the learning rate

LoRA adds a scaled low-rank update to each frozen weight matrix (see the [LoRA post](/2025/11/01/sft-lora-fine-tuning/) for the full setup):

<div>
$$
h = W x + \frac{\alpha}{r} B A x, \qquad B \in \mathbb{R}^{d \times r}, \quad A \in \mathbb{R}^{r \times k}
$$
</div>

Throughout this series alpha equals rank, so the multiplier $\alpha / r$ stays at 1 whatever the rank. Adding rank then gives the adapter more terms contributing to the weight update, so the same optimizer learning rate can produce a larger effective change. With alpha equal to rank, I expected smaller adapters to need a higher learning rate.

The common alternative fixes alpha (say at 32) and lets $\alpha / r$ shrink as rank grows, which offsets that effect. Thinking Machines' [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/) uses that parametrization and reports a best learning rate that barely depends on rank. My sweep uses alpha = rank, so it isn't a reproduction of their setup, and its learning rates shouldn't be copied into a fixed-alpha setup.

## What I trained and measured

The training setup is the one from the [QLoRA post](/2026/07/05/qlora-7b-on-a-16gb-laptop-gpu/), on the bf16 base: 2,000 SQL examples, one epoch (125 steps at batch 16), 10 warmup steps, then cosine decay. I score SQL and tool calling (300 items each), plus a general average over MMLU, ARC-Challenge, HellaSwag and GSM8K. Tool calling is never trained here, so it measures how much of an existing skill survives.

I already had five runs at rank 64 and LR 1e-4 from the [error bars post](/2026/06/14/error-bars-small-eval-sets/):

| Metric | Mean ± SD over 5 seeds | Range |
|---|---|---|
| SQL | 65.7 ± 1.7 | 63.7 to 68.0 |
| Tool calling | 22.3 ± 1.8 | 19.7 to 24.3 |
| General | 64.5 ± 0.6 | 63.6 to 65.2 |
| Base model, no training | SQL 43.0, tool 41.0, general 66.15 | |

The twelve new runs have one seed each. So the comparisons below are against that band, not significance tests, and the band is descriptive: landing inside it doesn't prove two recipes are equivalent. I give distances from the band mean in baseline standard deviations, and treat about 3 or more as a strong signal for one run. Five seeds give a rough estimate of the spread, and other configurations may vary more. For SQL and the general average I also ran the paired bootstrap from the error bars post against each of the five baseline seeds. The code is `lab/lora_sweep.py` on top of `lab/peft_train.py`.

| Run | Layers | LR | Trainable params | SQL | Tool | General |
|---|---|---|---|---|---|---|
| Base model | | | | 43.0 | 41.0 | 66.15 |
| r1 | all | 1e-4 | 1.2M | 55.3 | 37.0 | 66.0 |
| r4 | all | 1e-4 | 4.6M | 60.0 | 33.0 | 65.6 |
| r16 | all | 1e-4 | 18.5M | 62.0 | 23.7 | 65.0 |
| **r64 (5 seeds)** | all | 1e-4 | 73.9M | **65.7** | **22.3** | **64.5** |
| r256 | all | 1e-4 | 295.4M | 65.7 | 21.7 | 62.1 |
| r1 | all | 5e-4 | 1.2M | 62.0 | 20.7 | 65.6 |
| r1 | all | 2e-3 | 1.2M | 64.0 | 0.3 | 62.9 |
| r16 | all | 5e-5 | 18.5M | 61.0 | 31.0 | 65.6 |
| r16 | all | 2e-4 | 18.5M | 65.0 | 16.0 | 63.3 |
| r16 | all | 5e-4 | 18.5M | 66.3 | 3.7 | 62.8 |
| r256 | all | 5e-5 | 295.4M | 66.7 | 18.7 | 62.6 |
| r64 | attention | 1e-4 | 17.4M | 61.7 | 26.3 | 65.05 |
| r64 | MLP | 1e-4 | 56.4M | 65.0 | 18.3 | 63.8 |

## At a fixed learning rate, SQL plateaus at rank 64

![Three panels against LoRA rank at learning rate 1e-4. SQL rises from 55.3 at rank 1 to 60.0, 62.0, 65.7 (the 5-seed mean at rank 64) and 65.7 at rank 256. Tool calling falls from 37.0 to 33.0, 23.7, 22.3 and 21.7. The general average falls from 66.0 to 65.6, 65.0, 64.5 and 62.1](/images/lora-sweep/rank-sweep.png)

At LR 1e-4, SQL rose from 55.3 at rank 1 to 65.7 at rank 64, then stopped improving. Rank 1 is 6.2 SDs below the band mean, and its paired test against every baseline seed gives p < 0.001. Rank 4 (60.0) is 3.4 SDs below. Rank 16 (62.0) is 2.2 SDs below, probably lower.

Tool calling and the general average move the other way. Rank 1 kept 37.0 on tool calling (the base model has 41.0) and scored 66.0 on general, almost the base model's 66.15. That is the trade-off [Biderman et al.](https://arxiv.org/abs/2405.09673) summed up as "LoRA learns less and forgets less". My reading is that at a fixed learning rate the small adapters simply moved the weights less. The learning-rate results below fit that reading but don't test it directly.

At the top end, rank 256 matched rank 64 on SQL but scored 62.1 on general, 4.0 SDs below the band mean, and the paired interval excluded zero against 4 of 5 seeds. It was below the five-seed range on all four general benchmarks. It also took 278 s to train against 193 s for the five-seed mean (44% longer; the baseline seeds used the earlier SFT script), and needed 8.38 GB of memory against 4.85 GB for rank 64, because the adapter's gradients and AdamW state grow with rank. Dropping the learning rate to 5e-5 didn't recover the general score (62.6). Up to rank 16, cost barely changes: from rank 1 to rank 16, training time goes from 170 to 180 s and peak memory from 3.77 to 4.03 GB. Most of the memory is the base model and activations.

## Can a higher learning rate rescue rank 1?

![SQL and tool-calling accuracy against learning rate for rank 1, 16 and 256. On SQL, rank 1 climbs from 55.3 at 1e-4 to 62.0 at 5e-4 and 64.0 at 2e-3; rank 16 climbs from 61.0 at 5e-5 to 66.3 at 5e-4; rank 256 scores 66.7 at 5e-5 and 65.7 at 1e-4. On tool calling, rank 1 falls from 37.0 to 20.7 to 0.3, and rank 16 falls from 31.0 to 3.7](/images/lora-sweep/lr-by-rank.png)

On SQL, yes. Smaller adapters needed a higher learning rate to reach the baseline range. Rank 1 got there only at 2e-3 (64.0), 20 times the default. That was the top of my grid and the only tested rate that brought rank 1 into the range, so its best rate may be higher still. Rank 16 reached the range at 2e-4 (65.0) and stayed there at 5e-4 (66.3); the gap between those two is within seed noise. Rank 256 scored 66.7 at 5e-5 and 65.7 at 1e-4, both inside the range, so the sweep can't say whether it prefers the lower rate. This is what I'd expect with alpha equal to rank.

The right panel shows the price. At rank 1, the higher learning rate wiped out almost every correct tool call.

## Same SQL score, very different tool calling

![Scatter of SQL against tool-calling accuracy for every sweep run. The base model sits at 43.0 SQL and 41.0 tool calling. Runs with less SQL keep more tool calling: rank 1 at 55.3 and 37.0, rank 4 at 60.0 and 33.0. Runs that reach 64 to 67 on SQL range from 0.3 tool calling (rank 1 at LR 2e-3) and 3.7 (rank 16 at 5e-4) up to 21.7 (rank 256), next to the five rank-64 seeds at 19.7 to 24.3](/images/lora-sweep/sql-vs-tool.png)

At a fixed learning rate, higher ranks generally learned more SQL and kept less tool calling, so the runs line up from the base model down and to the right. Raising the learning rate at low rank made the retention problem much worse.

Look at the runs clustered around 65% SQL. Rank 16 at 5e-4 scored 66.3 on SQL, slightly above the rank-64 mean, and 3.7 on tool calling against 22.3. Rank 1 at 2e-3 scored 64.0 and 0.3. Rank 16 at 2e-4 scored 65.0 and 16.0. Meanwhile rank 256, at either learning rate, and the five rank-64 seeds kept about 19 to 24. For the two most extreme runs that is a gap of about 19 and 22 points, against a seed-to-seed SD of 1.8 points at rank 64. Each low-rank run is still a single seed.

Each run saves only five tool-calling outputs, so the samples show failure modes, not rates. Asked for a wallet lookup, rank 1 at 2e-3 wrote `SELECT * FROM Get Wallet Assets by Chain WHERE chain = "ethereum" AND address = ...`. It answered a tool-calling prompt with SQL. Rank 16 at 5e-4 produced the right function call but without the list brackets the format requires, and on another prompt wrote a REST path (`GET /royal_matches?page=0&limit=50`). Rank 1 at 1e-4 produced bracketed calls in three of its five samples. So the samples show both task confusion and broken formatting, and an exact-match score can't tell lost ability from a lost output format.

The general average was more mixed. The three high-learning-rate runs that reached the SQL range were below the general range (62.8 to 63.3, 2.1 to 2.9 SDs below the mean), but so was rank 256 at both learning rates. Rank 1 at 5e-4 stayed at 65.6. General ability doesn't line up with SQL the way tool calling does.

## Does adapter placement matter?

At rank 64, MLP-only (56.4M parameters) was inside the range on SQL (65.0) and general (63.8), with tool calling just below (18.3). Attention-only (17.4M) probably learned less SQL: 61.7, 2.4 SDs below the mean, with the paired interval excluding zero against 4 of 5 seeds. It kept a bit more tool calling (26.3) and was the fastest run, 132 s against 193 s, because it skips the three large MLP projections in every layer.

LoRA Without Regret argues that MLP layers matter more than attention, and these numbers point the same way. But the attention adapter also has less than a quarter of the parameters. The all-layer rank-16 adapter has almost the same count (18.5M) and scored about the same: 62.0 SQL, 23.7 tool, 65.0 general. That comparison doesn't isolate placement from size, and the two also differ in rank.

## What I'd use for the next run

For this model and training budget, I'd keep rank 64, alpha 64 and LR 1e-4. Nothing in the sweep beat it on SQL by more than seed noise, and rank 256 matched it on SQL while forgetting more. If I needed a smaller adapter, I'd sweep the learning rate again and keep tool calling in the evaluation. Picking the winner on SQL alone would have made rank 16 at 5e-4 look like an upgrade.

The scope is narrow: alpha equal to rank, one task, one 1.5B model, and one epoch on 2,000 examples. LoRA Without Regret studies much larger datasets, where low ranks run out of capacity. That regime isn't tested here.

That leaves another question. What happens if I keep these settings and change how the adapter itself works? In the [next post](/2026/08/16/lora-variants-dora-pissa-rslora-loraplus/), I try DoRA, rsLoRA, PiSSA and LoRA+. All four land inside the usual SQL range. One scores zero on tool calling.

## References

- Hu, E. J., et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- Schulman, J., & Thinking Machines Lab (2025). LoRA Without Regret. *Thinking Machines Lab: Connectionism*. [thinkingmachines.ai/blog/lora](https://thinkingmachines.ai/blog/lora/)
- Biderman, D., et al. (2024). LoRA Learns Less and Forgets Less. [arXiv:2405.09673](https://arxiv.org/abs/2405.09673)
