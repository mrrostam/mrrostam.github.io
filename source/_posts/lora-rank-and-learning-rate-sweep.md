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

Every LoRA run in this series has used the same settings: rank 64, alpha 64, all linear layers, learning rate 1e-4. I picked them once and never checked them. This post checks them on the SQL task with Qwen2.5-1.5B-Instruct. It sweeps rank from 1 to 256, learning rate at three ranks, and attention-only against MLP-only adapters. That is twelve runs, one seed each, compared against the five-seed band from the [error bars post](/2026/06/14/error-bars-small-eval-sets/).

Three findings:

1. At a fixed learning rate, low ranks learn less SQL.
2. The learning rate that gets them there depends on rank.
3. In this sweep, whatever learned more SQL also lost more tool calling. At equal SQL scores, the low-rank, high-learning-rate runs lost far more than rank 64 did.

<!-- more -->

## Setup and how to read single-seed runs

The training setup is the one from the [QLoRA post](/2026/07/05/qlora-7b-on-a-16gb-laptop-gpu/), on the bf16 base: 2,000 SQL examples, one epoch (125 steps at batch 16), warmup over 10 steps, then cosine decay. The evaluation is the same too: SQL and tool calling (300 items each), plus a general average over MMLU, ARC-Challenge, HellaSwag and GSM8K. Tool calling is never trained here, so it measures how much of an existing skill survives.

The reference point is rank 64 with LR 1e-4, which is the SFT recipe from earlier posts, run with five seeds:

| Metric | Mean ± SD over 5 seeds | Range |
|---|---|---|
| SQL | 65.7 ± 1.7 | 63.7 to 68.0 |
| Tool calling | 22.3 ± 1.8 | 19.7 to 24.3 |
| General | 64.5 ± 0.6 | 63.6 to 65.2 |
| Base model, no training | SQL 43.0, tool 41.0, general 66.15 | |

Every other configuration has a single seed, so all comparisons below are band comparisons, not significance tests. Being outside the five-seed range is a weak signal on its own. If you train one more seed of the *same* recipe, the chance that it lands outside the range of five earlier seeds is 2/6, one in three. So I also give the distance from the mean in standard deviations (z). I call a difference clear only at about |z| ≥ 3, and even then it is one seed. For SQL I also ran the paired test from the error bars post against each of the five baseline seeds.

The code is `lab/lora_sweep.py` on top of `lab/peft_train.py`.

## Alpha, rank and learning rate

LoRA adds a scaled low-rank update to each frozen weight matrix (see the [LoRA post](/2025/11/01/sft-lora-fine-tuning/) for the full setup):

<div>
$$
h = W x + \frac{\alpha}{r} B A x, \qquad B \in \mathbb{R}^{d \times r}, \; A \in \mathbb{R}^{r \times k}
$$
</div>

Throughout this series alpha equals rank, so the scale $\alpha / r$ is always 1. That choice matters for the learning rate. Adam moves each parameter by roughly the learning rate per step, whatever the size of its gradient. A rank-$r$ adapter has $r$ directions in $BA$, all moving at that speed. So at a fixed learning rate, a higher rank changes the weights faster. With alpha equal to rank, I'd expect the best learning rate to fall as rank grows.

The common alternative fixes alpha (say at 32) and lets the scale $\alpha / r$ shrink as rank grows. That offsets the effect. Thinking Machines' [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/) uses that parametrization and reports a best learning rate that barely depends on rank. My sweep uses alpha = rank, so it is not a reproduction of their setup. I only trained SFT, so their claim about rank 1 being enough for RL isn't tested here either.

## Results

| Run | Layers | LR | Trainable params | SQL | Tool | General | Train time | Peak memory | Outside the 5-seed range on |
|---|---|---|---|---|---|---|---|---|---|
| Base model | | | | 43.0 | 41.0 | 66.15 | | | |
| r1 | all | 1e-4 | 1.2M | 55.3 | 37.0 | 66.0 | 170 s | 3.77 GB | SQL ↓, tool ↑, general ↑ |
| r4 | all | 1e-4 | 4.6M | 60.0 | 33.0 | 65.6 | 178 s | 3.82 GB | SQL ↓, tool ↑, general ↑ |
| r16 | all | 1e-4 | 18.5M | 62.0 | 23.7 | 65.0 | 180 s | 4.03 GB | SQL ↓ |
| **r64 (5 seeds)** | all | 1e-4 | 73.9M | **65.7** | **22.3** | **64.5** | 193 s | 4.85 GB | |
| r256 | all | 1e-4 | 295.4M | 65.7 | 21.7 | 62.1 | 278 s | 8.38 GB | general ↓ |
| r1 | all | 5e-4 | 1.2M | 62.0 | 20.7 | 65.6 | 171 s | 3.77 GB | SQL ↓, general ↑ |
| r1 | all | 2e-3 | 1.2M | 64.0 | 0.3 | 62.9 | 170 s | 3.77 GB | tool ↓, general ↓ |
| r16 | all | 5e-5 | 18.5M | 61.0 | 31.0 | 65.6 | 180 s | 4.03 GB | SQL ↓, tool ↑, general ↑ |
| r16 | all | 2e-4 | 18.5M | 65.0 | 16.0 | 63.3 | 180 s | 4.03 GB | tool ↓, general ↓ |
| r16 | all | 5e-4 | 18.5M | 66.3 | 3.7 | 62.8 | 180 s | 4.03 GB | tool ↓, general ↓ |
| r256 | all | 5e-5 | 295.4M | 66.7 | 18.7 | 62.6 | 279 s | 8.38 GB | tool ↓, general ↓ |
| r64 | attention | 1e-4 | 17.4M | 61.7 | 26.3 | 65.05 | 132 s | 4.01 GB | SQL ↓, tool ↑ |
| r64 | MLP | 1e-4 | 56.4M | 65.0 | 18.3 | 63.8 | 179 s | 4.59 GB | tool ↓ |

The r64 training time is the mean of the five baseline runs, which used the earlier SFT script. Its peak memory comes from the same configuration in the QLoRA post's memory profile, because the baseline runs didn't record memory.

A note on the last column. My report script flags a run as "outside band" if *either* SQL or the general average is outside the range. It doesn't check tool calling, and it doesn't say which metric moved. Several flagged runs moved only on the general average, and some of those moves are tiny. r16 at 2e-4 is flagged with a general score of 63.3 against a range that starts at 63.6, a distance of half a standard deviation. Read the column together with the z-scores below.

## Rank at a fixed learning rate

![Three panels against LoRA rank at learning rate 1e-4. SQL rises from 55.3 at rank 1 to 60.0, 62.0, 65.7 (the 5-seed mean at rank 64) and 65.7 at rank 256. Tool calling falls from 37.0 to 33.0, 23.7, 22.3 and 21.7. The general average falls from 66.0 to 65.6, 65.0, 64.5 and 62.1](/images/lora-sweep/rank-sweep.png)

At LR 1e-4, SQL climbs with rank and levels off at 64:

- **Rank 1: 55.3, clearly lower.** That is 6.2 SDs below the mean, and the paired test against every baseline seed gives p < 0.001.
- **Rank 4: 60.0, clearly lower.** 3.4 SDs below, and the paired interval excludes zero against 4 of 5 seeds.
- **Rank 16: 62.0, probably lower.** 2.2 SDs below, and the paired interval excludes zero against 3 of 5 seeds.
- **Rank 256: 65.7,** the same as the five-seed mean.

The other two metrics move the other way. Rank 1 kept 37.0 on tool calling (8.3 SDs above the mean; the base model has 41.0), and its general score of 66.0 is almost the base model's 66.15. Low rank at this learning rate means less learning and less forgetting, the trade-off [Biderman et al.](https://arxiv.org/abs/2405.09673) summed up as "LoRA learns less and forgets less". My reading is that the fixed learning rate made the small adapters move less. The learning-rate results below fit that reading, but they don't test it directly.

At the top end, rank 256 matched rank 64 on SQL but scored 62.1 on general. That is 4.0 SDs below the five-seed mean, and the paired interval excludes zero against 4 of 5 seeds. It was below the five-seed range on all four general benchmarks: MMLU 58.2 (range 59.0 to 59.5), ARC-C 72.0 (73.6 to 74.4), HellaSwag 63.6 (64.4 to 66.0) and GSM8K 54.4 (56.8 to 61.6). It also took 44% longer to train than the five-seed mean (278 s against 193 s) and needed 8.38 GB, against 4.85 GB for rank 64. Rank 256 at LR 5e-5 didn't recover the general score either (62.6). On this task, rank 256 cost more and forgot more without learning more. That is one seed per learning rate.

## The best learning rate depends on rank

![SQL and tool-calling accuracy against learning rate for rank 1, 16 and 256. On SQL, rank 1 climbs from 55.3 at 1e-4 to 62.0 at 5e-4 and 64.0 at 2e-3; rank 16 climbs from 61.0 at 5e-5 to 66.3 at 5e-4; rank 256 scores 66.7 at 5e-5 and 65.7 at 1e-4. On tool calling, rank 1 falls from 37.0 to 20.7 to 0.3, and rank 16 falls from 31.0 to 3.7](/images/lora-sweep/lr-by-rank.png)

On SQL, the learning rate needed to reach the rank-64 band rises as rank falls:

- **Rank 1** reaches the range only at 2e-3 (64.0), 20 times the default. 2e-3 was the top of my grid, so rank 1's best learning rate may be even higher.
- **Rank 16** reaches the range at 2e-4 (65.0) and stays there at 5e-4 (66.3). The gap between those two is within seed noise.
- **Rank 256** scored 66.7 at 5e-5 and 65.7 at 1e-4. Both are inside the range, so this sweep can't say whether rank 256 prefers the lower rate.

That matches the expectation from the parametrization: with alpha equal to rank, lower ranks need larger learning rates. Rank 1 and rank 16 show it clearly. At rank 256, the data can't tell the two rates apart. A reader using a fixed alpha should not copy these learning rates.

## SQL gains came with tool-calling losses

The right panel above shows the cost. Every run that reached the band on SQL by raising the learning rate lost tool calling:

- **Rank 1 at 2e-3** scored 0.3 on tool calling (12.5 SDs below the band mean).
- **Rank 16 at 5e-4** scored 3.7 (10.6 SDs below).
- **Rank 16 at 2e-4** scored 16.0 (3.6 SDs below).

Here is every run on one plot:

![Scatter of SQL against tool-calling accuracy for every sweep run. The base model sits at 43.0 SQL and 41.0 tool calling. Runs with less SQL keep more tool calling: rank 1 at 55.3 and 37.0, rank 4 at 60.0 and 33.0. Runs that reach 64 to 67 on SQL range from 0.3 tool calling (rank 1 at LR 2e-3) and 3.7 (rank 16 at 5e-4) up to 21.7 (rank 256), next to the five rank-64 seeds at 19.7 to 24.3](/images/lora-sweep/sql-vs-tool.png)

Two patterns stand out:

- **The runs line up from the base model down and to the right.** More SQL comes with less tool calling.
- **Rank and learning rate are not interchangeable.** Look at the single-seed runs with 64 to 67 on SQL, all inside the band. Their tool-calling scores range from 0.3 to 21.7, and the five rank-64 seeds sit at 19.7 to 24.3. The low-rank runs pushed to a high learning rate kept almost none of it. Rank 64 at 1e-4 and rank 256 kept about 22.

The tool-calling gaps here are 10 to 12 standard deviations, too large to be seed noise. Both are still single runs.

The saved samples show what went wrong. Each run saves only five tool-calling outputs, so these are examples, not rates. Asked for a wallet lookup, rank 1 at 2e-3 wrote `SELECT * FROM Get Wallet Assets by Chain WHERE chain = "ethereum" AND address = ...`. It answered a tool-calling prompt with SQL. Rank 16 at 5e-4 produced the right function call but without the list brackets the format requires, and on another prompt wrote a REST path (`GET /royal_matches?page=0&limit=50`). Rank 1 at 1e-4 produced bracketed calls in three of its five samples. The collapsed runs had learned "output SQL" too broadly.

The general average was more mixed. The high-learning-rate runs were below the range (62.8 to 63.3, 2.1 to 2.9 SDs), but so was rank 256 at both learning rates. So general ability doesn't line up with SQL the way tool calling does.

## Attention only or MLP only

At rank 64:

| Layers | Trainable params | SQL | Tool | General | Train time |
|---|---|---|---|---|---|
| All linear layers (5 seeds) | 73.9M | 65.7 | 22.3 | 64.5 | 193 s |
| MLP only | 56.4M | 65.0 | 18.3 | 63.8 | 179 s |
| Attention only | 17.4M | 61.7 | 26.3 | 65.05 | 132 s |
| *All layers, rank 16* | *18.5M* | *62.0* | *23.7* | *65.0* | *180 s* |

MLP-only is inside the range on SQL and general. Its tool score (18.3) is just below the range, at 2.3 SDs. Attention-only probably learned less SQL: 61.7 is 2.4 SDs below the mean, and the paired interval excludes zero against 4 of 5 seeds. It kept a bit more tool calling (26.3, 2.3 SDs above). It was also the fastest run, 132 s against 193 s, because it skips the three large MLP projections in every layer.

LoRA Without Regret argues that MLP layers matter more than attention. These numbers point the same way, but they don't separate two explanations. Attention-only has 17.4M parameters, under a quarter of the full adapter. The all-layer rank-16 adapter has almost the same count (18.5M) and lands in the same place: 62.0 SQL, 23.7 tool calling, 65.0 general. In this sweep, the parameter count predicts the outcome as well as the layer type does. With alpha equal to rank and a single seed per run, I can't tell those apart.

## Cost

Rank barely changes cost up to 64. From rank 1 to rank 16, training time goes from 170 to 180 s and peak memory from 3.77 to 4.03 GB. Most of the memory is the base model and activations, not the adapter. Rank 256 is the exception: 295.4M trainable parameters, 278 s, and 8.38 GB, because the adapter's gradients and AdamW state grow with rank.

## What I'd take away

- **The default (rank 64, alpha 64, LR 1e-4) was a reasonable choice for this task.** Nothing in the sweep beat it on SQL by more than seed noise. Rank 256 matched it on SQL and forgot more.
- **If you keep alpha equal to rank, retune the learning rate when you change rank.** Rank 1 needed about 20 times the learning rate to reach the same SQL score. At that rate, tool calling collapsed.
- **Don't judge a LoRA configuration on the trained task alone.** Configurations that tie on SQL differed by more than 20 points on a skill they weren't trained on.
- **Attention-only adapters are cheaper and probably learned less SQL.** Here, a parameter-matched all-layer adapter did about the same, so I can't say the layer type matters.

## Limitations

- Every non-baseline run is a single seed. The band comes from five seeds of one configuration, and I assumed the seed spread is similar for the others.
- The learning-rate grid is coarse and doesn't bracket the best rate for rank 1.
- Alpha equals rank throughout. Under a fixed alpha the learning rates would shift, and the rank comparisons at a fixed learning rate would come out differently.
- One task (SQL), one model (1.5B), one epoch on 2,000 examples. "LoRA Without Regret" studies much larger datasets, where low ranks run out of capacity. That regime isn't tested here.
- Only five tool-calling outputs are saved per run, so the failure modes above are examples.

**Next:** [LoRA variants](/2026/08/16/lora-variants-dora-pissa-rslora-loraplus/) runs DoRA, rsLoRA, PiSSA and LoRA+ at this same default setting, and finds out what happens when a variant changes the effective step size without retuning.

## References

- Hu, E. J., et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
- Schulman, J., & Thinking Machines Lab (2025). LoRA Without Regret. *Thinking Machines Lab: Connectionism*. [thinkingmachines.ai/blog/lora](https://thinkingmachines.ai/blog/lora/)
- Biderman, D., et al. (2024). LoRA Learns Less and Forgets Less. [arXiv:2405.09673](https://arxiv.org/abs/2405.09673)
