---
title: "QLoRA: Fine-Tuning a 7B Model on a 16 GB Laptop GPU"
date: 2026-07-05 10:00:00
toc: true
tags:
  - machine-learning
  - llm
  - post-training
  - fine-tuning
  - lora
  - quantization
  - pytorch
categories:
  - Machine Learning
---

Every experiment in this series so far used Qwen2.5-1.5B-Instruct. That isn't because 1.5B is the right size. It's what fits comfortably on my laptop's RTX 3080 (16 GB) with plain LoRA. This post moves up to Qwen2.5-7B-Instruct on the same card using [QLoRA](https://arxiv.org/abs/2305.14314): a frozen base model stored in 4-bit NF4, with a LoRA adapter trained on top in bf16.

I did three things. First, I measured how much memory each trick saves and what it costs in speed, on the 1.5B and the 7B. Second, I checked whether training on a 4-bit base hurts quality, using three QLoRA seeds against the five-seed LoRA band from the [error bars post](/2026/06/14/error-bars-small-eval-sets/). Third, I trained the 7B on the same SQL task.

The short version: the 7B fits at 8.55 GB and trains in about 12 minutes. It gains 14 points on SQL and loses nothing measurable on the general benchmarks. On the 1.5B, QLoRA matches LoRA on SQL, but the quantized model scores about 4.5 points lower on the general benchmarks. Most of that gap disappears when the same adapter runs on the bf16 base.

<!-- more -->

## Setup

The task, data and evaluation are the ones from the [error bars post](/2026/06/14/error-bars-small-eval-sets/): one epoch over 2,000 text-to-SQL examples (125 steps at batch 16, micro-batch 4), LoRA rank 64 with alpha 64 on all linear layers, and a learning rate of 1e-4 with 10 warmup steps and cosine decay. SQL and tool calling have 300 test items each. "General" is the mean of MMLU (1,000 items), ARC-Challenge (500), HellaSwag (500) and GSM8K (250). Tool calling is never trained here, so it measures forgetting of a skill the base model had.

The baseline is the five-seed LoRA band from that post: bf16 base, gradient checkpointing on, same everything else.

| Metric | 5-seed bf16 LoRA, mean ± SD | Range |
|---|---|---|
| SQL | 65.7 ± 1.7 | 63.7 to 68.0 |
| Tool calling | 22.3 ± 1.8 | 19.7 to 24.3 |
| General | 64.5 ± 0.6 | 63.6 to 65.2 |

The code is `lab/peft_train.py` (a configurable PEFT trainer with the same data order and schedule as the earlier SFT script) and `lab/qlora.py` (the memory profile, the 7B ladder and the 7B run). The quantization is bitsandbytes NF4 with double quantization and bf16 compute.

Memory is `torch.cuda.max_memory_allocated()` for the process, in GiB, the unit PyTorch reports. I write it as GB. No other process was on the GPU during these runs, so the step times are comparable.

## Where the memory goes

Training memory has four parts:

- **Frozen weights.** 2 bytes per parameter in bf16.
- **Activations** saved during the forward pass for the backward pass. They grow with batch size, sequence length and depth.
- **Adapter weights and gradients.** The 1.5B adapter has 73.9M trainable parameters.
- **Optimizer state.** AdamW keeps two moments per trainable parameter.

QLoRA's 4-bit weights only shrink the first part. Gradient checkpointing shrinks the second. A paged 8-bit optimizer shrinks the fourth.

Here is each trick on the 1.5B, 30 steps per configuration:

![Peak memory on Qwen2.5-1.5B. bf16 LoRA 8.22 GB at 1.12 s/step; with gradient checkpointing 4.85 GB at 1.58 s/step; NF4 6.41 GB at 1.22 s/step; NF4 with checkpointing 3.04 GB at 1.74 s/step; adding paged 8-bit AdamW 2.54 GB at 1.74 s/step. The frozen weights are 2.88 GB in bf16 and 1.06 GB in NF4](/images/qlora/memory-1.5b.png)

| Configuration | Peak memory | Weights | Step time | Tokens/s |
|---|---|---|---|---|
| bf16 LoRA | 8.22 GB | 2.88 GB | 1.12 s | 1,365 |
| bf16 + gradient checkpointing | 4.85 GB | 2.88 GB | 1.58 s | 972 |
| NF4 | 6.41 GB | 1.06 GB | 1.22 s | 1,254 |
| NF4 + gradient checkpointing | 3.04 GB | 1.06 GB | 1.74 s | 882 |
| NF4 + GC + paged 8-bit AdamW | 2.54 GB | 1.06 GB | 1.74 s | 883 |

Each saving can be traced to one part of the budget.

**NF4 saves exactly the weights.** Going from bf16 to NF4 lowers the peak by 1.81 GB, and the weights shrink from 2.88 to 1.06 GB, also 1.81 GB. NF4 stores each weight in 4 bits, with one scale per block of 64 weights. Double quantization then quantizes those scales to 8 bits, so the overhead is about 0.13 bits per weight. bitsandbytes only quantizes the linear layers. The embedding table stays in bf16, and here it is about 0.43 GB of the 1.06 GB. The math is still done in bf16: each layer dequantizes its weights on the fly. That costs about 10% per step (1.12 → 1.22 s, and 1.58 → 1.74 s with checkpointing).

**Gradient checkpointing saves the activations.** It lowers the peak by 3.37 GB, both on the bf16 base (8.22 → 4.85) and on NF4 (6.41 → 3.04). Normally the forward pass keeps every intermediate tensor for the backward pass. With checkpointing it keeps only each layer's input, and recomputes the rest during the backward pass. That is roughly one extra forward pass, and steps were about 40% slower (1.12 → 1.58 s, 1.22 → 1.74 s). Checkpointing doesn't change the math. The 30-step loss was identical with and without it, and so were the full NF4 runs: same training loss at every step, same scores on every benchmark.

On the 1.5B at micro-batch 4, checkpointing saves almost twice as much as 4-bit weights. For a small model with short sequences, the activations are a bigger share of memory than the weights.

**Paged 8-bit AdamW saves optimizer state.** It saved 0.50 GB at no measurable speed cost. AdamW stores two moments per trainable parameter. PEFT keeps the adapter in fp32 by default, so that is 8 bytes per parameter, and the 8-bit version stores both moments in about 2 bytes. For 73.9M adapter parameters, that predicts a saving of about 0.41 GB, in the same range as the 0.50 GB measured. "Paged" means the state lives in CUDA unified memory, so it can move to CPU RAM under pressure instead of crashing with an out-of-memory error. With this much headroom it never had to.

Together, the three tricks take the 1.5B from 8.22 GB to 2.54 GB, a factor of 3.2, at the cost of 55% longer steps (1.12 → 1.74 s).

## The 7B ladder

On the 7B, each configuration ran in its own process for 20 steps. "Out of memory" means it crashed. The card has 15.63 GB usable.

![Memory ladder on Qwen2.5-7B-Instruct. bf16, bf16 with gradient checkpointing, int8 without checkpointing, and NF4 without checkpointing all run out of memory. NF4 with checkpointing fits at 8.55 GB and 5.9 s/step. Adding paged 8-bit AdamW gives 7.35 GB; micro-batch 1 gives 6.63 GB at 8.0 s/step; capping the length at 256 tokens changes nothing](/images/qlora/ladder-7b.png)

| Configuration | Fits? | Peak memory | Step time | Tokens/s |
|---|---|---|---|---|
| bf16 | out of memory | | | |
| bf16 + GC | out of memory | | | |
| int8, no GC | out of memory | | | |
| NF4, no GC | out of memory | | | |
| NF4 + GC | yes | 8.55 GB | 5.88 s | 262 |
| + paged 8-bit AdamW | yes | 7.35 GB | 5.93 s | 260 |
| + micro-batch 1 | yes | 6.63 GB | 8.01 s | 193 |
| + max length 256 | yes | 6.63 GB | 8.00 s | 193 |

**bf16 can't fit.** The 7.6B weights alone take 15.2 GB (decimal) on disk, which is about 14.2 GiB. That leaves almost nothing on the card for activations or the adapter, with or without checkpointing.

**NF4 needs checkpointing.** In NF4 the 7B weights take 5.17 GB. Like on the 1.5B, the embedding table and output layer stay in bf16. On the 7B they are separate matrices, about 2 GB together. Without checkpointing, NF4 crashed at about 15.1 GB. I only tried int8 without checkpointing, so I can't say whether int8 with checkpointing would have fit.

**The paged 8-bit optimizer saves more here.** It saved 1.20 GB. The 7B adapter has 161.5M trainable parameters, more than twice the 1.5B's, so the optimizer state is larger too.

**Micro-batch 1 trades speed for memory.** It keeps the effective batch at 16 by accumulating 16 micro-batches instead of 4. It saved another 0.73 GB, but steps took 35% longer.

**The length cap did nothing.** The longest training example is 217 tokens, so a 256-token cap never cuts anything. On a task with long examples, this would be the step that matters most.

The smallest setting is 6.63 GB. I didn't need it. The script picks the fastest NF4 configuration whose 20-step peak is below 13 GB, which left headroom for longer batches later in the epoch. That was NF4 + gradient checkpointing with plain AdamW.

## Does 4-bit training cost quality? (1.5B)

Before trusting a 7B result, I checked QLoRA where I have a baseline. I ran three seeds of QLoRA (NF4 + checkpointing) on the 1.5B and compared them with the five bf16 LoRA seeds. A seed changes the LoRA initialization and the order of the training data, and seed *s* here sees the same batches as bf16 seed *s*.

QLoRA was evaluated the way it was trained, on the NF4 base. For seed 0 I also loaded the bf16 base, attached the same adapter, and evaluated again.

![Three panels. SQL: three NF4 seeds (65.3, 65.7, 63.7) sit inside the five bf16 seeds' range; the NF4 adapter on the bf16 base scores 64.3. Tool calling: NF4 seeds score 13.0 to 16.3, below the bf16 range of 19.7 to 24.3; on the bf16 base the adapter scores 26.7. General average: NF4 seeds score 59.7 to 60.3, below the bf16 range of 63.6 to 65.2; on the bf16 base the adapter scores 64.05](/images/qlora/nf4-vs-bf16.png)

| Model | SQL | Tool | MMLU | ARC-C | HellaSwag | GSM8K | General |
|---|---|---|---|---|---|---|---|
| Base (bf16, no training) | 43.0 | 41.0 | 59.4 | 74.6 | 66.2 | 64.4 | 66.15 |
| bf16 LoRA, 5 seeds (mean) | 65.7 | 22.3 | 59.3 | 73.9 | 65.2 | 59.8 | 64.5 |
| QLoRA (NF4), 3 seeds (mean) | 64.9 | 14.9 | 56.6 | 68.7 | 63.4 | 51.5 | 60.0 |
| QLoRA seed 0, on NF4 base | 65.3 | 13.0 | 56.3 | 68.8 | 62.6 | 51.2 | 59.7 |
| QLoRA seed 0, on bf16 base | 64.3 | 26.7 | 59.0 | 74.0 | 64.8 | 58.4 | 64.05 |

**SQL: no difference.** All three QLoRA seeds (65.3, 65.7, 63.7) are inside the bf16 range of 63.7 to 68.0. The paired test against each bf16 seed excluded zero in 1 of 15 seed pairs.

**General and tool calling: clearly lower.** The three QLoRA general averages (59.7, 60.1, 60.3) are all 3.3 or more points below the lowest bf16 seed (63.6). That is about seven bf16 standard deviations below the bf16 mean, and the paired interval excluded zero for all 15 seed pairs. Every benchmark drops, GSM8K the most (51.5 against 59.8). Tool calling falls from 22.3 to 14.9.

**But it's the base, not the adapter.** On the bf16 base, the same seed-0 adapter scores 64.05 on general, inside the bf16 range. That is 4.3 points above the same adapter on NF4 (paired 95% interval [+2.5, +6.2]). Tool calling goes from 13.0 to 26.7: 46 items right only on bf16 against 5 right only on NF4 (McNemar p = 2e-9). SQL barely moves (65.3 vs 64.3, p = 0.55).

So the adapter learned SQL just as well on the 4-bit base, and it didn't damage general ability any more than bf16 LoRA did. The lower general score comes from running the model in NF4. I didn't evaluate the 1.5B NF4 base without an adapter, so I can't say how much of the 4.3 points is NF4 rounding of the base model and how much is the adapter fitting NF4-specific errors. The bf16 check is also a single seed. For a 1.5B model, NF4 is a noticeable hit, and you can avoid it by training in NF4 and serving on bf16.

## The 7B run

The full 7B run used NF4 + gradient checkpointing, micro-batch 4, plain AdamW, and the same data, schedule and hyperparameters as the 1.5B runs.

| | Value |
|---|---|
| Trainable parameters | 161.5M |
| Training time (125 steps) | 734 s (12.2 min) |
| Step time | 5.87 s |
| Throughput | 263 tokens/s |
| Peak memory, training | 8.55 GB |
| Peak memory, evaluation | 11.48 GB |

That is 3.4 times the 1.5B QLoRA training time (217 s), for a model about five times larger.

I compared the trained model with the 7B base, also in NF4, so both rows use the same quantized weights. I didn't evaluate tool calling on the 7B to save time, so there's no tool column.

| Model | SQL | MMLU | ARC-C | HellaSwag | GSM8K | General |
|---|---|---|---|---|---|---|
| 7B base (NF4) | 57.7 | 69.3 | 90.2 | 78.2 | 81.6 | 79.8 |
| 7B QLoRA | **71.7** | 69.9 | 90.2 | 77.8 | 84.8 | 80.7 |
| *1.5B bf16 LoRA, 5 seeds* | *65.7* | *59.3* | *73.9* | *65.2* | *59.8* | *64.5* |

**SQL: +14.0 points.** The paired 95% interval is [+9.0, +19.0]: 54 items were right only after training and 12 only before (McNemar p = 2e-7). The 7B also ends 5.9 points above the mean of the 1.5B seeds and beats the best 1.5B seed (68.0). On the same 300 items, the paired test against each 1.5B seed excluded zero for 4 of 5 seeds. The exception is seed 3: +3.7, interval [−0.3, +7.7]. This is one 7B seed.

**General: no measurable forgetting.** The change is +0.85 with a paired interval of [−0.6, +2.4]. MMLU, ARC-C and HellaSwag moved by less than one point. GSM8K went up 3.2 points (p = 0.31), which is well within the noise of a 250-question test. I read this as "no forgetting detected", not as an improvement.

The 1.5B lost about 1.6 points of general ability to SQL training in the error bars post. The 7B lost nothing I could detect. One run is not enough to say bigger models forget less. But the 7B started further above the task (57.7 on SQL before training, against 43.0 for the 1.5B), so it may have needed to change less.

## What I'd take away

- **On a 16 GB card, a 7B LoRA needs both 4-bit weights and gradient checkpointing.** Neither is enough alone. Together they leave about 7 GB of headroom at micro-batch 4.
- **Check what each trick actually saves on your workload.** On the 1.5B with short SQL examples, checkpointing saved more than NF4. The length cap saved nothing because no example was long enough.
- **Training in NF4 didn't hurt what the adapter learned.** On the 1.5B, SQL matched bf16 LoRA. Running the model in NF4 cost about 4 general points, and moving the adapter to the bf16 base recovered them.
- **The 7B QLoRA run is the best SQL model in this series so far (71.7), with no measured forgetting.** It is one seed.

## Limitations

- The 7B results are single runs: one QLoRA seed and one base evaluation. The 7B had no tool-calling evaluation.
- I evaluated the bf16 base with the NF4-trained adapter for seed 0 only. I didn't evaluate the 1.5B NF4 base without an adapter, so the 4.3-point serving gap can't be split further.
- The ladder ran 20 steps per configuration on the first 320 training examples. Later batches could be longer. The full 7B run peaked at the same 8.55 GB.
- The ladder skipped some combinations, including int8 with checkpointing.
- GSM8K has 250 items and is noisy. The [error bars post](/2026/06/14/error-bars-small-eval-sets/) found that two seeds of the same recipe disagree on 22% of its items.

**Next:** [LoRA rank and learning rate](/2026/07/26/lora-rank-and-learning-rate-sweep/) goes back to the 1.5B and sweeps rank from 1 to 256, learning rate, and attention-only against MLP-only adapters, all against the same five-seed band.

## References

- Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). QLoRA: Efficient Finetuning of Quantized LLMs. NeurIPS 2023. [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
- Dettmers, T., Lewis, M., Shleifer, S., & Zettlemoyer, L. (2022). 8-bit Optimizers via Block-wise Quantization. ICLR 2022. [arXiv:2110.02861](https://arxiv.org/abs/2110.02861)
- Chen, T., Xu, B., Zhang, C., & Guestrin, C. (2016). Training Deep Nets with Sublinear Memory Cost. [arXiv:1604.06174](https://arxiv.org/abs/1604.06174)
- Hu, E. J., et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
