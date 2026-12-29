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

I loaded Qwen2.5-7B-Instruct in 4-bit on my laptop's 16 GB RTX 3080 and still ran out of memory during fine-tuning. Turning on gradient checkpointing brought the training peak down to 8.55 GiB. About twelve minutes later, the model's SQL accuracy had gone from 57.7% to 71.7%, with no measurable change on four general benchmarks.

Every experiment in this series so far used Qwen2.5-1.5B, because that is what fits comfortably with plain LoRA. This post moves to the 7B with [QLoRA](https://arxiv.org/abs/2305.14314): a frozen base stored in 4-bit NF4, with a LoRA adapter trained on top. It covers where the memory goes, the ladder of configurations I tried on the 7B, the full run, and a check on the 1.5B of what a 4-bit base costs in accuracy.

<!-- more -->

## The recipe

The task and evaluation are the ones from the [error bars post](/2026/06/14/error-bars-small-eval-sets/): one epoch over 2,000 text-to-SQL examples (125 steps at batch 16, micro-batch 4), LoRA rank 64 with alpha 64 on all linear layers, learning rate 1e-4 with 10 warmup steps and cosine decay. SQL is scored by exact match after normalizing whitespace, quotes and code fences, on 300 test items. "General" is the mean of MMLU, ARC-Challenge, HellaSwag and GSM8K. On the 1.5B I also score tool calling, which is never trained here, so it measures forgetting of a skill the base model had.

The model loading is a few lines with bitsandbytes and PEFT:

```python
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-7B-Instruct", dtype=torch.bfloat16,
                                             quantization_config=bnb, device_map="cuda")
model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=64, lora_alpha=64, lora_dropout=0.0,
                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                         "gate_proj", "up_proj", "down_proj"]))
model.gradient_checkpointing_enable()
model.enable_input_require_grads()   # checkpointing needs inputs that require grad; the embeddings are frozen
```

One pitfall: I skipped PEFT's `prepare_model_for_kbit_training`. It upcasts the embeddings and output layer to fp32, about 2 GB extra on the 7B, and turns checkpointing on unconditionally. I wanted both under my control. PEFT keeps the adapter weights themselves in fp32; the frozen base computes in bf16.

Memory below is `torch.cuda.max_memory_allocated()` converted to GiB (the figures label it GB). That is the peak of PyTorch's allocated tensors, not total GPU usage. No other process was on the GPU, so step times are comparable. The scripts are `lab/peft_train.py` and `lab/qlora.py`.

## Why 4-bit weights still ran out of memory

Training memory has four parts: the frozen weights (2 bytes per parameter in bf16), the activations saved for the backward pass, the adapter weights and gradients, and the AdamW optimizer state (two moments per trainable parameter). NF4 only shrinks the first. Gradient checkpointing shrinks the second. A paged 8-bit optimizer shrinks the fourth.

I measured each trick on the 1.5B, 30 steps per configuration:

![Peak memory on Qwen2.5-1.5B. bf16 LoRA 8.22 GB at 1.12 s/step; with gradient checkpointing 4.85 GB at 1.58 s/step; NF4 6.41 GB at 1.22 s/step; NF4 with checkpointing 3.04 GB at 1.74 s/step; adding paged 8-bit AdamW 2.54 GB at 1.74 s/step. The frozen weights are 2.88 GB in bf16 and 1.06 GB in NF4](/images/qlora/memory-1.5b.png)

Switching to NF4 freed 1.81 GiB, almost exactly the shrinkage of the weights (2.88 to 1.06 GiB). bitsandbytes only quantizes the linear layers. The embedding table stays in bf16, and it is about 0.43 GiB of the 1.06. The math still runs in bf16: each layer dequantizes its weights on the fly, which made steps about 10% slower (1.12 to 1.22 s).

Recomputing activations freed another 3.37 GiB, both on the bf16 base (8.22 to 4.85) and on NF4 (6.41 to 3.04). Without checkpointing, autograd keeps every tensor the backward pass needs. With it, only each layer's input is kept and the rest is recomputed during the backward pass. That costs roughly one extra forward pass, and steps were about 40% slower. It doesn't change the math: the full NF4 runs with and without it had the same training loss at every step and the same scores.

So on these short SQL examples, checkpointing saved nearly twice as much memory as quantization. For a small model at micro-batch 4, activations are a bigger share of memory than the weights. The paged 8-bit optimizer saved another 0.50 GiB at no measurable speed cost.

## Getting Qwen2.5-7B onto a 16 GB GPU

On the 7B, each configuration ran in its own process for 20 steps on the first 320 training examples. The card has 15.63 GiB usable.

![Memory ladder on Qwen2.5-7B-Instruct. bf16, bf16 with gradient checkpointing, int8 without checkpointing, and NF4 without checkpointing all run out of memory. NF4 with checkpointing fits at 8.55 GB and 5.9 s/step. Adding paged 8-bit AdamW gives 7.35 GB; micro-batch 1 gives 6.63 GB at 8.0 s/step; capping the length at 256 tokens changes nothing](/images/qlora/ladder-7b.png)

bf16 can't fit. The 7.6B weights alone take 15.2 GB (decimal) on disk, about 14.2 GiB, which leaves almost nothing for activations or the adapter, with or without checkpointing. In NF4 the weights take 5.17 GiB. As on the 1.5B, the embedding table and output layer stay in bf16; on the 7B they are separate matrices, about 2 GiB together. Without checkpointing, NF4 crashed at about 15.1 GiB. NF4 plus checkpointing was the first configuration I tried that fit, at 8.55 GiB and 5.88 s per step. I only tried int8 without checkpointing, so I can't say whether int8 with checkpointing would have fit.

Below that there are more trade-offs. The paged 8-bit optimizer saved 1.20 GiB, more than on the 1.5B because the 7B adapter has 161.5M trainable parameters against 73.9M. Micro-batch 1 (accumulating 16 micro-batches instead of 4) saved about 0.7 GiB more but made steps 35% slower. A 256-token length cap saved nothing, because the longest training example is 217 tokens. On a task with long examples, the length cap and checkpointing would matter far more.

I kept micro-batch 4 and plain AdamW. It fit comfortably and ran fastest. My script picks the fastest NF4 configuration whose 20-step peak stays under 13 GiB, leaving room in case later batches are longer.

## 12 minutes of training, 14 points of SQL accuracy

The full 7B run took 734 s (12.2 minutes) for 125 steps, at 5.87 s per step and 263 tokens/s. Training peaked at 8.55 GiB, the same as in the ladder. Evaluation peaked higher, at 11.48 GiB, which matters if you're sizing a GPU.

I compared the trained model with the 7B base, also in NF4, so both rows use the same quantized weights. I didn't evaluate tool calling on the 7B.

| Model | SQL | MMLU | ARC-C | HellaSwag | GSM8K | General |
|---|---|---|---|---|---|---|
| 7B base (NF4) | 57.7 | 69.3 | 90.2 | 78.2 | 81.6 | 79.8 |
| 7B QLoRA | **71.7** | 69.9 | 90.2 | 77.8 | 84.8 | 80.7 |
| *1.5B bf16 LoRA, 5 seeds* | *65.7* | *59.3* | *73.9* | *65.2* | *59.8* | *64.5* |

SQL went up 14.0 points, with a paired 95% interval of [+9.0, +19.0]: 54 items were right only after training and 12 only before (McNemar p = 2e-7). The 7B ends about six points above the mean of the five 1.5B LoRA seeds and above the best of them (68.0).

The general average changed by +0.85 points (from unrounded scores), with a paired interval of [−0.6, +2.4]. The interval includes zero, so I can't tell whether general accuracy changed. MMLU, ARC-C and HellaSwag moved by less than a point. GSM8K went up 3.2 points (p = 0.31), well within the noise of a 250-question test. All of this is one 7B seed.

## How much accuracy does NF4 cost?

The 7B has no bf16 baseline, but the 1.5B does: five ordinary LoRA seeds from the error bars post. I ran three QLoRA seeds on the 1.5B, each seeing the same batches as the matching bf16 seed, and evaluated them on the NF4 base they were trained on. For seed 0, I also attached the same adapter to the bf16 base and evaluated again.

![Three panels. SQL: three NF4 seeds (65.3, 65.7, 63.7) sit inside the five bf16 seeds' range; the NF4 adapter on the bf16 base scores 64.3. Tool calling: NF4 seeds score 13.0 to 16.3, below the bf16 range of 19.7 to 24.3; on the bf16 base the adapter scores 26.7. General average: NF4 seeds score 59.7 to 60.3, below the bf16 range of 63.6 to 65.2; on the bf16 base the adapter scores 64.05](/images/qlora/nf4-vs-bf16.png)

On SQL the QLoRA seeds averaged 64.9 against 65.7 for bf16 LoRA, and all three sit inside the bf16 range. That is similar accuracy across these runs, not a proof of equivalence.

The general average and tool calling are clearly lower. The QLoRA seeds average 60.0 on general against 64.5, every one at least 3.3 points below the lowest bf16 seed. GSM8K drops the most, from 59.8 to 51.5. Tool calling falls from 22.3 to 14.9.

Then I swapped the base back to bf16. The same seed-0 adapter scored 64.05 on general, inside the bf16 range and 4.3 points above itself on NF4 (paired 95% interval [+2.5, +6.2]). Tool calling went from 13.0 to 26.7: 46 items right only on bf16 against 5 right only on NF4 (McNemar p = 2e-9). SQL barely moved (65.3 vs. 64.3, p = 0.55).

So for this checkpoint, the precision of the base at evaluation time explains most of the general-ability gap. I didn't evaluate the 1.5B NF4 base without an adapter, so I can't split the 4.3 points into NF4 rounding of the base model versus the adapter fitting NF4-specific errors. The swap is also one seed on one model size. For a 1.5B model, though, the practical option is clear: train in NF4 and serve the adapter on the bf16 base.

## What I'd run on this laptop

For another run on short examples like these, I'd start with NF4, gradient checkpointing, micro-batch 4 and plain AdamW. On the 7B that left plenty of room, and cutting the micro-batch further saved about 0.7 GiB but slowed training down. With longer sequences I'd add the paged 8-bit optimizer and a smaller micro-batch before anything else. And I'd evaluate the final adapter on a bf16 base too, because on the 1.5B (one seed) that recovered four general points.

One setting I still hadn't questioned is the LoRA rank. I've used rank 64 throughout the series, which means 161.5 million adapter parameters on the 7B. How many of those did I actually need? In the [next post](/2026/07/26/lora-rank-and-learning-rate-sweep/), I go back to the 1.5B and sweep rank from 1 to 256, the learning rate, and attention-only against MLP-only adapters, all against the same five-seed band.

## References

- Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). QLoRA: Efficient Finetuning of Quantized LLMs. NeurIPS 2023. [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
- Dettmers, T., Lewis, M., Shleifer, S., & Zettlemoyer, L. (2022). 8-bit Optimizers via Block-wise Quantization. ICLR 2022. [arXiv:2110.02861](https://arxiv.org/abs/2110.02861)
- Chen, T., Xu, B., Zhang, C., & Guestrin, C. (2016). Training Deep Nets with Sublinear Memory Cost. [arXiv:1604.06174](https://arxiv.org/abs/1604.06174)
- Hu, E. J., et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
