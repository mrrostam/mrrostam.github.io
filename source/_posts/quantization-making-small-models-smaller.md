---
title: "How LLM Quantization Actually Works: Why 4-Bit Takes More Than 4 Bits"
date: 2026-01-05
updated: 2026-01-22
mathjax: true
toc: true
tags:
  - machine-learning
  - llm
  - quantization
  - inference
categories:
  - Machine Learning
---

A 7-billion-parameter model at four bits per weight should take 3.5 GB. So why is the Q4_K_M download over 4 GB?

I've spent time inside [picoLLM](https://picovoice.ai/platform/picollm/)'s inference engine at work, digging into how it compresses models for on-device use. And every time a new local model drops, I still end up staring at a list of [GGUF](https://github.com/ggerganov/ggml/blob/master/docs/gguf.md) files on [Ollama](https://ollama.com/) or [llama.cpp](https://github.com/ggerganov/llama.cpp), trying to pick between Q4_K_M, Q5_K_S and Q8_0. This post is what I wish I'd known when I started: where the bits go, and what you're trading when you pick one.

<!-- more -->

<!-- toc -->

## What four bits buys you

Model weights are usually stored as 16-bit floats. Quantization stores them with fewer bits by mapping each weight to one of a small set of levels. With 4 bits there are $2^4 = 16$ levels.

![Memory footprint of a 7B parameter model at different precisions](/images/quantization/size-comparison.png)

These are raw weight sizes. A running model also needs memory for activations and the KV cache, and quantized files store some extra metadata, which is where the rest of this post goes.

The simplest scheme takes a group of weights, finds its minimum $m$ and maximum, and spreads the 16 levels evenly between them:

<div>
$$
s = \frac{\max(x) - m}{2^b - 1}, \qquad q = \text{round}\left(\frac{x - m}{s}\right), \qquad \hat{x} = s \cdot q + m
$$
</div>

$q$ is the stored integer, $s$ is the scale, and $\hat{x}$ is what you get back when you dequantize. The difference $x - \hat{x}$ is the rounding error. To dequantize, you need $s$ and $m$ as well as the integers, so they have to be stored somewhere. That's the first hint about where the extra bits come from.

This version, with a minimum, is called asymmetric. The symmetric version drops $m$ and maps $[-\alpha, \alpha]$ onto the levels, which is a bit cheaper to compute and works well when the weights are centered on zero, as LLM weights roughly are. If the group is skewed, symmetric wastes some levels on values that never occur.

## Try quantizing eight numbers

Take eight weights, seven of them small and one outlier:

```
x = [0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 15]
```

Quantize all eight together at 4 bits. The range is 0 to 15, so $s = 15/15 = 1$, and each value rounds to the nearest integer:

```
q     = [0, 0, 0, 1, 1, 1, 1, 15]
x_hat = [0, 0, 0, 1, 1, 1, 1, 15]
```

The outlier is reconstructed perfectly. The seven ordinary values collapse onto just two levels, 0 and 1, with an average error of 0.2 on values that are themselves only around 0.6. The outlier spent the whole range.

Now split them into two groups of four, each with its own scale and minimum. The first group, `[0, 0.2, 0.4, 0.6]`, gets $s = 0.6/15 = 0.04$, and every value lands exactly on a level: zero error. The second group still contains the outlier, so 0.8, 1.0 and 1.2 all collapse to 0.8. The outlier still hurts, but only its own group.

That's the whole idea behind group-wise quantization. Smaller groups mean less damage from any one extreme value, at the cost of storing more scales. In the extreme of my example, an fp16 scale and minimum for every four 4-bit weights would add 8 bits per weight, tripling the size. Real formats use groups of 32 to 128. With one fp16 scale per 32 weights, the overhead is $16/32 = 0.5$ bits per weight. So "4-bit" becomes 4.5.

The grouping options you'll see are per-tensor (one scale for the whole matrix, coarse), per-channel (one per output row, standard for INT8), and per-group (one per $g$ consecutive weights, the usual choice for 4-bit, e.g. $g = 128$ in GPTQ and AWQ).

## How GPTQ and AWQ reduce the damage

Rounding each weight to its nearest level independently is called round-to-nearest. It's what my example did, and it's not the best you can do, because what matters is the layer's output, not each individual weight.

[GPTQ (Frantar et al., 2022)](https://arxiv.org/abs/2210.17323) quantizes a layer's weights a column at a time. After rounding a column, it adjusts the columns it hasn't rounded yet to compensate for the error just introduced, using second-order information estimated from a small calibration set (typically 128 samples). Errors get absorbed instead of piling up.

[AWQ (Lin et al., 2023)](https://arxiv.org/abs/2306.00978) starts from the observation that a small fraction of weights, about 1%, matter much more than the rest, and you can find them by looking at which input channels have large activations. Instead of keeping those weights in higher precision, it scales those channels up before quantizing (and scales the inputs down by the same amount, so the math is unchanged). The important weights then use more of the available levels. The scaling factor is chosen by a search that compares the block's output before and after quantization on calibration data.

Both quantize weights only and are post-training methods: you take a finished model and convert it once. Activations are harder because they contain outlier channels, a few hidden dimensions with values 10-100x larger than the rest, which is my eight-number example at scale. [LLM.int8()](https://arxiv.org/abs/2208.07339) handles them by keeping the outlier dimensions (about 0.1% of channels) in fp16 and running the rest in INT8. [SmoothQuant](https://arxiv.org/abs/2211.10438) instead moves the difficulty from activations into weights with a per-channel rescaling, so both can be INT8. That matters for server throughput on INT8 hardware. For running a model on a laptop, weight-only quantization is what you'll meet.

## Why Q4_K_M takes more than four bits

GGUF is a file format, not a quantization algorithm. It's the format llama.cpp and Ollama load, and it can hold tensors in many quantization types, including plain fp16. The type names follow a pattern:

![How to read GGUF quantization type names](/images/quantization/gguf-naming.png)

The number is the base bit-width. The legacy `_0` types (Q4_0, Q8_0) are a symmetric version of the group scheme above, with no minimum: blocks of 32 weights sharing one fp16 scale. That's 4.5 and 8.5 bits per weight.

The K-quants use a two-level structure. For Q4_K and Q5_K, weights are grouped into super-blocks of 256, split into sub-blocks of 32. Each sub-block gets its own scale and minimum, stored in 6 bits, and the super-block stores two fp16 numbers that scale those. For Q4_K that works out to 4.5 bits per weight: the same overhead as Q4_0, but with a minimum per sub-block, so asymmetric groups are captured more tightly. (Q6_K is laid out differently, with smaller symmetric sub-blocks.)

The `_S`, `_M` and `_L` suffixes are presets for how the whole file is put together, not properties of a block. A Q4_K_M file isn't all Q4_K. llama.cpp's quantizer stores some tensors it considers sensitive at a higher type: part of the attention value projections and feed-forward down projections typically get Q6_K, as does the output layer. That mix brings the average up to about 4.8 bits per weight. `_S` promotes fewer tensors, `_L` more. The exact allocation depends on the architecture and llama.cpp version.

So the 3.5 GB on paper becomes something like 4.2 GB: half a bit per weight for scales, and another few tenths for the tensors that got upgraded. Here are the averages and what they imply for the raw weights of exactly 7B parameters:

| Type | Avg bits/weight | Raw weights at 7B params |
|------|----------------|---------------|
| Q8_0 | 8.5 | 7.4 GB |
| Q6_K | 6.6 | 5.8 GB |
| Q5_K_M | 5.7 | 5.0 GB |
| Q4_K_M | 4.8 | 4.2 GB |
| Q4_0 | 4.5 | 3.9 GB |
| Q3_K_M | 3.9 | 3.4 GB |
| Q2_K | 3.4 | 3.0 GB |

Real files differ a bit, since models sold as "7B" rarely have exactly 7 billion parameters, and embeddings and the output layer get their own types. But the arithmetic explains the gap from the title.

## Which file should you download?

For a new local model, Q4_K_M is a sensible place to start. It's the usual default for a reason: most of the memory saving of 4 bits, with the sensitive tensors protected. If you have memory to spare, try Q5_K_M or Q6_K on the same prompts and see whether the difference shows up on what you care about. Below 4 bits, Q3_K_M and Q2_K get small enough to fit bigger models into less memory, and that's where I'd expect quality to start dropping noticeably.

The only reliable way to judge quality loss is to test on your own task. Perplexity numbers and generic benchmarks tell you something, but a model that answers in JSON, say, may lose formatting reliability before it loses perplexity. Keep a small set of prompts with known-good answers and run them against each quant you're considering.

Remember too that file size isn't memory use. The KV cache grows with context length and can be a large fraction of the total for long contexts. llama.cpp can also split a model between GPU and CPU, so a file slightly too big for your VRAM can still run, just slower.

## Quantizing your own model

All of this is about picking someone else's file. It gets more interesting when the model is one you fine-tuned yourself. In [the next post](/2026/01/20/quantizing-your-own-model/), I take the TinyLlama checkpoint from [the merging post](/2025/11/26/merging-lora-serving-locally/), convert it to GGUF with llama.cpp, and measure the size of each quantization level, and the speed of FP16 against Q4_K_M, on my MacBook.

## References

1. Frantar, E., et al. "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers." ICLR 2023. [arXiv:2210.17323](https://arxiv.org/abs/2210.17323)
2. Lin, J., et al. "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration." MLSys 2024. [arXiv:2306.00978](https://arxiv.org/abs/2306.00978)
3. Dettmers, T., et al. "LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale." NeurIPS 2022. [arXiv:2208.07339](https://arxiv.org/abs/2208.07339)
4. Xiao, G., et al. "SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models." ICML 2023. [arXiv:2211.10438](https://arxiv.org/abs/2211.10438)
5. llama.cpp [block definitions](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h) and [quantization type selection](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-quant.cpp), for the details of K-quants.
