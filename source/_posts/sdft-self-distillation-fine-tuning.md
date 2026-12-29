---
title: "Self-Distillation Fine-Tuning (SDFT): Why My Model Learned to Refuse Tool Calls"
date: 2026-03-08 12:00:00
mathjax: true
toc: true
tags:
  - machine-learning
  - llm
  - post-training
  - distillation
  - continual-learning
  - pytorch
categories:
  - Machine Learning
---

Before training, my 1.5B model got 41% of tool calls right. After one epoch of self-distillation fine-tuning (SDFT), it got 23% right and answered 44% of requests by saying that none of the available functions could help. I reran the same experiment with the teacher frozen, and accuracy went to 49.7%.

This post walks through SDFT, the PyTorch loop I wrote for it, how I tracked down the refusals, and what the method bought me on a second task, text-to-SQL, once I checked the numbers across several seeds.

<!-- more -->

## How self-distillation learns from an example

Supervised fine-tuning (SFT) trains on demonstrations $y^\*$ that the model would not have written itself. It learns the new task and usually gets a little worse at others. Shenfeld and colleagues showed in "RL's Razor" (2025) that on-policy RL forgets less than SFT, because it only reinforces outputs the model already produces. SDFT (Shenfeld et al., 2026) tries to get that on-policy behavior from demonstrations, without a reward function.

The same model plays two roles:

1. **Student:** the model with the normal prompt $x$. It samples a response $\hat{y} \sim \pi_\theta(\cdot \mid x)$.
2. **Teacher:** the model with the demonstration added to its prompt:

   > This is an example for a response to the question: *{demonstration}*
   > Now answer with a response of your own:

The student's own sample is then scored token by token under both prompts, and the student is trained to match the teacher's next-token distribution:

<div>
$$\mathcal{L}(\theta) = \frac{1}{\sum_i |\hat{y}_i|} \sum_i \sum_t \mathrm{KL}\Big(\pi_{\text{teacher}}(\cdot \mid x_i, y_i^*, \hat{y}_{i,<t}) \,\Big\Vert\, \pi_\theta(\cdot \mid x_i, \hat{y}_{i,<t})\Big)$$
</div>

The sum runs over the responses, and the loss is a per-token average. (My code averages over the tokens of each micro-batch of four responses, then over the micro-batches.) The samples $\hat{y}$ are fixed once drawn; gradients flow only through the student's logits. The paper derives the objective with reverse KL but reports that forward KL, used here, works better in practice.

With Qwen2.5-7B the paper finds SDFT learns new tasks about as well as SFT while keeping prior abilities much better. It also names a limit: the teacher is only useful if the model can learn from an example in its prompt. At 3B SDFT already fell behind SFT, and the authors write that "smaller models with weak ICL fail to provide meaningful teacher signals." I wanted to see what happens at 1.5B.

## The training loop

The setup matches the [model merging post](/2026/03/08/model-merging-after-post-training/): Qwen2.5-1.5B-Instruct, a rank-64 LoRA adapter, 2,000 training examples, one epoch. The two tasks are tool calling on ToolACE (emit calls like `[get_weather(city="Seattle")]`) and text-to-SQL on sql-create-context. Each has 300 held-out test examples. Tool calls are scored by parsing the calls and requiring an exact match of names and arguments. SQL is scored by exact match after normalizing whitespace, quotes and code fences. "General" is the mean of MMLU, ARC-Challenge, HellaSwag and GSM8K, my measure of forgetting.

One training step:

```python
# 1. on-policy rollouts from the current student (no demonstration in the prompt)
rows = generate(student, tok, [prompt_text(tok, ex) for ex in batch],
                max_new_tokens=192, sample=True, temperature=1.0)
responses = [trim(r, tok) for r in rows]

# 2. score the student's tokens under both prompts.
# Only response positions get logits: the full 151k-vocab logits don't fit in 16 GB.
s_prompts = [prompt_text(tok, ex) for ex in batch]
t_prompts = [prompt_text(tok, ex, demo=ex["target"]) for ex in batch]
with torch.no_grad():
    t_logits = response_logits(teacher, t_prompts, responses)
s_logits = response_logits(student, s_prompts, responses)

# 3. forward KL(teacher || student) over the full vocabulary, per response token
lt, ls = F.log_softmax(t_logits, -1), F.log_softmax(s_logits, -1)
loss = ((lt.exp() * (lt - ls)).sum(-1) * mask).sum() / mask.sum()
loss.backward(); opt.step(); opt.zero_grad()

# 4. the teacher's LoRA weights trail the student's as an EMA
with torch.no_grad():
    for n, p in student_lora.items():
        teacher_lora[n].lerp_(p, ema)   # teacher += ema * (student - teacher)
```

The teacher is a second copy of the model and is never trained directly. With `ema = 0.02`, its LoRA weights follow the student slowly. The only thing that makes it better than the student is the demonstration in its prompt. Keep the `ema` line in mind: it is the line I changed later. Here `ema` is the student's share in each update. Some libraries call the complementary number (0.98) the EMA decay, and setting *that* to zero would copy the student every step.

Each step generates rollouts and runs two forward passes, so SDFT is slower than SFT. On SQL it took 623 s against 192 s (3.2×). On tool calling, with longer prompts, 53 minutes against 25 (2.2× from the unrounded timings). This differs from the paper in three ways: LoRA instead of full fine-tuning, 1.5B instead of 7B, and a single epoch on 2,000 examples.

## What went wrong on ToolACE?

| Model | Tool | SQL | General |
|---|---|---|---|
| Base | 41.0 | 43.0 | 66.1 |
| SFT on tool calling | **55.7** | 46.3 | 64.8 |
| SDFT on tool calling | 23.0 | 43.7 | 65.1 |

SDFT made tool calling worse than the untrained model. The outputs showed why. On a request the base model handles correctly, the SDFT model answers:

> None of the provided functions can be used to gather recent TrackMania royal matches, TOTD tracks, or retrieve the logo of a team or league season information based on the given requirements.

ToolACE's system prompt tells the model to "point it out" if no function fits the request. SDFT taught the model to take that exit far too often.

My first guess was the paper's warning: maybe a 1.5B model can't use the demonstration at all. That is easy to test. The untrained model with the demonstration in its prompt is exactly the teacher at step 0. I counted a response as a refusal if it starts with "None of" or has "cannot" or "can't" in its first 80 characters.

| Model | Tool accuracy | Refusal rate |
|---|---|---|
| Base | 40.7 | 6% |
| Base + demonstration (the initial teacher) | **66.7** | 9% |
| SDFT student | 23.0 | 44% |
| SDFT student + demonstration | 9.0 | **75%** |

(The base score here comes from a separate greedy run and differs from the 41.0 above by one example out of 300.)

The initial teacher was good. Seeing the answer lifted accuracy from 41% to 67%, so in-context learning at 1.5B was strong enough. On SQL it was similar: 70% with the demonstration against 43% without.

The surprise is the last row. After training, the student refuses 44% of the time on its own and 75% of the time when it is shown the correct answer. I didn't save the EMA teacher, so I can't evaluate it directly. But the EMA teacher is built from the student's weights, and the same weights that produced this row refuse more when given the demonstration.

My hypothesis is a feedback loop. Even at step 0 the demonstration slightly raised refusals (6% to 9%), perhaps because a refusal is one way to give "a response of your own". When the student samples a refusal, the teacher, given the start of that refusal, may assign high probability to the rest, and the student is trained to agree. Because the teacher tracks the student, refusal-prone students make refusal-prone teachers. Nothing in the objective ties the targets to what the demonstration actually says.

## Freezing the teacher

If the loop is the problem, a teacher that doesn't follow the student should not collapse. So I set `ema = 0` and changed nothing else. The teacher stays the base model with the demonstration in its prompt for the whole run:

```python
ema = 0.0   # teacher_lora never moves: the teacher is the base model + demonstration
```

| Model | Tool | SQL | General | Refusal rate |
|---|---|---|---|---|
| Base | 41.0 | 43.0 | 66.1 | 6% |
| SFT on tool calling | **55.7** | 46.3 | 64.8 | n/a |
| SDFT, EMA teacher | 23.0 | 43.7 | 65.1 | 44% |
| SDFT, fixed teacher | 49.7 | 44.7 | **65.8** | **4%** |

![Refusal rate on tool calling: base 6%, base with the demonstration (the initial teacher) 9%, SDFT student 44%, SDFT student with the demonstration 75%, SDFT with a fixed teacher 4%](/images/sdft/refusals.png)

With the teacher fixed there is no collapse. Tool accuracy improves by 8.7 points over the base model and refusals fall below the base rate. In the [error-bars follow-up](/2026/06/14/error-bars-small-eval-sets/), the 26.7-point gap between fixed and EMA teachers flipped 82 test items to correct and 2 the other way, far larger than any seed spread I measured. Both are single runs, though.

This shows that letting the teacher follow the student caused the collapse in this setup. It doesn't prove the exact mechanism above, and the same 1.5B model working with a frozen teacher doesn't rule out model size as a factor. SQL didn't collapse with the EMA teacher. One possible reason is that the SQL prompt offers no "point it out" exit, but I didn't test that.

> **Update (2026-06-14):** the fixed teacher's general-average edge over SFT (65.8 vs. 64.8) is within noise. See [E1](/2026/06/14/error-bars-small-eval-sets/).

## Did SDFT forget less on SQL?

On SQL, the method did roughly what the paper describes, at a smaller scale:

| Model | SQL | Tool (off-task) | General |
|---|---|---|---|
| Base | 43.0 | 41.0 | 66.1 |
| SFT on SQL | **65.7** | 19.7 | 63.6 |
| SDFT on SQL | 52.3 | **30.3** | 65.4 |

SDFT gained 9.3 SQL points against SFT's 22.7. At 7B the paper has SDFT learning about as much as SFT. Here it learned less than half as much. In return it kept more of the tool-calling skill that neither run trained.

> **Update (2026-06-14):** I first reported that SDFT also forgot much less on the general benchmarks. In [E1](/2026/06/14/error-bars-small-eval-sets/) I trained five SFT seeds and three SDFT seeds. Two findings held in all 15 seed pairs: on average SDFT learned 11.1 fewer SQL points and kept 11.3 more tool points. The general-average gap shrank to +0.7 points, with a 95% interval of [−0.7, +2.1], and the GSM8K gap was also within noise. The seed-0 SFT run in the table was the most forgetful of the five.

So the forgetting result that survives is narrow: after SQL training, SDFT holds on to tool calling, which neither run trained, much better than SFT. On MMLU, ARC, HellaSwag and GSM8K, I can't tell the two apart with these test sets.

## Is it worth the extra training time?

The [merging post](/2026/03/08/model-merging-after-post-training/) has a cheap alternative: take the SFT adapter and scale it back toward the base model (WiSE-FT).

| Model | SQL | General | Training wall-clock |
|---|---|---|---|
| SFT | 65.7 | 63.6 | 1× |
| SFT + WiSE-FT, α=0.25 | **58.0** | **66.2** | 1× (plus a weight scaling) |
| SDFT | 52.3 | 65.4 | 3.2× |

At α=0.25, a quarter-strength SFT adapter, WiSE-FT scores higher than SDFT on SQL and on the general average, for a third of the training time. The general-average gap is small and single-seed, so the SQL gap is the part I'd trust. On tool calling the fixed-teacher SDFT run and WiSE-FT on SFT landed close to each other. I'd try WiSE-FT before spending two to three times the compute on distillation.

None of this refutes the paper. Its case is strongest at 7B and in sequential multi-task continual learning, which I didn't test. Among the SDFT runs, only SQL has multiple seeds. Both SDFT tool runs are single runs.

## What I'd do differently

If I ran SDFT again, I'd keep a small set of tool requests aside and evaluate the teacher, with the demonstration in its prompt, every few steps. Here the model with the demonstration went from 67% accuracy before training to 9% after, the clearest sign of what went wrong, and a check during training would have caught it. The KL loss gave no hint. A teacher that starts refusing valid requests hands the student a bad target, however well the loss is behaving.

Freezing the teacher also raised a question. If the student still writes its own training samples, how much does it matter who grades them? In the [next post](/2026/05/17/opd-vs-sdft-vs-sft/), I replace the demonstration-conditioned teacher with a model trained by ordinary SFT and measure what the student learns and forgets.

## References

1. Shenfeld, I., et al. "Self-Distillation Enables Continual Learning." 2026. [arXiv:2601.19897](https://arxiv.org/abs/2601.19897)
2. Shenfeld, I., Pari, J., and Agrawal, P. "RL's Razor: Why Online Reinforcement Learning Forgets Less." 2025. [arXiv:2509.04259](https://arxiv.org/abs/2509.04259)
3. Wortsman, M., et al. "Robust fine-tuning of zero-shot models." CVPR 2022. [arXiv:2109.01903](https://arxiv.org/abs/2109.01903)
4. Agarwal, R., et al. "On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes." ICLR 2024. [arXiv:2306.13649](https://arxiv.org/abs/2306.13649)
5. Liu, W., et al. "ToolACE: Winning the Points of LLM Function Calling." 2024. [arXiv:2409.00309](https://arxiv.org/abs/2409.00309)
