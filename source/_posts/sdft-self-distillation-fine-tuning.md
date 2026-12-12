---
title: "Self-Distillation Fine-Tuning (SDFT): Learning Without Forgetting, and Where It Breaks"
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

Supervised fine-tuning teaches a model a new task and, in the process, makes it a little worse at everything else. Shenfeld et al. (2026) propose a simple fix called **self-distillation fine-tuning (SDFT)**. Don't train the model on the demonstrations directly. Instead, show the demonstration to the model *in its prompt*, and use that demonstration-aware version of the model as a teacher for itself.

I implemented SDFT from scratch in PyTorch and ran it against SFT on two tasks. On one it behaved as advertised. On the other it collapsed into refusing to answer. Tracking down why, and fixing it with a one-line change, taught me more than the success did.

<!-- more -->

## The idea

SFT minimizes cross-entropy on demonstrations $y^\*$, which are *off-policy*: text the model would not have written itself. Every token the model finds surprising produces a large gradient, and those gradients drag the weights far from where they started. That distance is a good predictor of forgetting. Shenfeld and colleagues' earlier work, "RL's Razor" (2025), showed that on-policy RL forgets less than SFT because it only reinforces outputs the model already produces.

SDFT gets on-policy learning from demonstrations, without a reward function:

1. **Student:** the model with the normal prompt $x$. It samples a response $\hat{y} \sim \pi_\theta(\cdot \mid x)$.
2. **Teacher:** the same model, but with the demonstration in its prompt:

   > This is an example for a response to the question: *{demonstration}*
   > Now answer with a response of your own:

3. **Loss:** at every token of the student's *own* sample, match the teacher's next-token distribution:

<div>
$$\mathcal{L}(\theta) = \mathbb{E}_{\hat{y} \sim \pi_\theta(\cdot|x)} \sum_t \mathrm{KL}\Big(\pi_{\text{teacher}}(\cdot \mid x, y^*, \hat{y}_{<t}) \,\Big\|\, \pi_\theta(\cdot \mid x, \hat{y}_{<t})\Big)$$
</div>

The teacher only nudges the student toward what the model itself would say *if it had seen a good answer*. That target is much closer to the student's current behavior than the raw demonstration is, so the updates are smaller and, in theory, the forgetting is smaller too.

The paper reports that with Qwen2.5-7B, SDFT learns new tasks about as well as SFT while keeping prior abilities much better. It also flags a limit: the method depends on the model learning from an example in its prompt (in-context learning). At 3B parameters, SDFT already fell behind SFT, and the authors note that "smaller models with weak ICL fail to provide meaningful teacher signals." I ran it at 1.5B, so this limit applies directly to my setup.

## Implementation

The setup matches the [model merging post](/2026/03/08/model-merging-after-post-training/): Qwen2.5-1.5B-Instruct, LoRA rank 64, 2,000 training examples, one epoch, and the same evaluation suite. The two tasks:

- **Tool calling (ToolACE):** emit calls like `[get_weather(city="Seattle")]`.
- **Text-to-SQL (sql-create-context).**

Forgetting is measured on MMLU, ARC-Challenge, HellaSwag, and GSM8K.

The core training step:

```python
# 1. on-policy rollouts from the current student (no demonstration in the prompt)
rows = generate(student, tok, [prompt_text(tok, ex) for ex in batch],
                max_new_tokens=192, sample=True, temperature=1.0)
responses = [trim(r, tok) for r in rows]

# 2. score the student's tokens under both prompts
s_prompts = [prompt_text(tok, ex) for ex in batch]
t_prompts = [prompt_text(tok, ex, demo=ex["target"]) for ex in batch]
with torch.no_grad():
    t_logits = response_logits(teacher, t_prompts, responses)
s_logits = response_logits(student, s_prompts, responses)

# 3. forward KL(teacher || student) over the full vocabulary, per response token
lt, ls = F.log_softmax(t_logits, -1), F.log_softmax(s_logits, -1)
loss = ((lt.exp() * (lt - ls)).sum(-1) * mask).sum() / mask.sum()
```

Implementation choices:

- **Teacher weights:** the teacher is a second copy of the model whose LoRA weights trail the student's as an exponential moving average, $\theta_T \leftarrow 0.98\,\theta_T + 0.02\,\theta_S$. Its weights are never trained directly. The only thing that makes it a better model than the student is the demonstration in its prompt.
- **Forward KL** over the full vocabulary. The paper reports that it works best in practice.
- **Memory:** with a 151k-token vocabulary, the logits for the whole prompt don't fit on a 16 GB GPU. I compute logits only for the response positions (`logits_to_keep`).
- **Differences from the paper:** LoRA instead of full fine-tuning, a 1.5B model instead of 7B, and one epoch on 2,000 examples.

**Cost:** each step generates rollouts and runs two forward passes. On SQL the run took 3.2× SFT's wall-clock (623 s vs 192 s). On tool calling, with longer prompts, it took 2.2× (53 min vs 25 min). The paper reports about 2.5× the FLOPs and about 4× the wall-clock of SFT.

## Result: SQL, the method works as advertised

| Model | SQL | Tool | MMLU | ARC-C | HellaSwag | GSM8K | General |
|---|---|---|---|---|---|---|---|
| Base | 43.0 | 41.0 | 59.4 | 74.6 | 66.2 | 64.4 | 66.1 |
| SFT on SQL | **65.7** | 19.7 | 59.2 | 74.0 | 64.4 | 56.8 | 63.6 |
| SDFT on SQL | 52.3 | **30.3** | 58.9 | 74.2 | 66.0 | 62.4 | **65.4** |

SDFT learned less (+9.3 points against SFT's +22.7) and forgot less:

- The general average dropped 0.8 points instead of 2.6.
- GSM8K lost 2 points instead of 7.6.
- Tool calling, a skill nobody trained, fell 10.7 points instead of 21.3.

> **Update (2026-06-14):** see [E1: error bars for small evals](/2026/06/14/error-bars-small-eval-sets/). With five SFT seeds and three SDFT seeds, the general-average gap shrinks to 0.7 points and is within noise, and so is the GSM8K gap. The SFT run above was the most forgetful of five seeds. The other two findings hold: SDFT learned less on SQL, and it kept about 11 more points of tool calling than SFT.

That's the trade the paper describes. It's a weaker version of it, though: at 7B the paper finds SDFT learning about as much as SFT, while at 1.5B it learned less than half as much.

![Gain on the trained task vs change in general average for SFT and SDFT](/images/sdft/learning-vs-forgetting.png)

## Result: tool calling, the method collapses

| Model | Tool | SQL | General |
|---|---|---|---|
| Base | 41.0 | 43.0 | 66.1 |
| SFT on tool calling | **55.7** | 46.3 | 64.8 |
| SDFT on tool calling | 23.0 | 43.7 | 65.1 |

SDFT made tool calling *worse* than the untrained base model. The outputs show what happened. On a request the base model handles correctly, the SDFT model answers:

> None of the provided functions can be used to gather recent TrackMania royal matches, TOTD tracks, or retrieve the logo of a team or league season information based on the given requirements.

ToolACE's system prompt tells the model to "point it out" if no function fits the request. SDFT taught the model to take that exit far too often.

## Why it broke

My first guess was the paper's warning: at 1.5B, maybe the teacher is just too weak to learn from a demonstration in its prompt. I measured that directly by running the *untrained* model with the demonstration in context, which is exactly the teacher at step 0:

| Model | Tool accuracy | Refusal rate |
|---|---|---|
| Base | 40.7 | 6% |
| Base + demonstration (the initial teacher) | **66.7** | 9% |
| After SDFT | 23.0 | 44% |
| After SDFT + demonstration (≈ the final teacher) | 9.0 | **75%** |

The initial teacher was good. Seeing the answer lifted accuracy from 41% to 67%, so in-context learning at 1.5B was strong enough here. On SQL it was similar: 70% with the demonstration versus 43% without.

The problem appeared later. The last row is a close proxy for the teacher at the end of training: with an EMA rate of 0.02 over 125 steps, about 92% of the teacher's LoRA weights come from the student's recent updates. After training, the model refuses 44% of the time on its own, and **75% of the time when it's given the demonstration**. The same weights refuse *more* when shown the right answer. My reading is a feedback loop:

1. The teacher prompt asks for "a response of your own". Even at the start, the demonstration slightly *raises* the refusal rate (6% → 9%). Refusing is one way to give a response that differs from the example.
2. The student samples an occasional refusal. The teacher, conditioned on that refusal prefix, happily continues it, and the student is trained to agree.
3. The teacher is an EMA of the student, so it absorbs the student's drift. A refusal-prone teacher produces more refusal-prone targets, and the loop amplifies itself. Nothing in the objective anchors it to the demonstration's actual content.

If that's right, a teacher that *doesn't* follow the student should not collapse. So I reran tool calling with the teacher frozen at the base model (EMA rate 0), changing nothing else:

| Model | Tool | SQL | General | Refusal rate |
|---|---|---|---|---|
| Base | 41.0 | 43.0 | 66.1 | 6% |
| SFT on tool calling | **55.7** | 46.3 | 64.8 | n/a |
| SDFT, EMA teacher | 23.0 | 43.7 | 65.1 | 44% |
| SDFT, fixed teacher | 49.7 | 44.7 | **65.8** | **4%** |

With the teacher fixed, there's no collapse. Tool calling improves by 8.7 points, refusals fall *below* the base model's rate, and the general average drops by only 0.4 points. That matches what SDFT did on SQL: less learning than SFT, much less forgetting. The feedback loop was the problem, not the size of the model.

> **Update (2026-06-14):** the general-average gap between fixed-teacher SDFT and SFT here (65.8 vs. 64.8) is within noise. See [E1](/2026/06/14/error-bars-small-eval-sets/).

![Refusal rate before and after SDFT, with and without the demonstration in context](/images/sdft/refusals.png)

SQL didn't collapse because there's no refusal option in the SQL prompt. Every output is a query, so the drift has nowhere degenerate to go.

## The cheaper alternative

The [merging post](/2026/03/08/model-merging-after-post-training/) gives a baseline that's easy to overlook. Take the plain SFT model and interpolate its weights halfway back to the base (WiSE-FT, α=0.5):

| Model | SQL | General | Training cost |
|---|---|---|---|
| SFT | 65.7 | 63.6 | 1× |
| SFT + WiSE-FT, α=0.5 | **62.3** | 65.1 | 1× (plus a weight scaling) |
| SFT + WiSE-FT, α=0.25 | 58.0 | **66.2** | 1× |
| SDFT | 52.3 | 65.4 | 3.2× |

At this scale, WiSE-FT on SFT beats SDFT on both axes for a third of the compute. On tool calling, with the fixed teacher, the two are closer: SDFT reaches 49.7 tool / 65.8 general, while WiSE-FT on SFT reaches 48.7 / 65.5 at α=0.25 and 51.7 / 65.4 at α=0.5. That's a tie within noise, at about twice the training cost for SDFT. One more detail: interpolating the *SDFT* model also helped, reaching 58.3 SQL at α=0.75 (versus 52.3 at α=1). That suggests the SDFT run had already overshot by the end of the epoch.

This is one model size and one seed, so it doesn't refute the paper. The paper's case is strongest at 7B and in sequential multi-task continual learning, which I didn't test. But it's the baseline I'd want any forgetting-reduction method to beat.

## Takeaways

- SDFT turns demonstrations into on-policy training by letting the model, with the demonstration in its prompt, teach itself. On SQL at 1.5B it gave the promised trade: less learning, much less forgetting.
- On tool calling it collapsed into refusals. The initial teacher was fine (67% accuracy). The failure was a feedback loop between a drifting EMA teacher and an output space that offered a degenerate exit. Freezing the teacher fixed it: +8.7 points, 4% refusals, −0.4 general.
- If you try it, watch the *teacher's* accuracy with the demonstration during training, not just the student's loss. Here it fell from 67% to about 9%, and it was the clearest warning sign.
- At small scale, compare against WiSE-FT on SFT before paying 2–4× the training cost.

## References

1. Shenfeld, I., et al. "Self-Distillation Enables Continual Learning." 2026. [arXiv:2601.19897](https://arxiv.org/abs/2601.19897)
2. Shenfeld, I., Pari, J., and Agrawal, P. "RL's Razor: Why Online Reinforcement Learning Forgets Less." 2025. [arXiv:2509.04259](https://arxiv.org/abs/2509.04259)
3. Wortsman, M., et al. "Robust fine-tuning of zero-shot models." CVPR 2022. [arXiv:2109.01903](https://arxiv.org/abs/2109.01903)
4. Agarwal, R., et al. "On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes." ICLR 2024. [arXiv:2306.13649](https://arxiv.org/abs/2306.13649)
5. Liu, W., et al. "ToolACE: Winning the Points of LLM Function Calling." 2024. [arXiv:2409.00309](https://arxiv.org/abs/2409.00309)
