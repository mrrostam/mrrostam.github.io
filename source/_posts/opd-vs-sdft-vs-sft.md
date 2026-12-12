---
title: "On-Policy Distillation vs. SDFT vs. SFT: Does On-Policy Data Prevent Forgetting?"
date: 2026-05-17 10:00:00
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

In the [SDFT post](/2026/03/08/sdft-self-distillation-fine-tuning/), self-distillation fine-tuning forgot less than supervised fine-tuning (SFT). The usual explanation is that SDFT trains on the model's *own* samples, so it is on-policy, while SFT trains on someone else's text. **On-policy distillation (OPD)** is also on-policy: the student samples, and a teacher grades every token. If on-policy sampling is what prevents forgetting, OPD should forget as little as SDFT.

It didn't. On SQL, OPD learned the task as well as SFT, and forgot as much as SFT did, or slightly more. This post shows the experiment and explains why: on-policy sampling only decides *where* the model is trained. *Where it ends up* is set by the teacher.

<!-- more -->

## Three ways to learn from a demonstration

All three methods start from the same base model, Qwen2.5-1.5B-Instruct, and train a LoRA adapter (rank 64, all linear layers) on the same 2,000 examples for one epoch. They differ in which text the model is trained on and what target it is pushed toward.

| Method | Trained on | Target | Teacher |
|---|---|---|---|
| **SFT** | the demonstration $y^\*$ | next token of $y^\*$ (cross-entropy) | none |
| **SDFT** | the student's own sample $\hat{y}$ | per-token distribution of the *same model* with $y^\*$ in its prompt | base + demonstration in context |
| **OPD** | the student's own sample $\hat{y}$ | per-token distribution of a separate teacher model | the SFT model from row 1 |

OPD is the method behind GKD (Agarwal et al., 2024), MiniLLM (Gu et al., 2024) and Thinking Machines' "On-Policy Distillation" (2025). The student samples a response, the teacher scores every token of it, and the student minimizes the **reverse KL** to the teacher on those tokens:

<div>
$$
\mathcal{L}_{\text{OPD}}(\theta) = \mathbb{E}_{x,\;\hat{y} \sim \pi_\theta(\cdot \mid x)} \sum_{t} \mathrm{KL}\!\left( \pi_\theta(\cdot \mid x, \hat{y}_{<t}) \;\big\|\; \pi_{\text{T}}(\cdot \mid x, \hat{y}_{<t}) \right)
$$
</div>

This is the same loss as SDFT. **The only difference is the teacher.** SDFT's teacher is the base model reading the answer key. OPD's teacher here is the SFT specialist. Using a same-size SFT teacher instead of a bigger model (the usual OPD setup) is deliberate: it makes this a controlled experiment. OPD and SFT then aim at the same model, and differ only in the data they train on, on-policy samples versus fixed demonstrations.

## Implementation: two adapters on one model

Teacher and student share the frozen base weights, so I load both as LoRA adapters on one model and switch between them. Peak memory was 7.5 GB, the same as SDFT.

```python
model = PeftModel.from_pretrained(base, CKPT / "sft-sql", adapter_name="teacher")
model.add_adapter("student", LoraConfig(task_type="CAUSAL_LM", **LORA))
s_params = [p for n, p in model.named_parameters() if ".student." in n]

for batch in batches:
    model.set_adapter("student")
    responses = sample(model, batch, temperature=1.0)        # 1. on-policy rollouts

    model.set_adapter("teacher")
    with torch.no_grad():
        t_logits, _ = response_logits(model, prompts, responses)   # 2. teacher grades every token

    model.set_adapter("student")
    for n, p in model.named_parameters():                     # set_adapter can re-enable grads
        if ".teacher." in n:
            p.requires_grad_(False)
    s_logits, mask = response_logits(model, prompts, responses)
    kl = token_kl(s_logits, t_logits, "reverse")              # 3. reverse KL, full vocabulary
    loss = (kl * mask).sum() / mask.sum()
    loss.backward(); opt.step(); opt.zero_grad()
```

One trap: depending on the PEFT version, `set_adapter` can mark the newly active adapter's weights as trainable. The loop that re-freezes the teacher makes sure the teacher's LoRA weights never receive gradients. My optimizer only holds the student's parameters anyway, but a frozen teacher is cheap insurance against training it by accident.

Training went as expected. The per-token KL to the teacher fell by two orders of magnitude on both tasks:

![OPD training: reverse KL to the teacher drops from about 1.0 to under 0.01 on SQL and from 0.1 to about 0.004 on tool calling; SQL response length drops from 54 to about 26 tokens in the first 10 steps](/images/opd/training.png)

The SQL curve starts ten times higher than the tool-calling curve. The base model wraps its SQL in a ```` ```sql ```` code fence, while the SFT teacher writes a bare query. Those first steps are the student dropping the fence: response length falls from 54 to 26 tokens within ten steps. On tool calling the base model already writes the right format, so the student and teacher start close together.

## Results

Every model was scored on held-out examples of both tasks (300 each) and on a general suite: MMLU (1,000 questions), ARC-Challenge (500), HellaSwag (500) and GSM8K (250). "General" is the mean of the four. All numbers are accuracy in percent. The base model and the SFT and SDFT rows come from the earlier posts, with the same seeds and evaluation code.

**Trained on SQL:**

| Model | SQL | Tool (other task) | MMLU | ARC-C | HellaSwag | GSM8K | General | Train time |
|---|---|---|---|---|---|---|---|---|
| Base | 43.0 | 41.0 | 59.4 | 74.6 | 66.2 | 64.4 | 66.1 | — |
| SFT | **65.7** | 19.7 | 59.2 | 74.0 | 64.4 | 56.8 | 63.6 | 3 min |
| SDFT | 52.3 | 30.3 | 58.9 | 74.2 | 66.0 | 62.4 | **65.4** | 10 min |
| OPD | 64.3 | 25.0 | 59.1 | 74.0 | 64.8 | 53.6 | 62.9 | 9 min + SFT |

**Trained on tool calling:**

| Model | Tool | SQL (other task) | MMLU | ARC-C | HellaSwag | GSM8K | General | Train time |
|---|---|---|---|---|---|---|---|---|
| Base | 41.0 | 43.0 | 59.4 | 74.6 | 66.2 | 64.4 | 66.1 | — |
| SFT | **55.7** | 46.3 | 59.3 | 74.0 | 65.4 | 60.4 | 64.8 | 25 min |
| SDFT, EMA teacher | 23.0 | 43.7 | 58.7 | 74.8 | 65.2 | 61.6 | 65.1 | 53 min |
| SDFT, fixed teacher | 49.7 | 44.7 | 59.6 | 74.4 | 66.2 | 62.8 | **65.8** | 51 min |
| OPD | 53.7 | 49.3 | 59.4 | 73.0 | 64.8 | 62.4 | 64.9 | 50 min + SFT |

![Learning vs. forgetting. On SQL, OPD sits next to SFT (gain 21 points, general −3.3) while SDFT gains 9 points and loses 0.8. On tool calling, OPD and SFT sit together (gain 13–15, general −1.3) and SDFT with a fixed teacher gains 9 and loses 0.4](/images/opd/learning-vs-forgetting.png)

How big is the noise? With 300 test examples, a task score has a standard error of about 2.8 points. GSM8K, with 250 questions, has about 3 points. The general average pools 2,250 questions, so its standard error is about 1 point. Differences smaller than those are not findings.

Read that way, the two tables say:

1. **OPD reaches its teacher.** On both tasks OPD's target score is within one standard error of SFT's (64.3 vs. 65.7; 53.7 vs. 55.7). The final KL to the teacher was below 0.01 nats per token.
2. **OPD did not forget less than SFT.** On SQL its general average is 62.9 against SFT's 63.6, and GSM8K fell 10.8 points, the largest drop in the table. On tool calling OPD and SFT are tied at 64.9 and 64.8.
3. **SDFT is the only method that stayed near the base model.** It also learned the least: it gained 9 points on each task, against 21–23 for SFT and OPD on SQL.
4. **OPD costs more.** It needs a finished SFT model first, then three times SFT's training time on SQL and twice on tool calling, mostly spent sampling.

There is one place where OPD may beat SFT: the task it wasn't trained on. After tool-calling training, OPD's SQL score rose to 49.3 against SFT's 46.3, and after SQL training its tool score held up better (25.0 vs. 19.7). Neither gap is more than about one and a half standard errors, so I'd call them hints, not results.

> **Update (2026-06-14):** [E1: error bars for small evals](/2026/06/14/error-bars-small-eval-sets/) re-checks these claims with paired tests and extra SFT seeds. The ties between OPD and SFT on the trained tasks hold, and OPD's general average after SQL training is below all five SFT seeds. OPD's GSM8K gap to its own SFT teacher (−3.2 points) is within noise. The SQL hint after tool training pointed the same way against all three SFT seeds and was significant against two; the tool hint after SQL training did not hold across SFT seeds. SDFT's smaller drop in the general average is within noise once SFT's seed-to-seed variation is included.

## Why on-policy data didn't help

"On-policy training forgets less" is a statement about *data*: the model is only trained on text it would produce anyway, so gradients stay small and local. But the fixed point of reverse-KL distillation is the teacher. Train long enough and the student *becomes* the teacher, on every prompt the student visits. On-policy sampling changes the path. It cannot change the destination.

That explains all three rows:

- **OPD's teacher is the SFT model**, which has already forgotten. The student converges to it, forgetting included.
- **SDFT's teacher is the base model** with an answer key in its prompt. On anything other than the task, that teacher *is* the base model, so the student is pulled back toward where it started.
- **SDFT with an EMA teacher** let the teacher drift with the student, and it drifted into refusals, as the [SDFT post](/2026/03/08/sdft-self-distillation-fine-tuning/) showed.

### Measuring the distance from the base model

If forgetting comes from the student moving away from the base model, that distance should be measurable. "RL's Razor" (Shenfeld et al., 2025) proposes measuring the KL divergence between the fine-tuned model and the base model. For each adapter I sampled 96 responses from the fine-tuned model and computed the mean per-token $\mathrm{KL}(\pi_{\text{ft}} \Vert \pi_{\text{base}})$ on those tokens. I did this on two prompt sets: held-out prompts from the trained task, and GSM8K *training* questions, which none of the evaluations use.

![Mean per-token KL from the base model. On GSM8K prompts: SQL OPD 0.070, SFT 0.055, SDFT 0.013; tools OPD 0.023, SFT 0.016, SDFT-EMA 0.011, SDFT-fixed 0.004. On task prompts SDFT on SQL is the largest at 0.521](/images/opd/drift.png)

| Model | KL on task prompts | KL on GSM8K prompts | General change (points) | GSM8K change (points) |
|---|---|---|---|---|
| SQL: SFT | 0.341 | 0.055 | −2.6 | −7.6 |
| SQL: SDFT | 0.521 | 0.013 | −0.8 | −2.0 |
| SQL: OPD | 0.334 | 0.070 | −3.3 | −10.8 |
| Tools: SFT | 0.082 | 0.016 | −1.4 | −4.0 |
| Tools: SDFT, EMA teacher | 0.136 | 0.011 | −1.1 | −2.8 |
| Tools: SDFT, fixed teacher | 0.039 | 0.004 | −0.4 | −1.6 |
| Tools: OPD | 0.070 | 0.023 | −1.3 | −2.0 |

Two things stand out.

**Drift on general prompts tracks forgetting.** On SQL the order is the same in both columns: OPD drifted most (0.070) and forgot most (GSM8K −10.8), then SFT, then SDFT, with about a quarter of SFT's drift. On tool calling, the fixed-teacher SDFT barely moved (0.004) and barely forgot. OPD drifted more than SFT on GSM8K prompts on both tasks. On SQL that matches its larger GSM8K drop. On tool calling OPD's GSM8K drop (−2.0) was smaller than SFT's (−4.0), though both are within the 3-point noise of a 250-question test.

**Drift on task prompts does not.** SDFT on SQL changed the model's behaviour on SQL prompts *more* than SFT did (0.521 vs. 0.341), yet forgot the least. Changing a lot on the task is fine; what matters is how much the change leaks to everything else. In these runs, KL measured on the new task would have predicted forgetting badly; KL measured on unrelated prompts predicted it well. RL's Razor measures the KL on the new task's own distribution and finds it predictive in its experiments. My runs are far smaller, so I read this as a caution, not a contradiction: measure drift on the prompts whose behaviour you want to keep.

This is the mechanism in numbers. OPD learned the task by moving toward a teacher that had already drifted on unrelated prompts, and it inherited that drift. SDFT's teacher is the base model everywhere except where the answer key applies, so the student's changes stayed on the task.

## What this means in practice

- **Pick the teacher for what you want the student to become.** OPD transfers the teacher's behaviour, good and bad. If the teacher was made by SFT, expect SFT's forgetting.
- **On-policy sampling is not, by itself, a forgetting cure.** It helps when the target stays close to the base model. RL with a KL penalty and SDFT both have such a target; OPD toward a fine-tuned teacher does not.
- **OPD is worth it when the teacher is a different, better model.** That is the setting in the GKD and Thinking Machines work: a large teacher and a small student, where the student cannot simply copy the teacher's weights and the per-token feedback is far denser than a reward. My same-size teacher is the least favourable case for OPD, chosen to isolate the effect of the data.
- **If you want SFT's gains with less forgetting, the cheap tools still win.** In the [merging post](/2026/03/08/model-merging-after-post-training/), interpolating the SFT weights back toward the base (WiSE-FT, α = 0.25) kept about two thirds of the gain with no measurable forgetting, and costs nothing to compute.

## Limitations

- One model (1.5B), two tasks, one seed per configuration, 2,000 training examples. The standard errors above are for evaluation noise only; seed-to-seed variance in training would add to them.
- One epoch with a fixed learning rate of 1e-4 for every method. A longer or gentler schedule could change the ranking.
- A same-size teacher. With a stronger teacher, OPD can push past SFT on the target task, and the forgetting picture could be different.

## References

- Agarwal, R., et al. (2024). *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes* (GKD). ICLR 2024.
- Gu, Y., Dong, L., Wei, F., & Huang, M. (2024). *MiniLLM: Knowledge Distillation of Large Language Models*. ICLR 2024.
- Lu, K., & Thinking Machines Lab (2025). *On-Policy Distillation*. Connectionism blog.
- Shenfeld, I., Pari, J., & Agrawal, P. (2025). *RL's Razor: Why Online Reinforcement Learning Forgets Less*. arXiv:2509.04259.
- Shenfeld, I., et al. (2026). *Self-Distillation Enables Continual Learning*. arXiv:2601.19897.
