---
title: "On-Policy Distillation vs. SDFT vs. SFT: Does Training on Your Own Samples Prevent Forgetting?"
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

I trained a SQL specialist with supervised fine-tuning (SFT), then used it to teach a fresh adapter on the same model. This time the student wrote every training answer itself, and the specialist graded it token by token. The student reached 64.3% SQL accuracy against its teacher's 65.7%, and its general benchmark score came out a little lower than the teacher's, not higher.

I had expected the opposite. In the [SDFT post](/2026/03/08/sdft-self-distillation-fine-tuning/), self-distillation looked like it forgot less than SFT, and the usual explanation is that it trains on the model's own samples. On-policy distillation (OPD) also trains on the student's own samples. If that were the whole story, OPD should forget less too. This post tests that prediction on SQL and tool calling.

<!-- more -->

## What changes when the student writes its own answers?

All three methods start from Qwen2.5-1.5B-Instruct and train a LoRA adapter (rank 64, all linear layers) on the same 2,000 examples for one epoch. They differ in which text the model is trained on, what target it is pushed toward, and which direction of KL they use.

| Method | Trained on | Target | Teacher | Loss |
|---|---|---|---|---|
| **SFT** | the demonstration $y^\*$ | next token of $y^\*$ | none | cross-entropy |
| **SDFT** | the student's own sample $\hat{y}$ | the same model with $y^\*$ in its prompt | EMA of the student; on tool calling also a fixed-teacher run | forward KL(teacher ‖ student) |
| **OPD** | the student's own sample $\hat{y}$ | a separate teacher model | the SFT model from row 1 | reverse KL(student ‖ teacher) |

OPD is the method behind GKD (Agarwal et al., 2024), MiniLLM (Gu et al., 2024) and Thinking Machines' "On-Policy Distillation" (2025). The student samples a response, the teacher scores every token of it, and the student minimizes the reverse KL to the teacher on those tokens, as a per-token average (my code averages within each micro-batch of four responses, then across micro-batches):

<div>
$$
\mathcal{L}_{\text{OPD}}(\theta) = \frac{1}{\sum_i |\hat{y}_i|} \sum_{i} \sum_{t} \mathrm{KL}\left( \pi_\theta(\cdot \mid x_i, \hat{y}_{i,<t}) \,\Big\Vert\, \pi_{\text{T}}(\cdot \mid x_i, \hat{y}_{i,<t}) \right), \qquad \hat{y}_i \sim \pi_\theta(\cdot \mid x_i)
$$
</div>

Usually the OPD teacher is a bigger model. I used the same-size SFT specialist on purpose, so OPD and SFT aim at the same model. They still differ in more than the data: the loss, the supervision signal and the prefixes the student sees are all different. So this tests whether this OPD recipe forgets less than SFT. It can't isolate the effect of on-policy sampling alone.

## Distilling an SFT adapter into a fresh adapter

Teacher and student share the frozen base weights, so I load both as LoRA adapters on one model and switch between them. Peak memory was 7.5 GB, the same as SDFT. Simplified:

```python
model = PeftModel.from_pretrained(base, CKPT / "sft-sql", adapter_name="teacher")
model.add_adapter("student", LoraConfig(task_type="CAUSAL_LM", **LORA))
s_params = [p for n, p in model.named_parameters() if ".student." in n]
opt = torch.optim.AdamW(s_params, lr=1e-4, weight_decay=0.0)

for batch in batches:
    prompts = [prompt_text(tok, ex) for ex in batch]
    model.set_adapter("student")
    responses = sample(model, prompts, temperature=1.0)               # 1. on-policy rollouts

    model.set_adapter("teacher")
    with torch.no_grad():
        t_logits, _ = response_logits(model, prompts, responses)      # 2. teacher grades every token

    model.set_adapter("student")
    for n, p in model.named_parameters():   # set_adapter can re-enable grads on the teacher in some PEFT versions
        if ".teacher." in n:
            p.requires_grad_(False)
    s_logits, mask = response_logits(model, prompts, responses)
    kl = token_kl(s_logits, t_logits, "reverse")                       # 3. reverse KL, full vocabulary
    loss = (kl * mask).sum() / mask.sum()
    loss.backward(); opt.step(); opt.zero_grad()
```

The first ten SQL steps were mostly about format:

![OPD training: reverse KL to the teacher drops from about 1.0 to under 0.01 on SQL and from 0.1 to about 0.004 on tool calling; SQL response length drops from 54 to about 26 tokens in the first 10 steps](/images/opd/training.png)

The SQL curve starts ten times higher than the tool-calling curve. The base model wraps its SQL in a ```` ```sql ```` code fence, while the SFT teacher writes a bare query. Over the first ten steps the response length fell from 54 to 26 tokens as the student moved to the teacher's bare style. On tool calling the base model already writes the right format, so student and teacher start close. By the end the per-token KL had fallen about 100-fold on SQL and about 25-fold on tool calling.

OPD isn't cheap. It needs a finished SFT model first. On SQL, OPD took 9 minutes on top of SFT's 3, so 12 in total. On tool calling it took 50 minutes on top of 25. About half the OPD time on SQL, and a third on tool calling, is sampling.

## The student scored much like its teacher

Every model was scored on 300 held-out examples of each task and on MMLU (1,000 questions), ARC-Challenge (500), HellaSwag (500) and GSM8K (250). "General" is the mean of the four benchmark scores. The base, SFT and SDFT rows come from the earlier posts, with the same seeds and evaluation code. Changes from the base use unrounded scores, so some differ by 0.1 from the displayed numbers.

![Learning vs. forgetting. On SQL, OPD sits next to SFT (gain 21 points, general −3.3) while SDFT gains 9 points and loses 0.8. On tool calling, OPD and SFT sit together (gain 13–15, general −1.3) and SDFT with a fixed teacher gains 9 and loses 0.4](/images/opd/learning-vs-forgetting.png)

| Trained on | Model | Target task | Other task | GSM8K | General | Train time |
|---|---|---|---|---|---|---|
| — | Base | 43.0 SQL / 41.0 tool | | 64.4 | 66.1 | — |
| SQL | SFT | **65.7** | 19.7 | 56.8 | 63.6 | 3 min |
| SQL | SDFT (EMA teacher) | 52.3 | 30.3 | 62.4 | **65.4** | 10 min |
| SQL | OPD | 64.3 | 25.0 | 53.6 | 62.9 | 9 min + SFT |
| Tools | SFT | **55.7** | 46.3 | 60.4 | 64.8 | 25 min |
| Tools | SDFT, EMA teacher | 23.0 | 43.7 | 61.6 | 65.1 | 53 min |
| Tools | SDFT, fixed teacher | 49.7 | 44.7 | 62.8 | **65.8** | 51 min |
| Tools | OPD | 53.7 | 49.3 | 62.4 | 64.9 | 50 min + SFT |

I couldn't resolve a gap between OPD and its teacher on the trained task. A month later, in the [error-bars post](/2026/06/14/error-bars-small-eval-sets/), I added paired tests on the same test items. OPD minus SFT on SQL is −1.3 points with a 95% interval of [−4.0, +1.3]. On tool calling it is −2.0 [−4.7, +0.7]. Neither gap is significant, but the data can't rule out a deficit of up to about 4 points.

OPD did not forget less than SFT. After SQL training its general average, 62.9, is below all five SFT seeds I trained later. Against the average SFT seed it is 1.7 points lower, with an interval of [−3.1, −0.3]. There is only one OPD run, so I wouldn't lean on the "lower". GSM8K looks worst for OPD (53.6), but against its own SFT teacher the gap is −3.2 points [−8.8, +2.0], which is within noise on 250 questions. On tool calling OPD and SFT are tied on the general average.

The one place OPD may beat SFT is the task it wasn't trained on. After tool-calling training OPD's SQL score was 49.3 against SFT's 46.3. Across three SFT seeds that gap averaged +3.4 points [+0.8, +6.2], positive against every seed and significant against two. After SQL training OPD kept more tool skill on the seed-0 run (25.0 vs. 19.7), but across five SFT seeds the gap shrank to +2.7 [−0.1, +5.9]. So one direction holds up, the other stays a hint, and both rest on a single OPD run.

On the general benchmarks SDFT stayed closest to the base model, and it also learned the least. Its smaller general-average drop after SQL training turned out to be within noise once I included SFT's seed-to-seed variation.

> **Update (2026-06-14):** the paired intervals and seed comparisons above come from [E1: error bars for small evals](/2026/06/14/error-bars-small-eval-sets/). My first version of this post judged gaps against a single score's standard error and called both off-task gaps hints.

## Where did the model change?

"RL's Razor" (Shenfeld et al., 2025) argues that forgetting tracks how far the fine-tuned model moves from the base, measured as KL. For each adapter I sampled 96 responses from the fine-tuned model and computed the mean per-token $\mathrm{KL}(\pi_{\text{ft}} \Vert \pi_{\text{base}})$ on those tokens. I did this on two prompt sets: held-out prompts from the trained task, and GSM8K *training* questions, which none of the evaluations use.

![Mean per-token KL from the base model. On GSM8K prompts: SQL OPD 0.070, SFT 0.055, SDFT 0.013; tools OPD 0.023, SFT 0.016, SDFT-EMA 0.011, SDFT-fixed 0.004. On task prompts SDFT on SQL is the largest at 0.521](/images/opd/drift.png)

On SQL, drift on GSM8K prompts follows forgetting. OPD drifted most (0.070) and had the biggest GSM8K drop (−10.8 points), then SFT (0.055, −7.6), then SDFT (0.013, −2.0). On tool calling the fixed-teacher SDFT barely moved (0.004) and barely forgot. But tool calling also breaks the pattern: OPD drifted more than SFT on GSM8K prompts (0.023 vs. 0.016) and lost fewer GSM8K points (2.0 vs. 4.0). Seven runs on one model are too few to call this a predictor.

The most useful comparison is SDFT on SQL. It changed the model's behavior on SQL prompts *more* than SFT did (KL 0.521 vs. 0.341), yet it drifted least on GSM8K prompts. If I had measured KL only on the new task, I'd have ranked SDFT as the biggest risk. RL's Razor measures KL on the new task's distribution and finds it predictive in its experiments. My runs are far smaller, so I read this as a caution: measure drift on the prompts whose behavior you want to keep.

One possible explanation for OPD's result is that the student inherited its teacher's drift. The SFT teacher had already moved on unrelated prompts, and the student moved toward it. The SQL numbers are consistent with that, but matching the teacher on SQL prefixes puts no direct constraint on GSM8K prompts, and I didn't test the explanation directly.

## Would I train this student again?

For this setup, no. If I already had the SFT adapter, I'd use it. The student learned the task about as well, cost several times more to train, and I couldn't find a general-retention benefit that justified the cost. If I wanted SFT's gains with less forgetting on SQL, the [merging post](/2026/03/08/model-merging-after-post-training/) has a cheaper option: scaling the SFT adapter to a quarter of its strength kept about two-thirds of the SQL gain with no measurable drop in the general average, and needs no extra training.

The scope matters. This was one 1.5B model, two tasks, one OPD seed, and one epoch with the same peak learning rate (1e-4, cosine schedule) for every method. A longer or gentler schedule could change the ranking. A same-size teacher is the least favorable case for OPD. In the GKD and Thinking Machines setups, a large teacher teaches a small student that can't copy its weights, and a stronger teacher can push past SFT on the target task. I didn't test that.

## How much of this survives another seed?

My original SFT run turned out to be the most forgetful of five seeds. That made me wonder how many of my conclusions came from that one run. In the [error-bars post](/2026/06/14/error-bars-small-eval-sets/), I reran the comparisons with more seeds and checked which test items the models actually disagreed on. Several results above already use those numbers, and one of my earlier conclusions about SDFT fell apart.

## References

- Agarwal, R., et al. (2024). *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes* (GKD). ICLR 2024.
- Gu, Y., Dong, L., Wei, F., & Huang, M. (2024). *MiniLLM: Knowledge Distillation of Large Language Models*. ICLR 2024.
- Lu, K., & Thinking Machines Lab (2025). *On-Policy Distillation*. Connectionism blog.
- Shenfeld, I., Pari, J., & Agrawal, P. (2025). *RL's Razor: Why Online Reinforcement Learning Forgets Less*. arXiv:2509.04259.
- Shenfeld, I., et al. (2026). *Self-Distillation Enables Continual Learning*. arXiv:2601.19897.
