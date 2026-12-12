---
title: "Error Bars for Small Evals: Which of My Post-Training Results Are Real?"
date: 2026-06-14 10:00:00
mathjax: true
toc: true
tags:
  - machine-learning
  - llm
  - post-training
  - distillation
  - continual-learning
  - pytorch
  - evaluation
categories:
  - Machine Learning
---

The last three posts in this series compared SFT, SDFT, OPD and model merging on a 1.5B model. Every number came from one training run and a few hundred test questions. I said things like "SDFT forgot less than SFT" based on gaps of one or two points. This post checks those claims properly: bootstrap confidence intervals, paired tests, and extra training seeds.

The short version: the big effects hold. A few of the small ones I reported don't. The most visible casualty is the headline of the [SDFT post](/2026/03/08/sdft-self-distillation-fine-tuning/): on the general benchmarks, SDFT's lower forgetting on SQL is within noise once you rerun SFT with other seeds. The seed-0 SFT run I compared against was the most forgetful of five.

<!-- more -->

## The setup being checked

Everything here re-analyses runs from the [SDFT](/2026/03/08/sdft-self-distillation-fine-tuning/) and [OPD](/2026/05/17/opd-vs-sdft-vs-sft/) posts. The model is Qwen2.5-1.5B-Instruct with a LoRA adapter (rank 64), trained for one epoch on 2,000 examples of either SQL or tool calling. The test sets are small:

| Benchmark | Test items |
|---|---|
| Tool calling (ToolACE) | 300 |
| SQL (sql-create-context) | 300 |
| MMLU | 1,000 |
| ARC-Challenge | 500 |
| HellaSwag | 500 |
| GSM8K | 250 |

"General" is the mean of the last four. I re-evaluated every model and saved whether each test item was right or wrong. The re-evaluation reproduced the published scores exactly. For three recipes I also trained extra seeds: SFT on SQL (5 seeds), SDFT on SQL (3 seeds) and SFT on tool calling (3 seeds). A seed changes the LoRA initialization and the order of the training examples (and, for SDFT, the samples drawn during training). The data and test sets stay the same.

## Three tools

**Bootstrap confidence interval.** Resample the 300 test items with replacement, recompute the accuracy, and repeat 10,000 times. The middle 95% of those accuracies is the interval. It answers: if I had drawn a different 300 questions from the same pool, how much would the score move?

**Paired vs. unpaired comparison.** When two models answer the *same* questions, most of the score is shared: both get the easy items right and the hard ones wrong. An unpaired comparison ignores that and treats the two scores as independent. A paired comparison resamples the same item indices for both models, so the shared difficulty cancels. Only the items where the models disagree carry information.

**Exact McNemar test.** This is the paired test for right/wrong outcomes. Count the items only model A got right ($n_A$) and those only model B got right ($n_B$). If the models were equally good, each disagreement would be a coin flip, so the p-value is a two-sided binomial test:

<div>
$$
p = \min\left(1,\; 2 \sum_{i=0}^{\min(n_A, n_B)} \binom{n_A + n_B}{i} 2^{-(n_A + n_B)}\right)
$$
</div>

Agreements don't enter at all. That is why a paired test can be sharp on a small test set: two models fine-tuned from the same base agree on most items.

The analysis scripts are `lab/errorbars.py` and `lab/errorbars_seeds.py`.

## How wide is a single score?

Here are 95% bootstrap intervals for a few of the published numbers:

| Model | SQL | Tool | GSM8K | General |
|---|---|---|---|---|
| Base | 43.0 [37.3, 48.7] | 41.0 [35.7, 46.7] | 64.4 [58.4, 70.4] | 66.1 [64.0, 68.3] |
| SFT on SQL | 65.7 [60.3, 71.0] | 19.7 [15.3, 24.3] | 56.8 [50.8, 62.8] | 63.6 [61.4, 65.8] |
| SDFT on SQL | 52.3 [46.7, 58.0] | 30.3 [25.0, 35.7] | 62.4 [56.4, 68.0] | 65.4 [63.2, 67.6] |
| OPD on SQL | 64.3 [58.7, 69.7] | 25.0 [20.0, 30.0] | 53.6 [47.6, 59.6] | 62.9 [60.7, 65.1] |

A 300-item score is good to about ±5.5 points. GSM8K, with 250 items, is good to about ±6. The general average pools 2,250 items and is good to about ±2.2. Most of the general-average differences between methods in this series are smaller than that.

If you compared two models by checking whether these intervals overlap, you would conclude that almost nothing in the series is real. That is the unpaired view, and it is far too pessimistic.

## Paired comparisons are much sharper

Each earlier claim is a difference between two models. Here are all fourteen, with the paired and unpaired 95% intervals. These use the seed-0 runs, the ones in the earlier posts.

![Fourteen differences between models with a paired 95% bootstrap interval (blue) and an unpaired one (gray). The paired intervals are 1.5 to 3 times narrower. Several paired intervals exclude zero where the unpaired ones don't: OPD minus SFT on off-task tool score, SDFT minus SFT on the general average, SFT minus base on the general average, and OPD minus SFT on off-task SQL score](/images/errorbars/paired-vs-unpaired.png)

| Comparison | Difference (points) | Paired 95% CI | Unpaired 95% CI | McNemar p |
|---|---|---|---|---|
| SQL: OPD − SFT, SQL score | −1.3 | [−4.0, +1.3] | [−9.0, +6.3] | 0.45 |
| SQL: OPD − SFT, general | −0.7 | [−2.2, +0.7] | [−3.9, +2.4] | |
| SQL: OPD − SFT, GSM8K | −3.2 | [−8.8, +2.0] | [−11.6, +5.6] | 0.31 |
| SQL: OPD − SFT, tool (off-task) | +5.3 | [+2.0, +8.7] | [−1.3, +12.0] | 0.004 |
| SQL: SDFT − SFT, general | +1.8 | [+0.1, +3.4] | [−1.3, +4.9] | |
| SQL: SDFT − SFT, SQL score | −13.3 | [−18.3, −8.7] | [−21.0, −5.3] | 2e-7 |
| SQL: SFT − base, general | −2.55 | [−4.1, −1.0] | [−5.7, +0.5] | |
| SQL: SDFT − base, general | −0.8 | [−2.3, +0.7] | [−3.9, +2.3] | |
| Tools: OPD − SFT, tool score | −2.0 | [−4.7, +0.7] | [−10.0, +6.0] | 0.21 |
| Tools: OPD − SFT, general | +0.1 | [−1.2, +1.5] | [−3.0, +3.1] | |
| Tools: OPD − SFT, SQL (off-task) | +3.0 | [+0.7, +5.7] | [−5.0, +11.0] | 0.035 |
| Tools: SDFT fixed − SDFT EMA, tool | +26.7 | [+21.7, +32.0] | [+19.0, +34.0] | 4e-22 |
| Tools: SDFT fixed − SFT, general | +1.0 | [−0.6, +2.5] | [−2.1, +4.0] | |
| Tools: SFT − base, general | −1.4 | [−2.9, +0.2] | [−4.4, +1.7] | |

The general average pools four benchmarks, so it has a bootstrap interval but no single McNemar test.

Pairing makes the intervals 1.5 to 3 times narrower. The gain is largest where two models agree on most items. OPD on SQL was distilled from the SFT model, and the two disagree on only 16 of 300 SQL items (10 right only for SFT, 6 right only for OPD). The paired interval for that gap is [−4.0, +1.3]. The unpaired one is [−9.0, +6.3].

Pairing changes the verdict on four claims. Unpaired, all four intervals include zero. Paired, they don't:

- After SQL training, OPD kept more tool-calling skill than SFT (+5.3, p = 0.004; 22 items right only for OPD against 6 only for SFT).
- After tool training, OPD kept more SQL skill than SFT (+3.0, p = 0.035; 12 against 3).
- SFT on SQL lowered the general average (−2.55, [−4.1, −1.0]).
- SDFT on SQL forgot less than SFT on the general average (+1.8, [+0.1, +3.4]). The lower end is barely above zero.

In the OPD post I called the first two "hints, not results". My rule there was to ignore gaps smaller than one standard error of a single score, about 2.8 points on 300 items. That rule mixes two mistakes. For two independent scores, the 95% interval of the difference is about 1.96 × √2 ≈ 2.8 standard errors wide on each side, so one standard error is far too loose. For two models on the same items, the paired interval is much tighter, so the unpaired view is far too strict. The paired test is the right tool.

But a paired test on two fixed models only answers one question: would these two *checkpoints* still differ on a different sample of test items? It says nothing about whether the *training recipes* differ. For that I need seeds.

## Seed-to-seed variation

Here is the spread across training seeds, as the standard deviation of the score in points:

| Recipe | Seeds | Trained task | Off-task | GSM8K | General |
|---|---|---|---|---|---|
| SFT on SQL | 5 | 1.69 (SQL) | 1.76 (tool) | 2.27 | 0.62 |
| SDFT on SQL | 3 | 2.73 (SQL) | 2.89 (tool) | 1.06 | 0.20 |
| SFT on tools | 3 | 0.38 (tool) | 1.39 (SQL) | 1.06 | 0.35 |

These look small next to the ±5.5 point intervals above. They are not small next to the effects. SFT on SQL's general average ranged from 63.6 to 65.18 across five seeds, a spread of about 1.6 points. That is almost as large as the SDFT-vs-SFT gap I reported (1.8). Seed 0, the run used in every earlier post, was the lowest of the five.

![General average after SQL training. Base 66.15. Five SFT seeds range from 63.6 (seed 0, the run in the earlier posts) to 65.18, mean 64.55. Three SDFT seeds range from 65.05 to 65.40, mean 65.28. The single OPD run is at 62.88](/images/errorbars/seed-spread.png)

Seed variation also shows up item by item. Seeds 0 and 1 of SFT on SQL disagree on 5.0% of SQL items and on 22.4% of GSM8K items, with the same training data. GSM8K answers are long chains of arithmetic, and small changes in the weights flip many of them.

A larger test set does not remove seed variance. With 10,000 SQL items the score of each checkpoint would be precise, but SFT's SQL score would still vary from seed to seed with a standard deviation of about 1.7 points.

## Re-checking each claim across seeds

For every claim that touches a recipe with several seeds, I did two things.

1. Repeated the paired test for every combination of seeds: 5 pairs for SFT against a single run, 15 pairs for SFT against SDFT.
2. Computed a **two-level bootstrap** of the difference between seed means. Each round resamples the test items (the same indices for every model, so it stays paired) and also resamples the seeds with replacement. The interval then includes both noise sources.

With three to five seeds, the seed part of this interval is rough. Resampling three seeds understates the true spread. OPD, base and the SDFT tool runs have only one run each, so their seed noise is not in the interval at all. Read these intervals as a lower bound on the uncertainty.

| Comparison | Seed 0 | Mean over seeds | Range over seed pairs | Pairs with CI excluding 0 | Two-level 95% CI |
|---|---|---|---|---|---|
| SQL: OPD − SFT, SQL score | −1.3 | −1.4 | −3.7 to +0.7 | 1 / 5 | [−4.1, +1.2] |
| SQL: OPD − SFT, general | −0.7 | −1.7 | −2.3 to −0.7 | 3 / 5 | [−3.1, −0.3] |
| SQL: OPD − SFT, GSM8K | −3.2 | −6.2 | −8.0 to −3.2 | 3 / 5 | [−11.4, −1.2] |
| SQL: OPD − SFT, tool (off-task) | +5.3 | +2.7 | +0.7 to +5.3 | 2 / 5 | [−0.1, +5.9] |
| SQL: SDFT − SFT, general | +1.8 | +0.7 | −0.1 to +1.8 | 2 / 15 | [−0.7, +2.1] |
| SQL: SDFT − SFT, SQL score | −13.3 | −11.1 | −15.7 to −6.0 | 15 / 15 | [−15.9, −6.3] |
| SQL: SDFT − SFT, tool (off-task) | +10.7 | +11.3 | +6.0 to +15.7 | 15 / 15 | [+6.4, +16.3] |
| SQL: SDFT − SFT, GSM8K | +5.6 | +2.2 | −0.8 to +6.0 | 0 / 15 | [−3.1, +7.4] |
| SQL: SFT − base, general | −2.55 | −1.6 | −2.5 to −1.0 | 2 / 5 | [−3.1, −0.1] |
| SQL: SDFT − base, general | −0.8 | −0.9 | −1.1 to −0.7 | 0 / 3 | [−2.3, +0.5] |
| Tools: OPD − SFT, tool score | −2.0 | −1.8 | −2.0 to −1.3 | 0 / 3 | [−4.4, +0.9] |
| Tools: OPD − SFT, general | +0.1 | −0.2 | −0.5 to +0.1 | 0 / 3 | [−1.5, +1.2] |
| Tools: OPD − SFT, SQL (off-task) | +3.0 | +3.4 | +2.3 to +5.0 | 2 / 3 | [+0.8, +6.2] |
| Tools: SDFT fixed − SFT, general | +1.0 | +0.7 | +0.3 to +1.0 | 0 / 3 | [−0.7, +2.1] |
| Tools: SFT − base, general | −1.4 | −1.1 | −1.4 to −0.7 | 0 / 3 | [−2.5, +0.3] |

Two rows are new: SDFT vs. SFT on tool calling and GSM8K after SQL training. The SDFT post reported both (tool calling "fell 10.7 points instead of 21.3", GSM8K "lost 2 points instead of 7.6"), but they weren't in my original claim list.

## Verdicts

**Hold up:**

- **SDFT learns less than SFT on SQL.** −13.3 points on seed 0, −11.1 across seeds, and the paired test excludes zero for all 15 seed pairs.
- **SDFT keeps much more of the untrained tool-calling skill than SFT.** +11.3 points across seeds, all 15 pairs significant. Of all the differences in forgetting between methods, this is the clearest.
- **A fixed teacher fixes SDFT's tool-calling collapse.** +26.7 points; 82 items flipped to correct and 2 the other way. One run each, but the effect is far larger than any seed spread I measured (at most 2.9 points).
- **SFT on SQL causes some forgetting.** All five seeds are below the base model on the general average. But the size is about 1.6 points, not the 2.6 I reported. The two-level interval, [−3.1, −0.1], barely excludes zero.
- **OPD reaches its SFT teacher on the trained task.** On both tasks the gap is not significant. But "tie" here means "within about 4 points". The paired intervals, [−4.0, +1.3] on SQL and [−4.7, +0.7] on tools, can't rule out a deficit of that size.
- **OPD does not forget less than SFT.** OPD's general average after SQL training (62.88) is below every SFT seed. Against the average SFT seed, OPD forgot more (−1.7, [−3.1, −0.3]). There is only one OPD run, so I would not lean on the "more".
- **After tool training, OPD kept more SQL skill than SFT.** +3.4 across seeds and [+0.8, +6.2]. The OPD post called this a hint. The gap was positive against all three SFT seeds and significant against two. It is still a single OPD run.

**Do not hold up:**

- **SDFT forgets less than SFT on SQL, measured by the general average.** This was the main claim of the SDFT post. On seed 0 the gap was +1.8 with a paired interval of [+0.1, +3.4]. Across seeds it shrinks to +0.7, only 2 of 15 seed pairs are significant, and the two-level interval is [−0.7, +2.1]. Seed 0 was SFT's most forgetful run, which made SDFT look better than it is. The GSM8K gap (+5.6 on seed 0) also falls apart across seeds: +2.2, 0 of 15 pairs significant.
- **SDFT with a fixed teacher forgets less than SFT on tool calling.** +1.0 on seed 0, +0.7 across seeds, interval [−0.7, +2.1]. The SDFT post called this "much less forgetting". It is within noise.
- **SFT on tool calling causes forgetting.** −1.4, paired interval [−2.9, +0.2]. All three seeds are below the base model (64.78 to 65.45 against 66.15), so it is probably real but too small to detect with these test sets.
- **OPD's GSM8K drop is the largest.** Against its own SFT teacher, the gap is −3.2 with a paired interval of [−8.8, +2.0], p = 0.31. OPD's 53.6 is below all five SFT seeds (56.8 to 61.6), so the direction is plausible. On a 250-question test I can't call it a result.

**Stays a hint:**

- **After SQL training, OPD kept more tool-calling skill than SFT.** On seed 0 this is significant (+5.3, p = 0.004). But seed 0 was SFT's worst run on tool calling (19.7, against 21.7 to 24.3 for the other four). Across seeds the gap is +2.7 and the two-level interval is [−0.1, +5.9]. The OPD post's word, "hint", was the right one.

So the overall pattern from the SDFT post, "SDFT learns less and forgets less", survives only in part. It learns less, clearly. It keeps more of the other fine-tuning task, clearly. On the four general benchmarks, the difference from SFT is too small to measure with one run of each and 2,250 items.

## How many test items would I need?

For a paired comparison, the number of items you need depends on how often the two models disagree. With a two-sided test at 5% and 80% power, a normal approximation to McNemar gives

<div>
$$
n_{\text{paired}} = \frac{(z_{0.975} + z_{0.8})^2 p_d}{\delta^2}, \qquad
n_{\text{unpaired}} = \frac{(z_{0.975} + z_{0.8})^2 \cdot 2p(1-p)}{\delta^2}
$$
</div>

where $\delta$ is the gain you want to detect, $p_d$ is the fraction of items where the models disagree, and $p$ is the accuracy. I used $z_{0.975} = 1.96$ and $z_{0.8} = 0.84$. Taking SFT vs. OPD on SQL as the example pair:

| Benchmark | Items I have | Disagreement rate | 1-point gain, paired | 2 points, paired | 5 points, paired | 2 points, unpaired |
|---|---|---|---|---|---|---|
| SQL | 300 | 5.3% | 4,182 | 1,046 | 168 | 8,838 |
| Tool calling | 300 | 9.3% | 7,318 | 1,830 | 293 | 6,194 |
| MMLU | 1,000 | 3.1% | 2,431 | 608 | 98 | 9,469 |
| GSM8K | 250 | 19.2% | 15,053 | 3,764 | 603 | 9,619 |

![Test items needed to detect a 2-point gain: SQL 1,046 paired vs 8,838 unpaired; tool calling 1,830 vs 6,194; MMLU 608 vs 9,469; GSM8K 3,764 vs 9,619. The current test sets have 300, 300, 1,000 and 250 items](/images/errorbars/items-needed.png)

Three things follow.

1. **Pairing is worth a lot.** For a 2-point gain on SQL, the paired design needs 1,046 items against 8,838 unpaired, about 8 times fewer. On MMLU it is about 16 times fewer. It costs nothing: evaluate both models on the same items and keep the per-item results.
2. **My test sets detect 4- to 8-point gains, not 2-point ones.** Inverting the formula, 300 SQL items can detect a gain of about 3.7 points for a pair as close as SFT and OPD, and about 7.2 points for a pair that disagrees as often as SFT and SDFT. On GSM8K, with 250 items, it is about 7.8 points even for SFT and OPD.
3. **The disagreement rate decides everything, and it varies.** OPD and its SFT teacher are unusually close. SDFT and SFT disagree on 20.0% of SQL items, so a 2-point gain between them needs 3,920 items. GSM8K is the worst case: even two seeds of the same SFT recipe disagree on 22.4% of its items, and detecting a 2-point change needs thousands of questions.

And again: more items only shrink evaluation noise. They do nothing about seed noise. On the general average, SFT's seed-to-seed standard deviation (0.62 points) is about the size of the SDFT-vs-SFT gap across seeds (0.7). To compare recipes at that level you need several seeds per recipe, not only a bigger test set.

## What I'll do from now on

- **Keep per-item results** for every evaluation. Without them you can't pair, and pairing is the cheapest precision you can buy.
- **Report paired intervals for differences**, not intervals for single scores. Overlapping single-score intervals mean almost nothing.
- **Run three seeds of the baseline** whenever a claim rests on a gap under about 2 points on the general average, or 5 points on a 300-item task.
- **Treat GSM8K with 250 questions as a smoke test.** Its scores swing several points between seeds of the same recipe.

I've added short update notes to the [SDFT post](/2026/03/08/sdft-self-distillation-fine-tuning/) and the [OPD post](/2026/05/17/opd-vs-sdft-vs-sft/) pointing here.

## Limitations

- Seeds exist only for SFT on SQL (5), SDFT on SQL (3) and SFT on tools (3). OPD, the SDFT tool runs and the base model are single runs, so their seed noise is missing from every interval above.
- Three seeds are too few to estimate a standard deviation well. The seed spreads in this post are themselves uncertain.
- The [model merging post](/2026/03/08/model-merging-after-post-training/) is not re-checked here. I didn't save per-item results for the merged models, so I can't pair them.
- The bootstrap treats test items as a random sample from a larger pool. It says nothing about whether the benchmark measures what you care about.
- The sample-size formula is a normal approximation and uses the disagreement rate of one specific pair of models. A different pair needs a different number.

## References

- Efron, B., & Tibshirani, R. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, 12(2), 153–157.
- Miller, E. (2024). *Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations*. arXiv:2411.00640.
- Dror, R., Baumer, G., Shlomov, S., & Reichart, R. (2018). The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing. ACL 2018.
