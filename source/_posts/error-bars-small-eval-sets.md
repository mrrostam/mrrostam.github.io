---
title: "Error Bars for Small Evals: My Best Evidence for Less Forgetting Was a Bad Baseline"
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

In my [SDFT post](/2026/03/08/sdft-self-distillation-fine-tuning/), I claimed that self-distillation kept more general ability than ordinary fine-tuning. It even passed a paired significance test. Then I trained the SFT baseline four more times, and SDFT twice more. The run I had published was the most forgetful of the five, and SDFT's 1.8-point advantage on the general benchmarks shrank to 0.7, well inside the noise.

This post covers how wide a score on a few hundred questions really is, why paired comparisons are much sharper, and why even a correct paired test can't tell you whether one training method beats another.

<!-- more -->

## Why 300 questions can be enough

Everything here re-analyzes runs from the [SDFT](/2026/03/08/sdft-self-distillation-fine-tuning/) and [OPD](/2026/05/17/opd-vs-sdft-vs-sft/) posts: Qwen2.5-1.5B-Instruct with a rank-64 LoRA adapter, trained for one epoch on 2,000 examples of either SQL or tool calling. Each task has 300 test items. "General" is the equal-weight mean of MMLU (1,000 items), ARC-Challenge (500), HellaSwag (500) and GSM8K (250). I re-evaluated every model on the same questions, saved whether each item was right or wrong, and reproduced the published scores exactly.

**How wide is one score?** The bootstrap answers that. Resample the 300 test items with replacement, recompute the accuracy, repeat 10,000 times, and take the middle 95%. SFT's SQL score of 65.7 comes out as [60.3, 71.0]. A 300-item score is good to about ±5.5 points, and GSM8K, with 250 items, to about ±6. For the general average I resample within each benchmark and then take the equal-weight mean again; it is good to about ±2.2.

If you compared two models by checking whether those intervals overlap, you'd conclude almost nothing in this series is real. That check is too pessimistic, and so is an unpaired interval for the difference, which treats the two scores as independent. Both models answered the *same* questions. Most of each score is shared: both get the easy items right and the hard ones wrong.

**A paired comparison** resamples the same item indices for both models, so the shared difficulty cancels. Only items where the models disagree carry information. **The exact McNemar test** makes that explicit for right/wrong outcomes: count the items only model A got right and those only model B got right. If the models were equally good, each disagreement would be a coin flip, so the p-value is a two-sided binomial test on those counts. Agreements don't enter at all.

Here's what that buys. OPD on SQL was distilled from the SFT model, and the two disagree on only 16 of 300 SQL items: 10 right only for SFT, 6 right only for OPD. The unpaired interval for the gap is [−9.0, +6.3]. The paired one is [−4.0, +1.3].

![Fourteen differences between models with a paired 95% bootstrap interval (blue) and an unpaired one (gray). The paired intervals are 1.5 to 3 times narrower. Several paired intervals exclude zero where the unpaired ones don't: OPD minus SFT on off-task tool score, SDFT minus SFT on the general average, SFT minus base on the general average, and OPD minus SFT on off-task SQL score](/images/errorbars/paired-vs-unpaired.png)

Across the fourteen comparisons from earlier posts, pairing made the intervals 1.5 to 3 times narrower.

## The 1.8-point gap looked real

SDFT minus SFT on the general average, after SQL training, was +1.8 points. The unpaired interval was [−1.3, +4.9]. The paired interval was [+0.1, +3.4].

In the OPD post I had been judging gaps against the uncertainty of a single score, and not consistently. I should have measured the uncertainty of the gap directly, and the paired interval does that. What it establishes is narrower than I thought. It says these two *checkpoints* would still differ on a fresh sample of test questions. It says nothing about whether the *training recipes* differ. For that I need more than one training run of each.

## Then I changed the training seed

I trained extra seeds for three recipes: SFT on SQL (5 seeds), SDFT on SQL (3) and SFT on tool calling (3). A seed changes the LoRA initialization and the order of the training examples, and for SDFT the samples drawn during training. The data and test sets stay the same.

![General average after SQL training. Base 66.15. Five SFT seeds range from 63.6 (seed 0, the run in the earlier posts) to 65.18, mean 64.55. Three SDFT seeds range from 65.05 to 65.40, mean 65.28. The single OPD run is at 62.88](/images/errorbars/seed-spread.png)

Changing the SFT seed moved the general average by almost as much as switching methods. Across five seeds it ranged from 63.6 to 65.2, a spread of about 1.6 points, with a standard deviation of 0.62. The gap I had reported was 1.8. Seed 0, the run used in every earlier post, was the lowest of the five.

To get an interval that includes both noise sources, I used a **two-level bootstrap** of the difference between seed means. Each round resamples the test items (the same indices for every model, so it stays paired) and also resamples the seeds of each recipe with replacement. As a rough robustness check I also ran the paired test for every combination of seeds: 15 pairs for SFT against SDFT. Those 15 pairs come from only 8 training runs, so they are not 15 independent confirmations.

With three to five seeds, the seed part of the interval is rough. These intervals may be too narrow, especially for comparisons involving a model with a single training run, such as OPD or the SDFT tool runs. All tests here are unadjusted for multiple comparisons, so treat borderline results as exploratory.

## Which results survived?

Here is SDFT against SFT after SQL training, in points:

| Metric | Seed 0 | Mean over seeds | Pairs with paired CI excluding 0 | Two-level 95% CI |
|---|---:|---:|---:|---:|
| SQL accuracy | −13.3 | −11.1 | 15 / 15 | [−15.9, −6.3] |
| Tool-calling accuracy (off-task) | +10.7 | +11.3 | 15 / 15 | [+6.4, +16.3] |
| General average | +1.8 | +0.7 | 2 / 15 | [−0.7, +2.1] |

SDFT gave up about 11 points of SQL accuracy and kept about 11 more points of tool calling. Both held for every seed pair. On the four general benchmarks, the difference from SFT is too small to measure with these runs and 2,250 items. The GSM8K gap went the same way: +5.6 on seed 0, +2.2 across seeds, with an interval spanning zero.

The other claims from the series, briefly:

- Fixed vs. EMA teacher in SDFT on tool calling: +26.7 points, 82 items flipped to correct and 2 the other way. One run each, but far larger than the largest seed-to-seed standard deviation I measured, 2.9 points. The fixed teacher's general-average edge over SFT, +0.7 across seeds with interval [−0.7, +2.1], did not hold.
- SFT on SQL causes forgetting: all five seeds are below the base model, but the size is about 1.6 points rather than the 2.55 I reported, with interval [−3.1, −0.1]. SFT on tool calling is probably similar but too small to detect: −1.4 on seed 0, paired interval [−2.9, +0.2].
- OPD vs. its SFT teacher on the trained task: I couldn't resolve a gap. The paired intervals, [−4.0, +1.3] on SQL and [−4.7, +0.7] on tools, still allow a deficit of about 4 points, so "tie" would overstate it.
- OPD forgetting: OPD's general average after SQL training (62.88) is below every SFT seed, and below the SFT seed mean by 1.7 points [−3.1, −0.3]. Its GSM8K score is 3.2 points below its own SFT teacher [−8.8, +2.0], within noise, but 6.2 points below the five-seed SFT mean [−11.4, −1.2]. OPD is a single run, so I wouldn't lean on either.
- OPD's off-task skill: after tool training, OPD kept more SQL than SFT, +3.4 across three SFT seeds [+0.8, +6.2]. After SQL training its tool-calling edge was significant on seed 0 (+5.3, p = 0.004), but seed 0 was SFT's worst tool run, and across seeds it is +2.7 [−0.1, +5.9]. That one stays a hint.

The [model merging post](/2026/03/08/model-merging-after-post-training/) isn't re-checked here. I didn't save per-item results for the merged models, so I can't pair them.

## How many questions would I need?

For a paired comparison, the number of items depends on how often the two models disagree. With a two-sided test at 5% and 80% power, a normal approximation to McNemar gives

<div>
$$
n_{\text{paired}} = \frac{(z_{0.975} + z_{0.8})^2 p_d}{\delta^2}
$$
</div>

where $\delta$ is the gain you want to detect, $p_d$ is the fraction of items where the models disagree, $z_{0.975} = 1.96$ and $z_{0.8} = 0.84$. The approximation needs $p_d$ comfortably above $\delta$, since two models can't differ by more than they disagree.

The disagreement rate decides everything. SFT and OPD disagree on 5.3% of SQL items, so a 2-point gain needs about 1,046 items. SFT and SDFT disagree on 20.0%, so the same gain needs 3,920. Inverting the formula, my 300 SQL items can detect a gain of about 3.7 points for a pair as close as SFT and OPD, and about 7.2 points for SFT and SDFT. GSM8K is the worst case: two seeds of the same SFT recipe disagree on 22.4% of its items, and with 250 questions it can detect about 7.8 points even for SFT and OPD.

![Test items needed to detect a 2-point gain: SQL 1,046 paired vs 8,838 unpaired; tool calling 1,830 vs 6,194; MMLU 608 vs 9,469; GSM8K 3,764 vs 9,619. The current test sets have 300, 300, 1,000 and 250 items](/images/errorbars/items-needed.png)

Pairing cuts the required items by about 8 times on SQL and about 16 times on MMLU, for the cost of keeping per-item results. More items only shrink evaluation noise. They do nothing about seed noise. On the general average, SFT's seed-to-seed standard deviation (0.62 points) is about the size of the SDFT-vs-SFT gap across seeds (0.7). Comparing recipes at that level needs several seeds per recipe, not only a bigger test set.

## What I'll save on the next run

From now on I keep a correctness flag for every test item and report paired intervals for differences, not intervals for single scores. Whenever a claim rests on a gap under about 2 points on the general average, or 5 points on a 300-item task, I run three seeds of the baseline. And I treat GSM8K with 250 questions as a smoke test. That would probably have caught my SDFT mistake before I published it. The analysis scripts are `lab/errorbars.py` and `lab/errorbars_seeds.py`.

Those five SFT seeds are useful for more than corrections. In the [next post](/2026/07/05/qlora-7b-on-a-16gb-laptop-gpu/), I use them as the baseline band for QLoRA: first checking how much a 4-bit base costs on the 1.5B, then fitting a 7B model on my 16 GB laptop GPU.

## References

- Efron, B., & Tibshirani, R. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, 12(2), 153–157.
- Miller, E. (2024). *Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations*. arXiv:2411.00640.
- Dror, R., Baumer, G., Shlomov, S., & Reichart, R. (2018). The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing. ACL 2018.
