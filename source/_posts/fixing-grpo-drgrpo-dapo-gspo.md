---
title: "Fixing GRPO: Dr. GRPO, DAPO, GSPO on a Run That Collapsed"
date: 2026-10-04 10:00:00
mathjax: true
toc: true
tags:
  - machine-learning
  - llm
  - post-training
  - reinforcement-learning
  - grpo
  - pytorch
  - evaluation
categories:
  - Machine Learning
---

I trained the same model twice, on the same math problems, starting from the same 256 sampled answers. With GRPO's upper clip bound at 1.2, it finished at 0.4% on GSM8K. With DAPO's clip-higher bound of 1.28, it finished at 54.4%. Then I checked how often the clip had fired. In the clip-higher run it fired on about 0.1% of tokens.

In the [last post](/2026/09/06/reinforce-rloo-grpo-gsm8k/) (C1 below), plain GRPO with seed 0 went from 54.0% at step 150 to 0.0% at step 200. I implemented five published fixes in `lab/rl.py` and reran that seed with each, plus one extra baseline. Of the six runs, two collapsed again and four reached step 200. The hard part was working out what those survivals show.

<!-- more -->

## Where the fixes plug into GRPO

C1's loss, for response $i$ with tokens $y_{i,t}$, advantage $A_i$ and $N = 256$ responses per step:

<div>
$$
\mathcal{L}(\theta) = -\frac{1}{N} \sum_{i=1}^{N} \frac{1}{|y_i|} \sum_{t=1}^{|y_i|} \min\Big( \rho_{i,t} A_i,\; \mathrm{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon) A_i \Big),
\qquad A_i = \frac{r_i - \bar{r}_p}{\sigma_p + 10^{-4}}
$$
</div>

Here $\bar r_p$ and $\sigma_p$ are the mean and standard deviation of the $G = 8$ rewards for response $i$'s prompt, and $\rho_{i,t} = \pi_\theta(y_{i,t}) / \pi_{\text{old}}(y_{i,t})$.

**Dr. GRPO** (`--no-std --agg const`). Liu et al. (2025) point at two terms. Dividing by $\sigma_p$ upweights prompts the model almost always or almost never solves. Dividing by $|y_i|$ penalizes a long wrong answer less per token, which they argue lets wrong answers grow long. Dr. GRPO removes both:

<div>
$$
\mathcal{L}_{\text{Dr}}(\theta) = -\frac{1}{N \cdot L_{\max}} \sum_{i=1}^{N} \sum_{t=1}^{|y_i|} \min\Big( \rho_{i,t} A_i,\; \mathrm{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon) A_i \Big),
\qquad A_i = r_i - \bar{r}_p
$$
</div>

with $L_{\max} = 384$, the generation cap. C1 already has the "no std" half: with 0/1 rewards, RLOO's advantage is $G/(G-1)$ times Dr. GRPO's, a constant Adam mostly absorbs. So Dr. GRPO against C1's RLOO seed 0 isolates the aggregation change.

**A second baseline for the clipping fixes.** C1 takes one optimizer step per rollout batch, so $\pi_{\text{old}} = \pi_\theta$ and every ratio is exactly 1. With one update per batch, clip-higher and GSPO don't change the gradient at all (`lab/rl_check.py` verifies this). So those two runs use `--minibatches 2`: two halves of 16 prompts, one optimizer step each, with the old log-probs computed before the first. The second half is one step off-policy, so its ratios can move away from 1. Plain GRPO with two minibatches is their baseline.

**DAPO clip-higher** (`--eps-high 0.28`). The symmetric range $[0.8, 1.2]$ stops rewarding a token for rising past 1.2 times its old probability. That isn't a hard bound, since shared parameters can still move it. Yu et al. (2025) argue it starves rare tokens and drives entropy down, so clip-higher widens the range to $[0.8, 1.28]$.

**GSPO** (`--ratio seq --eps 3e-4 --eps-high 4e-4`). Zheng et al. (2025) argue that per-token ratios are the wrong unit when the reward is per response. GSPO uses the geometric mean of the token ratios as one ratio per response, with the GRPO advantage, and clips it to $[0.9997, 1.0004]$:

<div>
$$
s_i = \exp\Big( \frac{1}{|y_i|} \sum_{t=1}^{|y_i|} \log \frac{\pi_\theta(y_{i,t})}{\pi_{\text{old}}(y_{i,t})} \Big),
\qquad
\mathcal{L}_{\text{GSPO}} = -\frac{1}{N} \sum_{i=1}^{N} \min\Big( s_i A_i,\; \mathrm{clip}(s_i, 1-3 \times 10^{-4}, 1+4 \times 10^{-4}) A_i \Big)
$$
</div>

When a response is clipped, all of its tokens get zero gradient.

**DAPO soft overlong punishment** (`--overlong shape`). A truncated response is usually scored wrong, whether it was nearly done or already lost. DAPO adds a length penalty: none up to 320 tokens, then falling linearly to −1 at the 384-token cap, and exactly −1 for a truncated response. The logged reward includes the penalty, so for this run I compare training accuracy instead.

**DAPO dynamic sampling** (`--dynamic-sampling --ds-max-rounds 2`). A group whose 8 samples are all right or all wrong has zero advantage and adds no gradient. Dynamic sampling drops those groups and reads 32 more prompts from the data stream until 32 informative groups are filled, with at most two rounds of 32 prompts in total.

## Setup

| | |
|---|---|
| Model | Qwen2.5-0.5B-Instruct, LoRA rank 64, alpha 64, all attention and MLP projections |
| Data | GSM8K train, shuffled once with a fixed seed, same prompt order as C1 |
| Step | 32 prompts × G = 8 samples = 256 responses, temperature 1.0, at most 384 new tokens |
| Reward | 1 if the final number equals the gold answer, else 0 |
| Optimizer | AdamW, lr 1e-5, 5 warmup steps then constant, gradient clipping at 1.0, no KL penalty |
| Eval | 250 GSM8K test items, greedy, every 50 steps; base model 43.2% |
| Seed | 0 for every run: the seed on which plain GRPO collapsed |

Five of the six new runs sampled exactly the same step-0 responses as C1's GRPO seed 0 (training accuracy 0.438); dynamic sampling changes the sampling from step 0. As C1's correction explains, full-size runs on this GPU aren't bit-reproducible past step 0.

## Four runs made it to step 200

![Two panels of GSM8K accuracy at steps 0, 50, 100, 150 and 200, with the base model's 43.2% and a band of plus or minus one standard error, and C1's plain GRPO seed 0 dashed for reference (54.0% at step 150, 0.0% at step 200). Left, one update per batch: Dr. GRPO peaks at 52.8% at step 100 and ends at 46.4%; overlong shaping dips to 40.0% at step 50 and ends at 50.0%; dynamic sampling reaches 50.8% at step 50 and collapses to 4.4% at step 200. Right, two half-batch updates per batch: clip-higher rises steadily to 54.4%; GSPO stays near 49 to 51%; plain GRPO with two minibatches drops to 40.8% at step 150 and 0.4% at step 200](/images/rl-c2/accuracy.png)

| Run (all GRPO, seed 0) | Best checkpoint | Step 200 |
|---|---|---|
| C1 plain GRPO (reference) | 54.0 (step 150) | 0.0, collapsed |
| Dr. GRPO | 52.8 (step 100) | 46.4 |
| Overlong shaping | 52.0 (step 150) | 50.0 |
| Dynamic sampling | 50.8 (step 50) | 4.4, collapsed |
| Two minibatches (baseline) | 48.4 (step 100) | 0.4, collapsed |
| Two minibatches + clip-higher | 54.4 (step 200) | 54.4 |
| Two minibatches + GSPO | 50.8 (step 50) | 49.6 |

GSM8K accuracy (%) on 250 test items. The base model scores 43.2.

As in the [error bars post](/2026/06/14/error-bars-small-eval-sets/), I compare checkpoints on the same 250 items with a paired bootstrap and an exact McNemar test. There are 24 tests against base here (six runs, four checkpoints). With a Bonferroni correction (0.05 / 24 ≈ 0.0021), only clip-higher at step 200 passes: +11.2 points, paired 95% CI [+4.8, +17.6], p = 0.0011.

The survivors can't be ranked. The largest gap at step 200, clip-higher minus Dr. GRPO, is 8.0 points (p = 0.017), which doesn't survive a correction for six pairwise comparisons. Against C1's matched lr 5e-6 and KL 0.04 reruns (50.0% and 50.4%), the survivors differ by −4.0 to +4.4 points, all p > 0.17. That doesn't make them equivalent: the eval can't separate them, and one seed per run leaves training variance unmeasured.

## Did the fixes change training at all?

![Fraction of trained tokens clipped per step, 5-step mean, log scale, for the three two-minibatch runs. GSPO, counting all tokens of clipped responses with a range of 3e-4 and 4e-4, stays between about 0.17 and 0.26 the whole run. Plain GRPO with two minibatches and epsilon 0.2 rises from about 0.0005 to 0.005 by step 145, then to 0.02 to 0.08 during its collapse. Clip-higher with 0.2 and 0.28 rises from about 0.0003 to about 0.003](/images/rl-c2/clip.png)

**Clip-higher's clip rarely fired.** With one off-policy half-batch at lr 1e-5, the token ratios hardly leave $[0.8, 1.2]$. Over steps 0–149, the two-minibatch baseline clipped 0.27% of trained tokens on average (at most 1.2% in a step), and the clip-higher run clipped 0.13% (at most 0.41%). Clip-higher only changes positive-advantage tokens with a ratio between 1.2 and 1.28, which the old rule clips and the new one doesn't. I didn't log that set. In the baseline, all tokens where the clip was active, a larger set, added up to 0.27%, though that's a different run. A few tokens can carry a lot of gradient, so this doesn't rule the mechanism out. It gives me little reason to credit it.

At step 0 the two runs had identical samples; the baseline clipped 0.075% of tokens and clip-higher 0.026%. From step 1 their samples differed (training reward 0.312 against 0.324), as they would have with no change at all. One ended at 0.4%, the other at 54.4%.

**GSPO's clip fired a lot.** With its tight range, 20.9% of trained tokens per step belonged to clipped responses on average over steps 0–149 (8.7–32.7% per step). At step 0, its first update's gradient norm matched the baseline's to five digits, so the on-policy half was essentially unclipped. That puts nearly all the clipping in the off-policy half, at roughly 40% of its tokens. So GSPO really did train differently, and it had the lowest mismatch of any run. My guess is that fewer effective updates per batch explains its calm, which wouldn't be specific to sequence-level ratios.

**Overlong shaping did what it's designed to do, fast.** In steps 25–49, 2.9% of its responses were truncated, against 12.4% for C1's GRPO seed 0, and mean length was 205 tokens against 268. It also made early groups informative, since an all-wrong group with different lengths now has different rewards: in steps 0–24 only 9% of groups had zero advantage, against 31% for C1. Training accuracy wasn't hurt (0.51 against 0.52 in steps 25–49).

**Dr. GRPO's target problem didn't show up.** Before any collapse, wrong answers got shorter in every run, including the two-minibatch baseline that keeps $1/|y|$: its wrong answers went from 322 tokens in steps 0–9 to 205 in steps 125–149. Dr. GRPO ended about as short as overlong shaping, at 172 tokens in steps 175–199 against 242 for C1's RLOO, with 1.1% truncated against 5.8%. On accuracy it was indistinguishable from RLOO at every checkpoint (differences −2.4 to +4.8 points, all p ≥ 0.058). So Dr. GRPO ended shorter than RLOO, with no measurable accuracy difference.

**Dynamic sampling is confounded.** It never filled 32 groups from one round, so it always ran two: 512 samples per step, 102,400 in all, twice the others' budget. That's 12,800 prompts from 7,473 training problems, so from step 116 on it re-sampled problems, and it collapsed at steps 156–161 during that stretch. Per step it led early. Per sampled response it didn't: at 25,600 samples, its step 50 against C1 GRPO seed 0's step 100 is +2.8 points (p = 0.44).

## What I saw before each collapse

![Six small panels over steps 120 to 199 for C1 GRPO seed 0 (dark gray), GRPO with two minibatches (orange), dynamic sampling (blue), Dr. GRPO (yellow), and clip-higher, GSPO and overlong shaping (light gray). Training accuracy: dynamic sampling falls from about 0.7 to near 0 between steps 155 and 161, two minibatches slides from about 0.6 at step 150 to near 0 by step 175, C1 GRPO falls between 165 and 170; the others stay around 0.6. Mismatch: the three collapsing runs rise from about 0.03 to about 1, two minibatches first, from step 146; Dr. GRPO climbs slowly from 0.03 to 0.17 in the last 30 steps. Gradient norm: rises in the collapsing runs, up to about 10 for dynamic sampling; Dr. GRPO's is about 0.05 throughout because of its different loss scale. Entropy proxy: rises from below 0.1 to between 1 and 8 in the collapsing runs; Dr. GRPO rises to 0.24 by step 199. Truncation and mean response length rise in the collapsing runs, to above 90% and about 370 tokens for dynamic sampling](/images/rl-c2/collapse.png)

Two diagnostics from C1 matter here. The entropy proxy is the mean $-\log \pi$ of the sampled tokens. The mismatch is the mean absolute difference between sampler and trainer log-probs for the sampled tokens. The sampler uses merged bf16 weights and the trainer the unmerged LoRA model, so they disagree slightly even when the trainer's own ratio is exactly 1.

In the two-minibatch baseline, the mismatch sat at 0.026–0.043 through steps 120–145, then rose to 0.10 at step 149 and 0.34 at step 160. The second update's unclipped gradient norm spiked to 41 at step 150. Training accuracy slid from 0.62 in steps 140–149 to below 0.07 from step 174, about 28 steps from the first mismatch rise to near-zero reward, against about 12 for C1. Dynamic sampling went faster: mismatch from 0.052 at step 152 to 1.25 at step 160, training accuracy from 0.70 at step 155 to 0.016 at step 162. After that it found at most 7 informative groups per step.

All three GRPO collapses, these two and C1's, looked the same: the mismatch rose before the reward fell, and entropy and length blew up as it fell or after. The collapsed runs were also the sharpest just before step 150 (mean entropy proxy over steps 140–149: 0.064, 0.071 and 0.080, against 0.085–0.109 for the survivors). Three collapses are too few to establish a cause.

Two survivors were drifting at the end. Dr. GRPO's mismatch climbed from 0.030 (steps 160–169) to 0.169 at step 199, while its eval fell from 52.8% at step 100 to 46.4% at step 200 (p = 0.056). Clip-higher's mismatch peaked at 0.095 at step 193. GSPO (at most 0.018) and overlong shaping (at most 0.037) stayed calm. Reaching step 200 doesn't mean a run would have stayed stable.

## What one seed can show

A collapse under a fix is informative: dynamic sampling and two minibatches don't prevent this one. A survival is much weaker evidence. In C1, plain GRPO survived seed 1, and the matched reruns with half the learning rate or a KL penalty survived seed 0. Even an unchanged rerun samples differently from step 1. So "any perturbation can knock the run off the collapse path" fits these results as well as "the fix prevents collapse". Telling them apart needs unchanged reruns as controls and several seeds per fix. One such rerun, in the [KL post](/2026/11/01/kl-entropy-keeping-grpo-stable/), collapsed again. And 200 steps of a 0.5B model say nothing for or against the long-run claims in the DAPO, GSPO and ScaleRL (Khatri et al., 2025) papers.

Overlong shaping had the clearest measurable effect. GSPO's clip clearly engaged; clip-higher's barely did at this level of off-policyness. None of the survivors ended clearly better than C1's two plain fixes. If I ran this again, I'd first add more runs of unchanged GRPO, to learn how often the original configuration collapses.

The one metric I'd put on the dashboard is the mismatch. In all three GRPO collapses the sampler and trainer started disagreeing about token probabilities before accuracy fell, and C1's run with a small KL penalty kept that disagreement flat.

**Next:** [keeping RL stable: KL penalties, entropy, and the k1/k2/k3 KL estimators](/2026/11/01/kl-entropy-keeping-grpo-stable/). I rewind the collapsing run to just before the fall and branch it with unchanged controls, three KL estimators and an entropy bonus. One of the KL estimators turns out to give zero expected gradient.

## References

- Liu, Z., et al. (2025). Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO). [arXiv:2503.20783](https://arxiv.org/abs/2503.20783)
- Yu, Q., et al. (2025). DAPO: An Open-Source LLM Reinforcement Learning System at Scale. [arXiv:2503.14476](https://arxiv.org/abs/2503.14476)
- Zheng, C., et al. (2025). Group Sequence Policy Optimization. [arXiv:2507.18071](https://arxiv.org/abs/2507.18071)
- Khatri, D., et al. (2025). The Art of Scaling Reinforcement Learning Compute for LLMs (ScaleRL). [arXiv:2510.13786](https://arxiv.org/abs/2510.13786)
- Shao, Z., et al. (2024). DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (introduces GRPO). [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)
- Schulman, J., et al. (2017). Proximal Policy Optimization Algorithms. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
- Cobbe, K., et al. (2021). Training Verifiers to Solve Math Word Problems (GSM8K). [arXiv:2110.14168](https://arxiv.org/abs/2110.14168)
