---
title: "REINFORCE vs RLOO vs GRPO on GSM8K, from Scratch"
date: 2026-09-06 10:00:00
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

This post starts the reinforcement learning part of the series. I wrote REINFORCE, RLOO and GRPO from scratch, in one file, and trained Qwen2.5-0.5B-Instruct on GSM8K math problems with a 0/1 reward for the right final number. All three got the same budget: 200 steps, 32 prompts per step, 8 samples per prompt, the same prompts in the same order.

The base model scores 43.2% on my 250-item GSM8K test set. The best checkpoints of the four main runs scored 48.8–54.0%. Then two of the four runs collapsed. GRPO and REINFORCE with seed 0 both fell to 0.0% by step 200, while RLOO with the same seed and the same prompts kept going, and GRPO with seed 1 did too. Reruns of GRPO seed 0 with a KL penalty or half the learning rate did not collapse, and gained less.

With 250 test items and one seed per method, the data can't rank the three algorithms. It does say that RL improved the model at several checkpoints, and that this setup is fragile: the same recipe collapsed with one seed and not with another.

<!-- more -->

## Setup

| | |
|---|---|
| Model | Qwen2.5-0.5B-Instruct, LoRA rank 64, alpha 64, all attention and MLP projections |
| Data | GSM8K train, shuffled once with a fixed seed; 6,400 of the 7,473 problems, each seen once |
| Step | 32 prompts × G = 8 samples = 256 responses, temperature 1.0, no top-p or top-k, at most 384 new tokens |
| Reward | 1 if the number after `####` (or the last number) equals the gold answer, else 0 |
| Optimizer | AdamW, lr 1e-5, 5 warmup steps then constant, gradient clipping at 1.0, one update per batch |
| KL | No penalty; KL to the base model is logged every 5 steps |
| Eval | 250 GSM8K test items, greedy, 400 tokens, every 50 steps; same items and parser as earlier posts |
| Budget | 200 steps = 51,200 sampled responses per run |

I used the 0.5B model rather than the 1.5B from earlier posts because of cost. Measured on my laptop GPU while another training job shared it, 1.5B rollouts generated about 4 times fewer tokens per second and the backward pass about 2.3 times slower, which put one 1.5B run at 14–17 hours. The 0.5B runs took 2.2 to 4.0 hours of rollout and training each.

The code is `lab/rollout.py` (batched sampling with Hugging Face `generate`), `lab/rl.py` (the algorithms and the training loop) and `lab/rl_check.py` (unit checks of the advantages and the loss, computed by hand). The runs are queued by `run_rl_queue.sh`, and the figures and statistics come from `plots_rl.py`.

## One loss, three advantages

All three methods share one loss, a PPO-style clipped surrogate on per-token probability ratios. For response $i$ with tokens $y_{i,t}$ and advantage $A_i$:

<div>
$$
\mathcal{L}(\theta) = -\frac{1}{N} \sum_{i=1}^{N} \frac{1}{|y_i|} \sum_{t=1}^{|y_i|} \min\Big( \rho_{i,t} A_i,\; \mathrm{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon) A_i \Big),
\qquad \rho_{i,t} = \frac{\pi_\theta(y_{i,t} \mid x_i, y_{i,<t})}{\pi_{\text{old}}(y_{i,t} \mid x_i, y_{i,<t})}
$$
</div>

Here $N = 256$, the responses in the step. Each response's token losses are averaged first, then the responses are averaged. That is the original GRPO "sequence-level" averaging. The next post looks at the alternatives.

I take one optimizer step per batch. The "old" log-probs are then the trainer's own log-probs, detached, so the ratio is exactly 1 and the clip never fires. The gradient is the plain policy gradient:

<div>
$$
\nabla_\theta \mathcal{L} = -\frac{1}{N} \sum_{i} \frac{A_i}{|y_i|} \sum_{t} \nabla_\theta \log \pi_\theta(y_{i,t} \mid x_i, y_{i,<t})
$$
</div>

`rl_check.py` verifies this numerically. The clip is in the code for later posts, which take several steps per batch.

Responses with zero advantage contribute no gradient, so the trainer skips their forward and backward passes. They still count in $N$, so the gradient is the same as training on all of them.

The three methods differ only in $A_i$. Write $r_{p,j}$ for the reward of sample $j$ of prompt $p$, with $j = 1, \dots, G$.

**REINFORCE with a running baseline.** One scalar baseline $b$ is shared by every prompt. It's an exponential moving average of the batch mean reward $\bar{r}_s$ at step $s$, and the advantage uses the value from *before* this step's update:

<div>
$$
A_{p,j} = r_{p,j} - b_{s-1}, \qquad b_s = 0.9\, b_{s-1} + 0.1\, \bar{r}_s, \qquad b_{-1} = \bar{r}_0
$$
</div>

At the first step the baseline is that batch's own mean. Because one baseline serves easy and hard prompts alike, almost no advantage is exactly zero, and REINFORCE trains on all 256 responses every step.

**RLOO (leave-one-out).** Each sample's baseline is the mean reward of the *other* $G - 1$ samples of the same prompt:

<div>
$$
A_{p,j} = r_{p,j} - \frac{1}{G-1} \sum_{k \ne j} r_{p,k} = \frac{G}{G-1}\left( r_{p,j} - \bar{r}_p \right)
$$
</div>

where $\bar{r}_p$ is the mean over all $G$ samples of prompt $p$. The baseline doesn't depend on the sample it's subtracted from, so the gradient estimate stays unbiased. The second form shows that RLOO is just the group-centered reward scaled by $G/(G-1)$.

**GRPO (group normalization).** Center by the group mean and divide by the group's standard deviation:

<div>
$$
A_{p,j} = \frac{r_{p,j} - \bar{r}_p}{\sigma_p + 10^{-4}}, \qquad \sigma_p = \sqrt{\frac{1}{G-1} \sum_{k=1}^{G} \left( r_{p,k} - \bar{r}_p \right)^2}
$$
</div>

The standard deviation is PyTorch's default, with $G - 1$ in the denominator. In RLOO and GRPO, a group where every sample got the same reward gets exactly zero advantage. With 0/1 rewards that is every group that was all right or all wrong: on average 35–40% of the groups per step before step 160 in the plain runs.

The two group methods differ only in scale. With 0/1 rewards and a fraction $q$ of a group correct, $\sigma_p = \sqrt{G q (1-q) / (G-1)}$, so GRPO is RLOO times $(G-1)/(G \sigma_p)$ (ignoring the $10^{-4}$). For $G = 8$ that factor is smallest when half the group is right, at 1.64. With one correct answer out of 8 ($q = 1/8$), RLOO gives that answer an advantage of 1.0 and GRPO gives it 2.47. So at the same learning rate GRPO always takes larger steps than RLOO, and the most on prompts the model almost never or almost always solves. The logs agree: in steps 140–149, the mean gradient norm was 0.27 for GRPO seed 0 and 0.16 for GRPO seed 1, against 0.09 for RLOO. Gradient norms also depend on how sharp each policy has become, and the two GRPO seeds already differ by 1.7 times, so this isn't a clean measurement of the normalization alone. Still, "same learning rate" is not "same step size" across these methods.

## Two diagnostics

Besides the reward, the training loop logs two numbers that turned out to matter.

**Entropy proxy.** The mean of $-\log \pi(y_t)$ over every sampled token, under the sampling policy. Its expectation is the per-token entropy. It starts at about 0.40 and drops as the policy sharpens.

**Rollout/trainer mismatch.** Sampling and training compute the "same" log-probabilities two ways. For speed, the rollout folds the LoRA update into the base weights in bf16 and decodes token by token with a KV cache. The trainer runs the unmerged LoRA model on the full sequence with gradient checkpointing. The loop records the log-prob of each sampled token in both, and logs

<div>
$$
m = \frac{\sum_{i,t} \left| \log \pi_{\text{train}}(y_{i,t}) - \log \pi_{\text{rollout}}(y_{i,t}) \right|}{\sum_i |y_i|}
$$
</div>

averaged over the tokens that were trained on. In exact arithmetic it would be 0. At the start it's about 0.011. The gradient above treats the samples as if they came from $\pi_{\text{train}}$, so a large $m$ means the updates are quietly off-policy, with no correction.

## Results

![GSM8K accuracy at steps 0, 50, 100, 150 and 200 for four runs. The base model scores 43.2%, with a band of plus or minus one binomial standard error, 3.1 points. GRPO seed 0 reaches 54.0% at step 150 and falls to 0.0% at step 200. REINFORCE seed 0 peaks at 48.8% at step 100 and also ends at 0.0%. RLOO seed 0 peaks at 53.6% at step 150 and ends at 48.4%. GRPO seed 1 peaks at 53.6% at step 100 and ends at 51.2%](/images/rl-c1/accuracy.png)

| Run | Step 50 | 100 | 150 | 200 |
|---|---|---|---|---|
| GRPO, seed 0 | 44.8 | 48.0 | 54.0 | 0.0 (collapsed) |
| REINFORCE, seed 0 | 43.2 | 48.8 | 45.2 | 0.0 (collapsed) |
| RLOO, seed 0 | 45.2 | 50.8 | 53.6 | 48.4 |
| GRPO, seed 1 | 46.4 | 53.6 | 51.2 | 51.2 |
| GRPO, seed 0, KL β = 0.04 | 42.0 | 46.8 | 47.2 | 46.4 |
| GRPO, seed 0, lr 5e-6 | 44.0 | 46.0 | 50.0 | 48.4 |

GSM8K accuracy (%) on 250 test items. The base model scores 43.2.

The evaluation only runs every 50 steps, so the straight lines from step 150 to 200 hide when the collapse happened. The training reward shows it: both runs fell from about 0.6 to near 0 between steps 165 and 172.

### Which gains are real?

With 250 items, one score has a binomial standard error of $\sqrt{0.432 \times 0.568 / 250} \approx 3.1$ points. That's too wide to compare two numbers in the table by eye. Following the [error bars post](/2026/06/14/error-bars-small-eval-sets/), I compare checkpoints on the same items: a paired bootstrap (10,000 resamples of the 250 items, the same indices for both models) and an exact McNemar test on the items where they disagree.

![Accuracy minus base, in points, with paired 95% bootstrap intervals, for six runs at steps 50, 100, 150 and 200. Filled dots mark McNemar p below 0.05. At step 50 no run differs from base. GRPO seed 1 is above base at steps 100, 150 and 200. GRPO seed 0 and RLOO seed 0 are above base at step 150, and RLOO also at step 100. The lr 5e-6 run is above base at step 150 only. REINFORCE and the KL run never clearly beat base](/images/rl-c1/paired-vs-base.png)

| Checkpoint | vs base (points) | Paired 95% CI | Right only for run / only for base | McNemar p |
|---|---|---|---|---|
| GRPO s0, step 150 | +10.8 | [+4.4, +17.2] | 50 / 23 | 0.002 |
| RLOO s0, step 150 | +10.4 | [+4.4, +16.4] | 44 / 18 | 0.001 |
| GRPO s1, step 100 | +10.4 | [+4.4, +16.4] | 46 / 20 | 0.002 |
| REINFORCE s0, step 100 | +5.6 | [−0.4, +11.6] | 39 / 25 | 0.10 |
| RLOO s0, step 200 | +5.2 | [−1.2, +12.0] | 43 / 30 | 0.16 |
| GRPO s1, step 200 | +8.0 | [+1.2, +14.8] | 48 / 28 | 0.029 |
| GRPO s0 KL β = 0.04, step 200 | +3.2 | [−2.8, +9.2] | 34 / 26 | 0.37 |
| GRPO s0 lr 5e-6, step 150 | +6.8 | [+0.8, +12.4] | 38 / 21 | 0.036 |
| GRPO s0 lr 5e-6, step 200 | +5.2 | [−0.8, +11.2] | 35 / 22 | 0.11 |

Three things to keep in mind when reading this.

- **The best checkpoints are picked after the fact.** Each run has four checkpoints, and the top rows are the best of them. Picking the maximum of four noisy scores inflates it. The p-values are also uncorrected: the figure holds 24 tests against base, and at p < 0.05 about one would pass by chance even if nothing changed. With a Bonferroni correction for 24 tests (threshold 0.05 / 24 ≈ 0.0021), RLOO at step 150 (p = 0.0013) and GRPO seed 1 at step 100 (p = 0.0019) pass, and GRPO seed 0 at step 150 (p = 0.0021) misses by a hair. I read these as "RL helped at some point in these runs", not as a precise size.
- **At step 200 only GRPO seed 1 is above base at p < 0.05** (p = 0.029, uncorrected; it would not survive the correction above). RLOO's final checkpoint, +5.2 points, is within noise of base. Its drop from 53.6 at step 150 to 48.4 at step 200 is also within noise (paired p = 0.07).
- **Checkpoints disagree on a fifth of the items.** The pairs of checkpoints I compared below differ on 18–24% of the 250 items, even when their accuracy is nearly the same. The error bars post saw the same thing for GSM8K: small weight changes flip many long arithmetic chains.

### The methods can't be ranked from this

Head to head, on the same items:

| Comparison | Difference | Paired 95% CI | McNemar p |
|---|---|---|---|
| RLOO s0 − GRPO s0, step 150 | −0.4 | [−6.4, +5.6] | 1.0 |
| RLOO s0 − GRPO s0, step 100 | +2.8 | [−3.2, +8.8] | 0.42 |
| RLOO s0 − GRPO s1, step 200 | −2.8 | [−8.8, +3.2] | 0.43 |
| GRPO s0 − GRPO s1, step 100 | −5.6 | [−11.6, 0.0] | 0.08 |
| RLOO s0 − REINFORCE s0, step 150 | +8.4 | [+2.8, +14.4] | 0.006 |

RLOO and GRPO are indistinguishable at every step where both are alive. The two GRPO seeds differ from each other at step 100 by more than RLOO differs from either. With one RLOO seed and two GRPO seeds, I can't separate the method from the seed.

RLOO beat REINFORCE at step 150. That's one seed each and one checkpoint chosen from several comparisons, so it's suggestive, not settled. It does fit the textbook expectation: a per-prompt baseline should beat one global baseline when prompts vary this much in difficulty. The training reward agrees weakly: over steps 100–164, mean reward was 0.60 for REINFORCE against 0.65 for RLOO and GRPO seed 0.

REINFORCE also cost the most compute. It has almost no zero-advantage samples, so it trained on all 256 responses every step, against about 155 for the group methods. Its run took 3.45 hours against 2.2–2.5 for GRPO and RLOO. That comparison is rough: the GPU was shared with another job, and after its collapse REINFORCE spent its last 25 steps generating responses at or near the 384-token cap.

## The two collapses

![Six small panels over steps 130 to 199 for GRPO seed 0, REINFORCE seed 0, RLOO seed 0 and GRPO seed 1. Training reward: both seed-0 GRPO and REINFORCE runs fall from about 0.6 to near 0 between steps 165 and 172, while RLOO and GRPO seed 1 stay around 0.6 to 0.7. Truncation: REINFORCE responses reach the 384-token cap almost 100% of the time, GRPO about 60 to 90%. Entropy: GRPO seed 0 rises from about 0.08 to about 7, REINFORCE stays near 0.1 until about step 178 and then rises. Mismatch: GRPO seed 0 rises from 0.04 at step 158 to about 1.4, REINFORCE from about 0.02 to about 0.47; the survivors stay near 0.02 to 0.03. Gradient norm spikes to about 4 for GRPO and stays near 2 to 3 for REINFORCE. Logged KL to the base model jumps from mostly below 1 to between about 3 and 3.5 billion](/images/rl-c1/collapse.png)

Both collapses happened between steps 165 and 172, a few steps apart, in two different algorithms with the same seed. Here is what the logs show, step by step.

**Before (steps 140–164).** The two runs that would collapse had the sharpest policies. Their entropy proxy reached its lowest values of all four runs before step 165: 0.068 for GRPO seed 0 and 0.071 for REINFORCE, against 0.094 and 0.093 for RLOO and GRPO seed 1. GRPO seed 0 also had the highest mismatch (0.034 in steps 140–149, against 0.018–0.024 for the others) and the highest gradient norm (0.27).

**The trigger (about steps 158–166).** In GRPO seed 0 the mismatch started climbing while the reward was still normal: 0.044 at step 159, 0.086 at step 162, 0.20 at step 164, with training reward 0.68 at that step. At step 165 the gradient norm jumped from 0.36 to 2.24, and at step 166 the mismatch hit 0.74 and the reward fell to 0.36. REINFORCE was slower and messier. Its mismatch roughly doubled from 0.017 (step 140) to 0.032 (step 164) and kept rising with the collapse, its gradient norm went from 0.15 at step 159 to 0.50 at step 166 and 1.01 at step 170, and more and more responses ran to the token cap as the reward slid (7% at step 160, 43% at step 166, 95% at step 172).

**After.** The two runs failed in different ways.

- GRPO seed 0 lost its sharpness: the entropy proxy went from 0.08 to over 1 by step 172 and to 6.8 by step 199. The mismatch peaked at 1.37 (step 174). From step 172 on, 56–94% of responses hit the 384-token cap.
- REINFORCE stayed sharp but stopped ending its answers: at steps 175–178 every one of the 256 responses ran to 384 tokens (70–100% for the rest of the run), while the entropy proxy stayed near 0.1 until about step 178. Its entropy rose only later, to 2.5 at step 199. Its mismatch kept climbing to 0.47.

I generated two greedy answers from each final checkpoint (on CPU, unmerged weights) to see what the 0% looks like. GRPO seed 0 writes scattered function words and then whitespace, like `of each's ( since he was's to ____ is` followed by blank lines. REINFORCE writes a start and then repeats `=` with tokens from other languages mixed in, like `So Carmen是是和是是是 = so =是 = = = = = …`.

The logged KL to the base model (the k3 estimator, every 5 steps) went from values mostly below 1 to 3.5 billion at step 165 in GRPO seed 0, and to 9.7 million at step 180 in REINFORCE. These numbers are dominated by a few tokens where the policy's log-prob fell far below the base model's. They say "the policy left the base model's support", not anything more precise. The k3 estimate was spiky before the collapse too: 5.2 for GRPO seed 0 at step 150, and 1.7 for RLOO at step 140, a run that never collapsed.

### Why? Hypotheses, not a mechanism

The runs don't prove a cause. Here is what fits the data and what doesn't.

- **It depends on the seed.** RLOO seed 0 saw the same prompts in the same order as GRPO seed 0, and its first batch of samples was identical (reward 0.438 in both). It survived. GRPO seed 1 survived. So GRPO at this learning rate doesn't collapse deterministically, and I don't know the probability from two seeds.
- **Low entropy is part of it, but not enough.** The collapsed runs were the sharpest before step 165. But the survivors got almost as sharp by the end (0.077 for RLOO and 0.076 for GRPO seed 1 at their minimum, both after step 165) without collapsing in the steps I ran. They might have collapsed later.
- **Rollout/trainer mismatch rises first in GRPO seed 0.** Off-policy drift fits that order: once the trainer's log-probs differ from the sampler's, the update is no longer the policy gradient of the policy that produced the samples, and nothing in this code corrects for that. One plausible source: the rollout folds an ever larger LoRA update into bf16 weights, so the rounding difference may grow as the adapter moves away from the base. In REINFORCE, though, the mismatch rose with the collapse rather than well before it, so it isn't a clean leading indicator there. And a sharper policy makes log-probs more sensitive to small numerical differences, so mismatch may be a symptom of low entropy rather than a separate cause.
- **Constant learning rate and no KL.** Nothing pulled the policy back toward the base model, and the step size never shrank. Both fixes below address this.
- **Larger effective steps in GRPO.** As shown above, GRPO's gradient norms were 1.8 to 3.2 times RLOO's at the same learning rate, partly because of its normalization. That may make GRPO more prone to this, but REINFORCE, with norms close to RLOO's, collapsed too.

## Two fixes, one seed each

I reran GRPO seed 0 twice: once with a KL penalty to the base model (β = 0.04, the k3 estimator added to the per-token loss), once with half the learning rate (5e-6). Neither collapsed.

![Three panels for GRPO seed 0 with plain settings, with a KL penalty of 0.04, and with learning rate 5e-6. Accuracy: plain reaches 54.0% at step 150 and collapses to 0.0% at 200; KL ends at 46.4% and lr 5e-6 at 48.4%. Entropy proxy: plain falls from about 0.4 to about 0.08 before blowing up after step 165; KL levels off around 0.25 to 0.3; lr 5e-6 settles around 0.15. Mismatch: plain rises from 0.011 to about 0.035 by step 150 and then to about 1; KL stays flat near 0.012; lr 5e-6 rises slowly to about 0.02](/images/rl-c1/kl-lr.png)

| Run | Entropy proxy, steps 155–164 | Mismatch, steps 155–164 | Best accuracy | Step 200 | Step 200 vs base, McNemar p |
|---|---|---|---|---|---|
| GRPO s0, plain | 0.078 | 0.077 | 54.0 (step 150) | 0.0 | |
| GRPO s0, KL β = 0.04 | 0.30 | 0.012 | 47.2 (step 150) | 46.4 | 0.37 |
| GRPO s0, lr 5e-6 | 0.16 | 0.020 | 50.0 (step 150) | 48.4 | 0.11 |

The KL penalty did what it should to the diagnostics. The entropy proxy fell to about 0.21 by step 50, then drifted back up to about 0.3, and the mismatch stayed flat at 0.010–0.014 for all 200 steps. (With β > 0 every response gets a gradient through the KL term, so this run's mismatch averages over all 256 responses, while the other runs' average over the trained ones only. Over the first 10 steps, when the policies had barely moved, the two averages were close, 0.012 against 0.011, so the different populations don't by themselves explain the later gap.) It also held the policy close to the base model, and its accuracy gain was not distinguishable from zero at any checkpoint (+3.2 points at step 200, p = 0.37). At step 150 it was 6.8 points below plain GRPO (paired 95% CI [+0.8, +12.8] for plain minus KL, p = 0.04).

Half the learning rate sat in between: the entropy proxy settled around 0.15, the mismatch rose slowly to about 0.02, and the gain at step 200 (+5.2) was within noise of base. At step 200, the lr and KL runs are within noise of each other (2.0 points, p = 0.61).

Two caveats limit what these reruns show:

- **Each is one seed, and plain GRPO with seed 1 also survived.** A rerun that doesn't collapse is weak evidence when one of the two plain GRPO runs didn't collapse either.
- **They didn't see the same samples as the plain run.** I ran both with a smaller generation batch (128 instead of 256 sequences per `generate` call): I launched them without the shared budget flags, so they picked up the script's default. That changes the random stream, so even step 0 sampled different responses (training reward 0.395 against 0.438 for the plain run), with the same prompts. Since collapse depends on the seed, part of what kept these runs alive may be the different samples.

So the honest reading is: with a KL penalty or a lower learning rate, the diagnostics that went wrong in the collapsed runs stayed calm, and the accuracy gain was smaller and not clearly above base. It's not yet a demonstration that either change prevents the collapse.

**Update (2026-12-14): matched reruns.** I reran both fixes with the same generation batch as the plain run (256). This time step 0 sampled exactly the same responses as the collapsed run (training reward 0.438 in all three, identical step-0 logs). Neither collapsed. (Correction, 2026-12-18: "identical start" is as far as it goes. A later check found that at this size the GPU arithmetic isn't bit-reproducible: even an unchanged rerun gets a step-0 gradient that differs in the fifth digit, so it samples different responses from step 1 on. These reruns therefore differ from the collapsed run by the change *and* by run-to-run noise.)

| GRPO seed 0, matched | Step 50 | Step 100 | Step 150 | Step 200 | Step 200 vs base | Max mismatch | Min entropy proxy |
|---|---|---|---|---|---|---|---|
| Plain (lr 1e-5, no KL) | 44.8 | 48.0 | 54.0 | 0.0 | | 1.37 | 0.068 |
| lr 5e-6 | 44.4 | 43.6 | 45.2 | 50.0 | +6.8, p = 0.050 | 0.034 | 0.083 |
| KL β = 0.04 | 43.2 | 44.0 | 49.2 | 50.4 | +7.2, p = 0.020 | 0.012 | 0.21 |

(Exact McNemar against the base model's 43.2%, 250 items. Neither p survives a correction for the number of tests in this post.) At step 200 the two matched fixes are indistinguishable from each other (0.4 points, p = 1.0).

This is stronger than the first pair of reruns: with the same seed and the same first samples, plain GRPO collapsed and both changed versions did not. Given the correction above, an unchanged rerun might also have survived; the follow-up post tests that directly. It is still one seed per setting, and plain GRPO seed 1 survived too, so I read it as "both changes removed the collapse on the one seed where it happened", not as a rate. Note that the lr 5e-6 run's entropy proxy fell nearly as low as the plain run's (0.083 against 0.068) without collapsing, which fits the earlier observation that low entropy alone is not sufficient.

## What I take from this

- Three of the four main runs (GRPO seed 0, RLOO, GRPO seed 1) improved GSM8K by about 10 points at their best checkpoint, from 43.2%. REINFORCE peaked lower (+5.6, not significant). At step 200, only GRPO seed 1 was above base at p < 0.05, and that p (0.029) doesn't survive a correction for the 24 tests.
- RLOO and GRPO can't be told apart here. RLOO is GRPO without the division by the standard deviation, and with two seeds of one and one of the other, seed variation is as large as the method difference.
- The setup sits close to an instability. Two of four plain runs collapsed between steps 165 and 172. Low entropy, growing rollout/trainer mismatch and gradient spikes came before or with the collapses, but I can't tell cause from symptom with these runs.
- If I were running this again, I would log the mismatch and gradient norm every step and stop or roll back when they jump, add an importance-weight correction between the sampler and the trainer, and run at least three seeds per method before comparing methods.

## Limitations

- One seed per method, except GRPO with two. One extra seed each for the KL and lr variants would show whether they reliably prevent collapse.
- 250 test items, evaluated every 50 steps. The collapse window falls between two evaluations.
- One model (0.5B), one task, one reward, one learning rate for the main comparison. At 1.5B or with a different learning rate the picture could change.
- The KL and lower-lr reruns used a different generation batch size, so their samples differ from the plain run's from step 0.
- The trainer and sampler use different numerical paths (merged bf16 weights with a KV cache against unmerged LoRA with full forward passes). The mismatch measures that, but I didn't test whether removing it prevents collapse.
- Only two greedy outputs per collapsed checkpoint were generated after the fact. The failure modes are examples, not a survey.

**Next:** [Fixing GRPO: Dr. GRPO, DAPO, GSPO](/2026/10/04/fixing-grpo-drgrpo-dapo-gspo/) changes one thing at a time in this setup: Dr. GRPO's removal of the length and standard-deviation normalization, DAPO's clip-higher, dynamic sampling and overlong penalty, and GSPO's sequence-level ratios. It measures their effect on response length, entropy and accuracy.

## References

- Williams, R. J. (1992). Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning. *Machine Learning*, 8, 229–256.
- Kool, W., van Hoof, H., & Welling, M. (2019). Buy 4 REINFORCE Samples, Get a Baseline for Free! ICLR 2019 Deep RL Meets Structured Prediction workshop.
- Ahmadian, A., et al. (2024). Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs. [arXiv:2402.14740](https://arxiv.org/abs/2402.14740)
- Shao, Z., et al. (2024). DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (introduces GRPO). [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)
- Schulman, J., et al. (2017). Proximal Policy Optimization Algorithms. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
- Schulman, J. (2020). Approximating KL Divergence. [Blog post](http://joschu.net/blog/kl-approx.html)
- Cobbe, K., et al. (2021). Training Verifiers to Solve Math Word Problems (GSM8K). [arXiv:2110.14168](https://arxiv.org/abs/2110.14168)
- Liu, Z., et al. (2025). Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO). [arXiv:2503.20783](https://arxiv.org/abs/2503.20783)
