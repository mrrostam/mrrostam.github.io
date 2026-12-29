---
title: "Fixing GRPO: Dr. GRPO, DAPO, GSPO"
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

In the [last post](/2026/09/06/reinforce-rloo-grpo-gsm8k/) plain GRPO with seed 0 collapsed: GSM8K accuracy went from 54.0% at step 150 to 0.0% at step 200. Several papers since GRPO propose fixes. Dr. GRPO removes two normalizations. DAPO adds clip-higher, dynamic sampling and a penalty for overlong answers. GSPO uses one importance ratio per response instead of one per token. I implemented the pieces in the same file, `lab/rl.py`, and reran that collapsing seed six times, changing one thing each time.

Two of the six runs collapsed again: dynamic sampling, and plain GRPO with two optimizer steps per batch (the baseline for the clip-higher and GSPO runs). Their collapses looked like C1's. The rollout/trainer mismatch and the gradient norm rose first, then the reward fell while entropy and response length blew up. The other four (Dr. GRPO, clip-higher, GSPO, overlong shaping) reached step 200 at 46.4–54.4%, against 43.2% for the base model.

Survival on one seed is weak evidence, and these runs can't credit the fixes for it. In C1, plain GRPO survived seed 1, and lowering the learning rate or adding a KL penalty also kept seed 0 alive. Any change to the run puts it on a different random path. In the clip-higher run, the clip that it changes fired on about 0.1% of tokens. That run ended at 54.4%. Its baseline, whose step-0 update differed from it by a fraction of a percent of tokens, ended at 0.4%.

<!-- more -->

## Setup

Everything is C1's setup, with one flag changed per run.

| | |
|---|---|
| Model | Qwen2.5-0.5B-Instruct, LoRA rank 64, alpha 64, all attention and MLP projections |
| Data | GSM8K train, shuffled once with a fixed seed, same prompt order as C1 |
| Step | 32 prompts × G = 8 samples = 256 responses, temperature 1.0, at most 384 new tokens |
| Reward | 1 if the final number equals the gold answer, else 0 |
| Optimizer | AdamW, lr 1e-5, 5 warmup steps then constant, gradient clipping at 1.0, no KL penalty |
| Eval | 250 GSM8K test items, greedy, every 50 steps; base model 43.2% |
| Seed | 0 for every run: the seed on which plain GRPO collapsed |

Every run except dynamic sampling sampled exactly the same responses as C1's GRPO seed 0 at step 0, with training accuracy 0.438 on the first log line of each. With no new flag set, the modified `lab/rl.py` reproduces C1 bit for bit: two small configurations gave identical logged values and byte-identical LoRA adapters before and after the change. `lab/rl_check.py` checks every new advantage and loss piece by hand on CPU.

Because both runs start from identical samples, "does the change prevent the collapse?" looked like a sharp test. It turned out less sharp than I hoped, for reasons covered below.

## The fixes, as implemented

C1's loss, for response $i$ with tokens $y_{i,t}$, advantage $A_i$ and $N = 256$ responses per step:

<div>
$$
\mathcal{L}(\theta) = -\frac{1}{N} \sum_{i=1}^{N} \frac{1}{|y_i|} \sum_{t=1}^{|y_i|} \min\Big( \rho_{i,t} A_i,\; \mathrm{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon) A_i \Big),
\qquad A_i = \frac{r_i - \bar{r}_p}{\sigma_p + 10^{-4}}
$$
</div>

Here $\bar r_p$ and $\sigma_p$ are the mean and standard deviation of the $G$ rewards of response $i$'s prompt, and $\rho_{i,t} = \pi_\theta(y_{i,t}) / \pi_{\text{old}}(y_{i,t})$. Each fix below changes one part of this.

### Dr. GRPO: no standard deviation, no length normalization

Liu et al. (2025) point at two terms. Dividing by $\sigma_p$ upweights prompts the model almost always or almost never solves. Dividing by $|y_i|$ means a long response's tokens each get a smaller gradient than a short response's. For a wrong answer (negative advantage), the long version is then penalized less per token, and the paper argues this lets wrong answers grow long. Their fix removes both (`--no-std --agg const`):

<div>
$$
\mathcal{L}_{\text{Dr}}(\theta) = -\frac{1}{N \cdot L_{\max}} \sum_{i=1}^{N} \sum_{t=1}^{|y_i|} \min\Big( \rho_{i,t} A_i,\; \mathrm{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon) A_i \Big),
\qquad A_i = r_i - \bar{r}_p
$$
</div>

with $L_{\max} = 384$, the generation cap. That's the constant their code divides by instead of each response's length. Every token now gets the same weight, whatever the length of its response.

This arm changes two things at once. C1 already has the "no std" half: with 0/1 rewards, RLOO's advantage is exactly $G/(G-1)$ times Dr. GRPO's, a constant factor that Adam mostly absorbs. C1's RLOO seed 0 also saw the same prompts and the same step-0 samples. So C1 GRPO s0 → C1 RLOO s0 isolates the std, and C1 RLOO s0 → Dr. GRPO isolates the aggregation (up to that constant).

### Two optimizer steps per batch, the precondition for clipping

C1 takes one optimizer step per rollout batch, so $\pi_{\text{old}} = \pi_\theta$ when the loss is computed and every ratio is exactly 1. Clipping can't fire, and GSPO's gradient is identical to GRPO's (`rl_check.py` verifies this). Testing clip-higher or GSPO in that setup would test nothing.

So those two arms use `--minibatches 2`. The 256 responses are split into two halves of 16 prompts each, and each half gets its own optimizer step, normalized by its own $N = 128$. The old log-probs are computed once, before the first step. The first half is on-policy (ratio 1). The second half is one step off-policy, so its ratios can move away from 1. This is how DAPO's and GSPO's training setups get ratios that differ from 1. Since two half-batch steps per batch is itself a change from C1, a plain GRPO run with `--minibatches 2` is the baseline for both arms. I'll call it "mb2".

### DAPO clip-higher

The symmetric clip limits how far a token's probability can rise in one update as much as how far it can fall. Yu et al. (2025) argue this starves rare tokens and drives entropy down. Clip-higher widens only the upper bound (`--eps-high 0.28`):

<div>
$$
\min\Big( \rho_{i,t} A_i,\; \mathrm{clip}(\rho_{i,t}, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}) A_i \Big), \qquad \epsilon_{\text{low}} = 0.2,\; \epsilon_{\text{high}} = 0.28
$$
</div>

### GSPO: one ratio per response

Zheng et al. (2025) argue that per-token ratios are the wrong unit when the reward is per response. GSPO uses the geometric mean of the token ratios as one ratio per response and clips that, with a much tighter range (`--ratio seq --eps 3e-4 --eps-high 4e-4`):

<div>
$$
s_i = \exp\Big( \frac{1}{|y_i|} \sum_{t=1}^{|y_i|} \log \frac{\pi_\theta(y_{i,t})}{\pi_{\text{old}}(y_{i,t})} \Big),
\qquad
\mathcal{L}_{\text{GSPO}} = -\frac{1}{N} \sum_{i=1}^{N} \min\Big( s_i A_i,\; \mathrm{clip}(s_i, 1-3 \times 10^{-4}, 1+4 \times 10^{-4}) A_i \Big)
$$
</div>

The advantage is GRPO's group-normalized one. When a response is clipped, all of its tokens get zero gradient.

### DAPO soft overlong punishment

A response that hits the token cap is usually wrong, and it is wrong because it ran out of room, not because its reasoning failed. DAPO adds a length penalty to the reward (`--overlong shape`):

<div>
$$
r_i = \mathbf{1}[\text{correct}_i] + R_{\text{len}}(|y_i|), \qquad
R_{\text{len}}(|y|) =
\begin{cases}
0 & |y| \le L_{\max} - L_{\text{cache}} \\
\dfrac{(L_{\max} - L_{\text{cache}}) - |y|}{L_{\text{cache}}} & L_{\max} - L_{\text{cache}} < |y| \le L_{\max} \\
-1 & |y| > L_{\max}
\end{cases}
$$
</div>

with $L_{\max} = 384$ and $L_{\text{cache}} = 64$. There's no penalty up to 320 tokens, then it falls linearly to −1 at the cap, and a truncated response gets exactly −1. The advantage is then GRPO's, computed on this shaped reward. In this arm "reward" in the logs includes the penalty, so I compare training accuracy instead.

### DAPO dynamic sampling

A group whose 8 samples are all right or all wrong has zero advantage and adds no gradient. In C1, 31–49% of groups per 25-step window were like that before the collapse. Dynamic sampling drops those groups and samples more prompts until 32 informative groups are filled (`--dynamic-sampling --ds-max-rounds 2`). Each round reads the next 32 prompts from the data stream. Surplus groups are discarded. If two rounds still don't fill the batch, the step trains on fewer groups, which keeps the cost per step bounded.

## Results

![Two panels of GSM8K accuracy at steps 0, 50, 100, 150 and 200, with the base model's 43.2% and a band of plus or minus one standard error, and C1's plain GRPO seed 0 dashed for reference (54.0% at step 150, 0.0% at step 200). Left, one update per batch: Dr. GRPO peaks at 52.8% at step 100 and ends at 46.4%; overlong shaping dips to 40.0% at step 50 and ends at 50.0%; dynamic sampling reaches 50.8% at step 50 and collapses to 4.4% at step 200. Right, two half-batch updates per batch: clip-higher rises steadily to 54.4%; GSPO stays near 49 to 51%; plain GRPO with two minibatches drops to 40.8% at step 150 and 0.4% at step 200](/images/rl-c2/accuracy.png)

| Run (all GRPO, seed 0) | Step 50 | 100 | 150 | 200 | Train + rollout time |
|---|---|---|---|---|---|
| C1 plain GRPO (reference) | 44.8 | 48.0 | 54.0 | 0.0 (collapsed) | 2.22 h |
| Dr. GRPO | 50.0 | 52.8 | 51.2 | 46.4 | 2.47 h |
| Overlong shaping | 40.0 | 49.2 | 52.0 | 50.0 | 2.53 h |
| Dynamic sampling | 50.8 | 49.2 | 48.0 | 4.4 (collapsed) | 3.90 h |
| Two minibatches (mb2) | 47.2 | 48.4 | 40.8 | 0.4 (collapsed) | 2.60 h |
| mb2 + clip-higher | 44.8 | 50.0 | 51.6 | 54.4 | 3.13 h |
| mb2 + GSPO | 50.8 | 50.8 | 49.2 | 49.6 | 3.18 h |

GSM8K accuracy (%) on 250 test items. The base model scores 43.2. Times are train plus rollout as logged by the training script, and only roughly comparable: C1's GPU was shared with another job at times.

### Paired tests against the base model

As in the [error bars post](/2026/06/14/error-bars-small-eval-sets/) and C1, I compare checkpoints on the same 250 items. Each comparison gets a paired bootstrap (10,000 resamples of the items, the same indices for both models) and an exact McNemar test on the items where the two disagree. One score has a binomial standard error of about 3.1 points.

| Checkpoint | vs base (points) | Paired 95% CI | Right only for run / only for base | McNemar p |
|---|---|---|---|---|
| Dr. GRPO, step 100 | +9.6 | [+3.2, +16.0] | 47 / 23 | 0.006 |
| Dr. GRPO, step 200 | +3.2 | [−3.6, +10.0] | 41 / 33 | 0.42 |
| Overlong, step 150 | +8.8 | [+2.4, +14.8] | 42 / 20 | 0.007 |
| Overlong, step 200 | +6.8 | [+0.4, +13.2] | 44 / 27 | 0.057 |
| Clip-higher, step 200 | +11.2 | [+4.8, +17.6] | 49 / 21 | 0.001 |
| GSPO, step 200 | +6.4 | [+0.4, +12.4] | 39 / 23 | 0.056 |
| Dynamic sampling, step 50 | +7.6 | [+1.2, +14.0] | 43 / 24 | 0.027 |
| mb2, step 100 | +5.2 | [−1.2, +11.6] | 42 / 29 | 0.15 |

There are 24 tests against base in this post (six runs, four checkpoints). With a Bonferroni correction (0.05 / 24 ≈ 0.0021), only clip-higher at step 200 (p = 0.0011) passes. Dr. GRPO at step 100 (0.006) and overlong at step 150 (0.007) don't. As in C1, I read these as "RL helped at some point in most runs", not as effect sizes.

### The fixes can't be ranked from this

At step 200, the four surviving runs span 46.4 to 54.4. Head to head:

| Comparison, step 200 | Difference | Paired 95% CI | McNemar p |
|---|---|---|---|
| Clip-higher − GSPO | +4.8 | [−1.2, +11.2] | 0.16 |
| Clip-higher − overlong | +4.4 | [−1.6, +10.4] | 0.18 |
| GSPO − overlong | −0.4 | [−6.4, +5.2] | 1.0 |
| Dr. GRPO − GSPO | −3.2 | [−9.6, +3.6] | 0.40 |
| Dr. GRPO − overlong | −3.6 | [−10.0, +2.8] | 0.33 |
| Dr. GRPO − clip-higher | −8.0 | [−14.4, −1.6] | 0.017 |

One of the six pairs crosses p < 0.05, and it doesn't survive a correction for the six comparisons (0.05 / 6 ≈ 0.008). It also compares one run that was drifting toward trouble at the end (Dr. GRPO, below) with another chosen after the fact as the best. Against C1's matched lr 5e-6 and KL 0.04 reruns at step 200 (50.0% and 50.4%), every survivor is within noise: differences from −4.0 to +4.4 points, all p > 0.17. So the four surviving fixes end up where C1's two "boring" fixes ended up.

The early checkpoints don't separate the arms either. Dr. GRPO and dynamic sampling were 5–6 points above C1 GRPO s0 at step 50 (p = 0.053 and 0.036), and level with it by step 100. Overlong shaping was 4.8 points below it at step 50 (p = 0.10), with the penalty still dominating the reward (see below).

## The two collapses

![Six small panels over steps 120 to 199 for C1 GRPO seed 0 (dark gray), GRPO with two minibatches (orange), dynamic sampling (blue), Dr. GRPO (yellow), and clip-higher, GSPO and overlong shaping (light gray). Training accuracy: dynamic sampling falls from about 0.7 to near 0 between steps 155 and 161, two minibatches slides from about 0.6 at step 150 to near 0 by step 175, C1 GRPO falls between 165 and 170; the others stay around 0.6. Mismatch: the three collapsing runs rise from about 0.03 to about 1, two minibatches first, from step 146; Dr. GRPO climbs slowly from 0.03 to 0.17 in the last 30 steps. Gradient norm: rises in the collapsing runs, up to about 10 for dynamic sampling; Dr. GRPO's is about 0.05 throughout because of its different loss scale. Entropy proxy: rises from below 0.1 to between 1 and 8 in the collapsing runs; Dr. GRPO rises to 0.24 by step 199. Truncation and mean response length rise in the collapsing runs, to above 90% and about 370 tokens for dynamic sampling](/images/rl-c2/collapse.png)

**Two minibatches (mb2).** The mismatch between rollout and trainer log-probs (defined in C1, averaged over trained tokens) stayed at 0.026–0.043 through steps 120–145. It then rose to 0.048 at step 146, 0.10 at step 149, 0.19 at step 152 and 0.34 at step 160. The first update's gradient norm crept up, from a mean of 0.41 in steps 100–124 to 0.51 in steps 140–149, then reached 1.0 at step 152 and 1.9 at step 158. The second update's norm (before clipping to 1.0) spiked earlier and harder: 1.5 at step 146, 41 at step 150, and over 1,000 at several steps after 163. Training accuracy averaged 0.62 in steps 140–149, then slid: 0.50 at step 152, 0.39 at step 158, 0.18 at step 168, and below 0.07 from step 174. The entropy proxy went from 0.064 (mean of steps 140–149) to 0.28 at step 160 and 1.08 at step 174. Truncation went from under 1% to 47% at step 174. The decay was already visible in the step-150 eval: 40.8%, 7.6 points below its own step 100 (p = 0.018) and 13.2 points below C1 GRPO s0 at step 150 (p < 0.001). It collapsed more slowly than C1, over about 28 steps from the first mismatch rise to near-zero reward, against about 12 for C1.

**Dynamic sampling.** This collapse was almost a copy of C1's, about 8 steps earlier. The mismatch was 0.03–0.04 until step 150, then 0.052 at step 152, 0.097 at 154, 0.31 at 156, 0.93 at 159 and 1.25 at 160. The gradient norm went from 0.41–0.49 (steps 145–153) to 0.85 at step 155, 1.7 at 156, 3.2 at 158 and 5.3 at 160. Training accuracy was still 0.70 at step 155, then fell to 0.42 at step 158, 0.10 at 160 and 0.016 at 162. Then the entropy proxy blew up, from 0.073 at step 155 to 1.34 at step 164 and 8.1 at step 192. Responses ran to the cap: 9% truncated at step 160, 51% at 165 and 92% at 172. Once the policy was broken, dynamic sampling had nothing to keep. After two rounds of 32 prompts it found 24 informative groups at step 160, 12 at step 161, at most 7 from step 162 on, and none at steps 175, 176 and 181.

**Same signature as C1.** In C1 GRPO s0 the mismatch went from 0.044 (step 159) to 0.20 (step 164), the gradient norm jumped to 2.24 at step 165, and the reward fell at step 166. Entropy, truncation and length exploded after that. In all three collapses, the mismatch rises before the reward falls. In dynamic sampling and C1 it leads the gradient norm by a few steps, and in mb2 the two rise together. In all three, entropy and length blow up as the reward falls or after. Before step 150, the three collapsed runs were also the sharpest: mean entropy proxy in steps 140–149 was 0.064 (mb2), 0.071 (dynamic sampling) and 0.080 (C1 GRPO s0), against 0.085–0.109 for the four survivors. That matches C1's observation. With three collapses and four survivors it's a correlation, not a mechanism, and C1's matched lr 5e-6 rerun dipped to 0.083 at its sharpest single step (its steps 140–149 mean was 0.134) without collapsing.

**Two survivors were drifting at step 200.** Dr. GRPO's mismatch climbed steadily from 0.030 (steps 160–169) to 0.169 at step 199, and its entropy proxy from 0.084 to 0.24, while training accuracy stayed near 0.6. That's the same early pattern as C1 GRPO s0 between steps 159 and 164, only slower, and its eval fell from 52.8% at step 100 to 46.4% at step 200 (p = 0.056). Clip-higher's mismatch rose less, from 0.022 (steps 140–149) to a peak of 0.095 at step 193, and its second-update gradient norm hit 4.2 at step 195. GSPO (mismatch at most 0.018 in the whole run) and overlong shaping (at most 0.037) showed none of this. I can't tell whether Dr. GRPO or clip-higher would have collapsed with more steps.

## Did the clip fire?

![Fraction of trained tokens clipped per step, 5-step mean, log scale, for the three two-minibatch runs. GSPO, counting all tokens of clipped responses with a range of 3e-4 and 4e-4, stays between about 0.17 and 0.26 the whole run. Plain GRPO with two minibatches and epsilon 0.2 rises from about 0.0005 to 0.005 by step 145, then to 0.02 to 0.08 during its collapse. Clip-higher with 0.2 and 0.28 rises from about 0.0003 to about 0.003](/images/rl-c2/clip.png)

**Token clipping barely fired.** With one off-policy half-batch at lr 1e-5, the token ratios hardly leave $[0.8, 1.2]$. Over steps 0–149, mb2 clipped 0.27% of trained tokens on average (at most 1.2% in any step). The clip-higher run clipped 0.13% (at most 0.41%). Clip-higher only changes tokens whose ratio lands between 1.2 and 1.28 with a positive advantage, a subset of those few. So whatever kept the clip-higher run alive, it wasn't clip-higher doing what DAPO designed it to do, which is to let rare tokens rise faster and keep entropy up. This run tells us nothing about that mechanism.

Here's how small the difference between the two runs was. At step 0 both sampled identical responses. mb2 clipped 0.075% of tokens and clip-higher 0.026%. The first update's gradient norm was 0.128288 in one and 0.128280 in the other. It agrees to five digits but not six, so even the GPU arithmetic wasn't bit-identical between runs. From step 1 on their samples differed (training reward 0.312 against 0.324). One run ended at 0.4% and the other at 54.4%.

**GSPO's clip fired a lot.** With a range of $3 \times 10^{-4}$ below and $4 \times 10^{-4}$ above, 8.7–32.7% of trained tokens per step belonged to clipped responses (mean 20.9% over steps 0–149), from step 0 on. At step 0, the first update's gradient norm matched mb2's to five digits (0.128283), so the on-policy half was essentially unclipped. That puts nearly all the clipping in the off-policy half, at roughly 40% of its tokens. So the GSPO arm really did train differently: it dropped the gradient of a large share of each off-policy half-batch. Whether that kept it alive, the one seed can't say. It had the lowest mismatch of any run (at most 0.018), and lower gradient norms than mb2 and clip-higher from step 50 on. Fewer effective updates per batch is one plain explanation, and it isn't specific to sequence-level ratios.

## Response length

![Six small panels of response length over training, 10-step means, for right answers (blue) and wrong answers (orange), with the 384-token cap dotted. In every run wrong answers are longer than right ones by roughly 30 to 70 tokens. In Dr. GRPO both shrink, wrong from about 323 to 193 tokens and right from 254 to 158. In plain GRPO with two minibatches both shrink until the collapse at step 150 (not shown after). Clip-higher and GSPO stay near 290 wrong and 235 right after step 50. Overlong shaping cuts both quickly in the first 50 steps, to about 220 and 185. Dynamic sampling, measured on trained groups only, shrinks both until its collapse](/images/rl-c2/length.png)

**Dr. GRPO.** The claim is that 1/|y| normalization lets wrong answers grow long. In this setup wrong answers didn't grow in any run, so there was nothing for Dr. GRPO to fix. Response length fell in C1's GRPO (both seeds) and RLOO runs too, from about 298 tokens in the first 10 steps to 212–228 by steps 125–149. C1 didn't log length separately for right and wrong answers, but the two-minibatch GRPO baseline, which keeps 1/|y|, did. Its wrong answers shrank from 322 tokens (steps 0–9) to 205 (steps 125–149).

| Mean length (tokens) | Steps 0–9, right / wrong | 75–99 | 125–149 | 175–199 |
|---|---|---|---|---|
| Dr. GRPO | 254 / 323 | 207 / 258 | 193 / 242 | 158 / 193 |
| mb2 (GRPO, keeps 1/length) | 255 / 322 | 203 / 255 | 169 / 205 | (collapsed) |
| Clip-higher | 254 / 322 | 233 / 291 | 233 / 297 | 230 / 286 |
| GSPO | 254 / 322 | 234 / 284 | 231 / 288 | 240 / 291 |
| Overlong shaping | 253 / 317 | 185 / 223 | 175 / 208 | 158 / 193 |

Over all responses, Dr. GRPO tracked C1 GRPO s0 closely: 254 against 253 tokens in steps 50–74, and 209 against 212 in steps 125–149. It ran about 20 tokens shorter in steps 75–124. At the end it was the shortest run (172 tokens in steps 175–199, against 242 for C1 RLOO and 216 for C1 GRPO seed 1). It also truncated less than C1's surviving runs (1.1% in steps 175–199, against 5.8% for RLOO and 2.8% for GRPO seed 1). Wrong answers stayed longer than right ones in every run. Part of that is mechanical: truncated answers are always wrong. On accuracy, Dr. GRPO was indistinguishable from C1 RLOO s0 at every checkpoint (differences −2.4 to +4.8 points, all p ≥ 0.058). That comparison isolates the aggregation change. At this length budget, removing 1/|y| changed little that I can measure.

**Overlong shaping.** This one did what it's designed to do, quickly. Both runs started at 25.7–26.8% truncated in steps 0–9. Truncation then fell much faster than in plain GRPO:

| Truncated (% of responses) | Steps 0–24 | 25–49 | 50–74 | 100–124 | 125–149 |
|---|---|---|---|---|---|
| C1 GRPO s0 | 22.4 | 12.4 | 9.6 | 6.7 | 3.8 |
| Overlong shaping | 16.1 | 2.9 | 1.5 | 1.4 | 0.7 |

Mean length in steps 25–49 was 205 tokens against 268. The penalty averaged −0.33 per response in steps 0–9, −0.05 in steps 25–49 and −0.02 after step 50. Early on it also made most groups informative: an all-wrong group with different lengths now has different rewards. In steps 0–24 only 9% of groups had zero advantage, against 31% for C1, and the run trained on 230 of 256 responses per step instead of 177. Training accuracy wasn't hurt (0.51 against 0.52 in steps 25–49). The step-50 eval was the lowest of all runs, 40.0%, but within noise of both base (p = 0.35) and C1 GRPO s0 at step 50 (p = 0.10). After that it matched the others. With a 384-token cap the soft zone is only 320–384 tokens, much tighter than in DAPO's long-context setting.

## Dynamic sampling is confounded

Dynamic sampling never filled 32 groups from one round of 32 prompts, so it always ran two rounds: 512 samples per step, 102,400 in all, twice the others' budget. It drew 12,800 prompts from a 7,473-problem training set. The other runs use 6,400 problems once each. From step 116 on it re-sampled problems it had first seen about 117 steps earlier, and its collapse at steps 156–161 came during that repeat stretch. In 21 of the first 150 steps, two rounds still left it short of 32 informative groups (never fewer than 28). It also took 3.90 hours against 2.22 for C1 GRPO s0.

So it differs from plain GRPO in samples per step, prompts per step, prompt repetition and, from step 0, the random stream. Per step it led early (50.8% at step 50, 6.0 points above C1 GRPO s0, p = 0.036). Per sampled response it didn't: at 25,600 samples, its step 50 against C1 GRPO s0's step 100 is +2.8 points (p = 0.44). Then it collapsed anyway. Removing zero-advantage groups means a step trains on up to 256 responses with nonzero advantage (253 on average in steps 0–149), where plain GRPO trains on about 130–180. That makes every update count for more, and I have no evidence either way on whether that hastened the collapse.

## What one seed can and can't show

- **A collapse under a fix is informative.** Dynamic sampling alone doesn't prevent this collapse, and neither does splitting the batch into two minibatches. Mb2 collapsed earlier and more gradually than plain GRPO, and its step-150 checkpoint was already 13.2 points worse (p < 0.001).
- **A survival is weak evidence.** Plain GRPO survived seed 1 in C1, and both matched C1 reruns (lr 5e-6, KL 0.04) survived seed 0. All six arms here sampled identically at step 0 and differently from step 1 on. Two arms whose step-0 updates differed on a fraction of a percent of tokens (mb2 and clip-higher) ended at 0.4% and 54.4%. So "any perturbation moves the run off the collapse path" fits these results as well as "the fix prevents collapse" does. Telling them apart needs a perturbation control, plain GRPO seed 0 with a harmless change to the random stream, and more seeds per arm.
- **Mechanisms that didn't engage can't take credit.** Clip-higher's clip fired on about 0.1% of tokens. Dr. GRPO's length fix targets wrong-answer growth that didn't happen here.
- **No ranking.** The survivors are within noise of each other, except one pair that doesn't survive correction, and within noise of C1's matched lr and KL reruns.
- **No claim about ceilings or efficiency at scale.** ScaleRL (Khatri et al., 2025) and the DAPO and GSPO papers make claims about long runs with large models. These runs are 200 steps of a 0.5B model on GSM8K, nowhere near a ceiling, with one seed per arm. They neither confirm nor contradict those papers.

## What I take from this

- The collapse in C1 wasn't a fluke of one algorithm. Three runs, under three different configurations, broke down the same way: mismatch and gradient norm rose first, then the reward fell, and entropy and length blew up as it did. Watching the rollout/trainer mismatch would have flagged all three a few steps before the reward fell. Dr. GRPO's slow mismatch climb at the end would have triggered the same alarm.
- Of the mechanisms tested, overlong shaping had the clearest measurable effect, on truncation and length. GSPO's tight clip clearly engaged. Clip-higher's didn't, at this off-policyness.
- None of the four survivors ended clearly better than the plain fixes from C1, half the learning rate or a small KL penalty.
- The next experiment should be about variance rather than more fixes: three seeds of plain GRPO plus a perturbation control, then any fix that still looks interesting, on the same seeds.

## Limitations

- One seed per arm, 250 test items, evals every 50 steps.
- Clip-higher and GSPO were tested at one off-policy half-batch and lr 1e-5. That's far less off-policy than the papers' settings.
- The Dr. GRPO arm changes both the advantage and the aggregation. Its split relies on C1 RLOO s0 as the "no std" cell, which is equivalent up to scale, not identical.
- Dynamic sampling is confounded with sample count, prompt count and prompt repetition.
- The token-level loss on its own (DAPO's `--agg token` with GRPO's std) is implemented but wasn't run.
- C1 didn't log length for right and wrong answers separately, so the length comparison for 1/|y| uses the two-minibatch GRPO run.

**Next:** [keeping RL stable: KL penalties, entropy, and the k1/k2/k3 KL estimators](/2026/11/01/kl-entropy-keeping-grpo-stable/).

## References

- Liu, Z., et al. (2025). Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO). [arXiv:2503.20783](https://arxiv.org/abs/2503.20783)
- Yu, Q., et al. (2025). DAPO: An Open-Source LLM Reinforcement Learning System at Scale. [arXiv:2503.14476](https://arxiv.org/abs/2503.14476)
- Zheng, C., et al. (2025). Group Sequence Policy Optimization. [arXiv:2507.18071](https://arxiv.org/abs/2507.18071)
- Khatri, D., et al. (2025). The Art of Scaling Reinforcement Learning Compute for LLMs (ScaleRL). [arXiv:2510.13786](https://arxiv.org/abs/2510.13786)
- Shao, Z., et al. (2024). DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (introduces GRPO). [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)
- Schulman, J., et al. (2017). Proximal Policy Optimization Algorithms. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
- Cobbe, K., et al. (2021). Training Verifiers to Solve Math Word Problems (GSM8K). [arXiv:2110.14168](https://arxiv.org/abs/2110.14168)
