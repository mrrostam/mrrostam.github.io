---
title: "REINFORCE vs RLOO vs GRPO on GSM8K: How a 54% Run Fell to Zero"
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

At step 150, my GRPO run scored 54.0% on a 250-item GSM8K test set, up from 43.2% for the base model. At step 200 it scored 0.0%. The same recipe with a different seed finished at 51.2%.

I had set out to answer a simpler question: with a reward as plain as "did it get the number right?", how much does the choice of baseline matter? I wrote REINFORCE, RLOO and GRPO from scratch in one file and gave each the same budget. My data can't answer that. The collapse turned out to be the more useful result.

<!-- more -->

## One reward, three ways to assign credit

Policy gradient methods sample a few responses, push up the log-probabilities of the ones that did better than expected, and push down the rest. "Better than expected" is the advantage $A_i$: the reward minus a baseline. A good baseline makes the estimate less noisy without changing what it aims at.

My code writes the loss as a PPO-style clipped surrogate, but I take one optimizer step per batch. The "old" log-probs are then the trainer's own, detached, so every probability ratio is exactly 1 and the clip never fires. What's left is a length-normalized policy gradient over the $N = 256$ responses in a step:

<div>
$$
\nabla_\theta \mathcal{L} = -\frac{1}{N} \sum_{i} \frac{A_i}{|y_i|} \sum_{t} \nabla_\theta \log \pi_\theta(y_{i,t} \mid x_i, y_{i,<t})
$$
</div>

Each response's tokens are averaged first, then the responses. That's the original GRPO averaging. The [next post](/2026/10/04/fixing-grpo-drgrpo-dapo-gspo/) changes it.

The three methods differ only in $A_i$. Write $r_{p,j}$ for the reward of sample $j$ of prompt $p$, with $G = 8$ samples per prompt.

**REINFORCE** uses one running baseline for every prompt, an exponential moving average of the batch mean reward $\bar{r}_s$, taken from before this step's update:

<div>
$$
A_{p,j} = r_{p,j} - b_{s-1}, \qquad b_s = 0.9 b_{s-1} + 0.1 \bar{r}_s, \qquad b_{-1} = \bar{r}_0
$$
</div>

**RLOO** uses the mean reward of the *other* $G - 1$ samples of the same prompt:

<div>
$$
A_{p,j} = r_{p,j} - \frac{1}{G-1} \sum_{k \ne j} r_{p,k} = \frac{G}{G-1}\left( r_{p,j} - \bar{r}_p \right)
$$
</div>

The baseline doesn't depend on the sample it's subtracted from, which is the usual argument for an unbiased gradient. The division by response length above bends that argument a little, since length depends on the sample.

**GRPO** centers by the group mean and divides by the group's standard deviation (PyTorch's default, with $G - 1$ in the denominator):

<div>
$$
A_{p,j} = \frac{r_{p,j} - \bar{r}_p}{\sigma_p + 10^{-4}}
$$
</div>

So RLOO and GRPO differ only in scale, and the scale depends on the group. Take a prompt where one of 8 samples is right. RLOO gives that answer an advantage of 1.0. GRPO gives it 2.47. With 0/1 rewards the GRPO/RLOO ratio is $(G-1)/(G \sigma_p)$, which for $G = 8$ is smallest, 1.64, when half the group is right. Relative to RLOO, GRPO puts the most weight on prompts the model almost never or almost always solves.

In both group methods, a group whose samples all got the same reward has zero advantage. With 0/1 rewards that's every all-right or all-wrong group: 35–40% of groups per step before step 160 in the plain runs. With no KL term those responses contribute no gradient, so the trainer skips them and trains on about 155 responses per step. REINFORCE's single baseline almost never gives exactly zero, so it trains on all 256.

## The experiment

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

All runs saw the same prompts in the same order. I used the 0.5B model instead of the 1.5B from earlier posts for cost: each run took 2.2 to 4.0 hours on my laptop GPU. The code is `lab/rollout.py` (batched sampling), `lab/rl.py` (the algorithms and training loop) and `lab/rl_check.py` (hand-computed checks of the advantages and the loss).

## Three runs gained about ten points

![GSM8K accuracy at steps 0, 50, 100, 150 and 200 for four runs. The base model scores 43.2%, with a band of plus or minus one binomial standard error, 3.1 points. GRPO seed 0 reaches 54.0% at step 150 and falls to 0.0% at step 200. REINFORCE seed 0 peaks at 48.8% at step 100 and also ends at 0.0%. RLOO seed 0 peaks at 53.6% at step 150 and ends at 48.4%. GRPO seed 1 peaks at 53.6% at step 100 and ends at 51.2%](/images/rl-c1/accuracy.png)

GRPO seed 0, RLOO seed 0 and GRPO seed 1 each peaked around 54%, about ten points above base. REINFORCE peaked at 48.8%. Then GRPO seed 0 and REINFORCE seed 0 both ended at 0.0%. Evals only ran every 50 steps, but the training reward shows when it happened: both fell from about 0.6 to near 0 between steps 165 and 172.

With 250 items, one score has a standard error of about 3.1 points, so I compare checkpoints on the same items, as in the [error bars post](/2026/06/14/error-bars-small-eval-sets/): a paired bootstrap for the interval and an exact McNemar test on the items where two models disagree.

![Accuracy minus base, in points, with paired 95% bootstrap intervals, for six runs at steps 50, 100, 150 and 200: the four main runs and the first, unmatched KL and lr 5e-6 reruns of GRPO seed 0. Filled dots mark McNemar p below 0.05. At step 50 no run differs from base. GRPO seed 1 is above base at steps 100, 150 and 200. GRPO seed 0 and RLOO seed 0 are above base at step 150, and RLOO also at step 100. The lr 5e-6 run is above base at step 150 only. REINFORCE and the KL run never clearly beat base](/images/rl-c1/paired-vs-base.png)

RLOO at step 150 beat base by 10.4 points (paired 95% CI [+4.4, +16.4]). Those best checkpoints were picked after the fact, though, and the figure holds 24 tests: six runs, including the first two reruns described below, at four checkpoints each. With a Bonferroni threshold of 0.05/24 ≈ 0.00208, RLOO at step 150 (p = 0.0013) and GRPO seed 1 at step 100 (p = 0.0019) pass. GRPO seed 0 at step 150 (p = 0.0021) just misses. At step 200, only GRPO seed 1 is above base at p < 0.05 among these six runs (p = 0.029), and that doesn't survive the correction. I read this as "RL helped at some point in these runs", not as an effect size.

The methods can't be ranked. RLOO minus GRPO seed 0 at step 150 is −0.4 points, CI [−6.4, +5.6]. The two GRPO seeds differ from each other at step 100 by 5.6 points (p = 0.08), more than RLOO differs from either. With one RLOO seed and two GRPO seeds, I can't separate the method from the seed. RLOO did beat REINFORCE at step 150 by 8.4 points (p = 0.006), but that's one seed each and one comparison out of several.

## What happened at step 165?

![Six small panels over steps 130 to 199 for GRPO seed 0, REINFORCE seed 0, RLOO seed 0 and GRPO seed 1. Training reward: both seed-0 GRPO and REINFORCE runs fall from about 0.6 to near 0 between steps 165 and 172, while RLOO and GRPO seed 1 stay around 0.6 to 0.7. Truncation: REINFORCE responses reach the 384-token cap almost 100% of the time, GRPO about 60 to 90%. Entropy: GRPO seed 0 rises from about 0.08 to about 7, REINFORCE stays near 0.1 until about step 178 and then rises. Mismatch: GRPO seed 0 rises from 0.04 at step 158 to about 1.4, REINFORCE from about 0.02 to about 0.47; the survivors stay near 0.02 to 0.03. Gradient norm spikes to about 4 for GRPO and stays near 2 to 3 for REINFORCE. Logged KL to the base model jumps from mostly below 1 to between about 3 and 3.5 billion](/images/rl-c1/collapse.png)

Two diagnostics in that figure need a definition. The **entropy proxy** is the mean $-\log \pi(y_t)$ of the sampled tokens. Its expectation is the per-token entropy. It starts at about 0.40 and falls as the policy sharpens.

The **rollout/trainer mismatch** comes from computing the same log-probabilities two ways. For speed, the sampler folds the LoRA update into the base weights in bf16 and decodes token by token with a KV cache. The trainer runs the unmerged LoRA model on the full sequence with gradient checkpointing. The mismatch is the mean absolute difference between the two log-probs of each sampled token. In exact arithmetic it would be 0, and at the start it's about 0.011. The trainer's ratio is still exactly 1, because it compares the trainer with itself. A large mismatch means the samples didn't come from the policy being updated, and nothing in the code corrects for that.

Before step 165, the two runs that would collapse were the sharpest. Their entropy proxy reached 0.068 (GRPO seed 0) and 0.071 (REINFORCE), against 0.094 and 0.093 for RLOO and GRPO seed 1.

GRPO started drifting before its reward fell. Its mismatch went from 0.044 at step 159 to 0.086 at step 162 and 0.20 at step 164, while training reward was still 0.68. At step 165 the gradient norm jumped from 0.36 to 2.24. At step 166 the mismatch hit 0.74 and the reward dropped to 0.36. After that the policy lost its sharpness: the entropy proxy passed 1 by step 172 and reached 6.8 by step 199.

REINFORCE failed differently. Its mismatch crept from 0.017 at step 140 to 0.032 at step 164, but the large rise, to 0.47, came with the collapse. Instead, its responses stopped ending: 7% hit the 384-token cap at step 160, 43% at step 166, 95% at step 172, and every one of the 256 at steps 175–178. The entropy proxy stayed near 0.1 until about step 178.

I generated two greedy answers from each final checkpoint to see what 0% looks like. GRPO seed 0 writes scattered function words and then whitespace: `of each's ( since he was's to ____ is` followed by blank lines. REINFORCE starts an answer and then repeats `=` with tokens from other languages mixed in: `So Carmen是是和是是是 = so =是 = = = = = …`.

The logged k3 estimate of KL to the base model hit 3.5 billion at step 165 in GRPO seed 0 and 9.7 million at step 180 in REINFORCE. Those numbers are dominated by a few tokens with extreme probability ratios, where the policy had pushed a token far below the base model's probability. The estimate was spiky even in RLOO, which never collapsed (1.7 at step 140).

So did the sampler and trainer drift apart and break the run? In GRPO seed 0 the mismatch rose first, and folding an ever larger LoRA update into bf16 weights is a plausible source. In REINFORCE, though, it rose with the collapse, not before. A sharper policy also makes log-probs more sensitive to small numerical differences, so the mismatch may be a symptom of low entropy. Low entropy alone wasn't enough: RLOO and GRPO seed 1 later got almost as sharp (0.077 and 0.076) without collapsing in the steps I ran. And RLOO seed 0, with the same prompts and an identical first batch of samples (reward 0.438), survived.

## Would a KL penalty or a smaller learning rate help?

I reran GRPO seed 0 twice, once with a KL penalty to the base model (β = 0.04, k3 added to the per-token loss) and once with half the learning rate (5e-6). My first pair of reruns accidentally used a generation batch of 128 instead of 256, which changed the samples from step 0. Those two are the KL and lr 5e-6 runs in the paired figure above. **Update (2026-12-14):** I reran both with the matching batch size. At step 0 they sampled the same responses with the same rewards as the collapsed run (training reward 0.438 in all three).

| GRPO seed 0 | Step 150 | Step 200 | Step 200 vs base | Max mismatch | Min entropy proxy |
|---|---|---|---|---|---|
| Plain (lr 1e-5, no KL) | 54.0 | 0.0 | | 1.37 | 0.068 |
| lr 5e-6 | 45.2 | 50.0 | +6.8, p = 0.050 | 0.034 | 0.083 |
| KL β = 0.04 | 49.2 | 50.4 | +7.2, p = 0.020 | 0.012 | 0.21 |

GSM8K accuracy (%) on 250 items. Exact McNemar against base; neither p survives a correction for the tests in this post.

Neither rerun collapsed. With the KL penalty, the mismatch never rose above 0.012. (With β > 0 every response gets a gradient, so this run averages mismatch over all 256 responses, but over the first 10 steps the two averages were the same, 0.011.) The lr 5e-6 run got nearly as sharp as the plain run, 0.083 against 0.068, without collapsing, another sign that low entropy isn't sufficient on its own. At step 200 the two fixes are indistinguishable from each other (0.4 points, p = 1.0). Neither reached the plain run's 54.0% peak.

**Correction (2026-12-18).** I first wrote that these matched reruns differed from the collapsed run only in the change. They don't. At this size the GPU arithmetic isn't bit-reproducible: even an unchanged rerun gets a step-0 gradient that differs in the fifth digit, so it samples different responses from step 1 on. Each rerun differs from the collapsed run by the change *and* by run-to-run noise, and with one run per setting I can't say the change is what kept it alive. The [KL post](/2026/11/01/kl-entropy-keeping-grpo-stable/) ran the missing control: an unchanged rerun of GRPO seed 0 from step 0 collapsed again.

## What I'd monitor next time

If I had stopped at step 150, I'd have reported a ten-point gain and missed the most interesting part. This is one model, one task, a few seeds and evals every 50 steps. Next time I'd log the mismatch and gradient norm every step, keep frequent checkpoints and roll back when either jumps. I'd add an importance-weight correction between sampler and trainer, and run at least three seeds per method before comparing methods.

**Next:** [Fixing GRPO: Dr. GRPO, DAPO, GSPO](/2026/10/04/fixing-grpo-drgrpo-dapo-gspo/) puts the published GRPO fixes through this setup on the seed that collapsed. One reached 54.4% while its baseline finished at 0.4%, even though the clip it changed fired on about 0.1% of tokens.

## References

- Williams, R. J. (1992). Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning. *Machine Learning*, 8, 229–256.
- Kool, W., van Hoof, H., & Welling, M. (2019). Buy 4 REINFORCE Samples, Get a Baseline for Free! ICLR 2019 Deep RL Meets Structured Prediction workshop.
- Ahmadian, A., et al. (2024). Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs. [arXiv:2402.14740](https://arxiv.org/abs/2402.14740)
- Shao, Z., et al. (2024). DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (introduces GRPO). [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)
- Schulman, J., et al. (2017). Proximal Policy Optimization Algorithms. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
- Schulman, J. (2020). Approximating KL Divergence. [Blog post](http://joschu.net/blog/kl-approx.html)
- Cobbe, K., et al. (2021). Training Verifiers to Solve Math Word Problems (GSM8K). [arXiv:2110.14168](https://arxiv.org/abs/2110.14168)
- Liu, Z., et al. (2025). Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO). [arXiv:2503.20783](https://arxiv.org/abs/2503.20783)
