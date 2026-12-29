---
title: "The KL Penalty That Does Nothing: k1, k2, k3 and Entropy Bonuses in GRPO"
date: 2026-11-01 10:00:00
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

My plain GRPO run went from 52.0% on GSM8K at step 150 to 0.4% at step 200. I rewound it to a checkpoint just before the fall and tried the two usual fixes: a KL penalty that pulls the policy back toward the base model, and an entropy bonus that keeps it from getting too confident.

With two of the three standard KL estimators in the loss, the run held together. With the third one, k1, it collapsed just like doing nothing. That's odd at first, because k1 is an unbiased estimate of exactly the KL I was penalizing. The explanation is short, and it applies to any trainer that puts sampled k1 in its loss.

<!-- more -->

## Why an unbiased KL estimate can give you zero gradient

A KL penalty needs $\mathrm{KL}(\pi_\theta \Vert \pi_{\text{ref}})$. Computing it exactly means a sum over the 152k-token vocabulary at every position, so in practice you estimate it from the tokens you sampled. With $d = \log \pi_{\text{ref}}(y_t) - \log \pi_\theta(y_t)$ for a sampled token $y_t \sim \pi_\theta$, the three estimators from [Schulman's note](http://joschu.net/blog/kl-approx.html) are:

<div>
$$
k_1 = -d, \qquad k_2 = \tfrac{1}{2} d^2, \qquad k_3 = e^{d} - 1 - d
$$
</div>

That only says how well each formula estimates the KL *value*. A penalty works through its *gradient*: you add $\beta k$ to the loss and backpropagate with the sampled tokens held fixed. At one position, given the prefix, with tokens sampled from the current policy, the three come apart ([Tang & Munos, 2025](https://arxiv.org/abs/2506.09477)):

| Estimator | As an estimate of the KL value | Expected gradient as a loss term |
|---|---|---|
| k1 | unbiased, noisy, can be negative | zero |
| k2 | biased, low variance | gradient of $\mathrm{KL}(\pi_\theta \Vert \pi_{\text{ref}})$, the reverse KL in the objective |
| k3 | unbiased, never negative, low variance near the reference | gradient of $\mathrm{KL}(\pi_{\text{ref}} \Vert \pi_\theta)$, the forward KL |

The gradient of k1 is the score function, $\nabla \log \pi_\theta(y_t)$, and the expected score is zero. As a loss term it adds noise and no pull toward the reference. GRPO's paper uses k3, which punishes the policy for ruling out tokens the base model likes. These are per-token gradients. The sequence-level KL also depends on which prefixes get sampled, and a loss term drops that part. `lab/rl_check.py` checks all three by enumeration on a toy distribution.

k1 does give a KL gradient in the reward. Subtract $\beta \sum_t k_{1,t}$ from each response's advantage, and the policy gradient turns it into a KL gradient over the whole response. In its textbook form that gradient is unbiased. My GRPO version centres the penalty on the group mean and averages each response over its length, so it is no longer an unbiased estimate of that gradient.

## Eight branches from the same checkpoint

The setup is the one from [C1](/2026/09/06/reinforce-rloo-grpo-gsm8k/): Qwen2.5-0.5B-Instruct with LoRA, GSM8K with a 0/1 reward, 32 prompts × 8 samples per step, lr 1e-5, and a 250-item test set on which the base model scores 43.2%. In [C2](/2026/10/04/fixing-grpo-drgrpo-dapo-gspo/) every fix changed the run from step 1, and C1's correction showed that training at this size isn't even bit-reproducible. A different sampling seed might have saved a run on its own.

So I reran plain GRPO seed 0, saving a checkpoint every 5 steps. Its rollout/trainer mismatch passed 0.1 at step 161, and a rule fixed before the run picked the checkpoint at step 145. Eight branches ran from there to step 200 with the same weights, optimizer state and prompts. Three are controls. One has no change, so it differs only by GPU arithmetic noise. The other two use a different sampling seed. If the controls collapse too, small changes alone probably won't save this checkpoint, and an arm that survives tells us something. The other five each change one thing, listed in the table. The KL arms use β = 0.04, C1's value. The entropy coefficient is 0.005, about 10% of the surrogate's gradient norm by my measurement. A ninth run used the entropy bonus from step 0.

## Only k2 and k3 stayed stable

![Three panels of training accuracy from step 140 to 199. Left, controls: the plain rerun, the no-change branch and sample seed 2 all fall from about 0.6 to near zero between steps 166 and 176; sample seed 1 falls at step 175, stays near zero until step 188, then jumps back to about 0.7. Middle, KL in the loss: k2 and k3 stay between 0.4 and 0.75 throughout; k1 falls to zero at step 159, jumps back at step 176, dips to near zero around step 190 and ends near 0.5. Right: k1 in the reward holds until step 183 and then falls to below 0.1; the entropy bonus falls at step 169 like the no-change control](/images/kl-entropy-keeping-grpo-stable/branches.png)

| Run (GRPO seed 0) | GSM8K step 150 | Step 200 | Train accuracy first < 0.3 |
|---|---|---|---|
| Plain rerun, no branch | 52.0 | 0.4 | step 172 |
| *Branches from step 145:* | | | |
| No change | 50.8 | 0.4 | 169 |
| Sample seed 1 | 47.2 | 51.6 | 175 (recovered at 189) |
| Sample seed 2 | 46.8 | 0.8 | 172 |
| k3 in loss | 54.8 | 45.6 | never (min 0.406) |
| k2 in loss | 50.0 | 46.8 | never (min 0.449) |
| k1 in loss | 50.0 | 39.6 | 159 (recovered at 176) |
| k1 in reward | 49.2 | 5.2 | 186 |
| Entropy bonus 0.005 | 46.8 | 0.0 | 169 |
| *From step 0:* | | | |
| Entropy bonus 0.005 | 50.8 | 0.0 | 175 |

GSM8K accuracy (%) on 250 test items, greedy. The base model scores 43.2, and one score has a standard error of about 3.1 points. The last column is the first step after 145 at which training accuracy fell below 0.3, which is what I call a collapse here. Training accuracy is the fraction of the step's 256 samples that were right, roughly 0.4–0.75 before a collapse. At step 200, the only arms that differ from the base model under a Bonferroni correction for eight paired McNemar tests are the ones still collapsed.

All three controls collapsed. No change and sample seed 2 stayed near zero. Sample seed 1 sat near zero for about a dozen steps, then came back within one update and finished at 51.6%, the best score at step 200. k1 in the loss also collapsed, as you'd expect from a term with no expected pull, though one run can't show it had no effect. It went first, at step 159, and it also recovered later. Its final 39.6% hides two sharp drops in training accuracy. k1 in the reward held out longest of the collapsing arms, until step 186, and ended at 5.2%.

Only k2 and k3 stayed above 0.3 training accuracy the whole way. That didn't buy accuracy. At step 200 they score 46.8% and 45.6%. Neither shows a statistically clear gain over the base model (paired McNemar p = 0.29 and 0.53), and both sit 5–6.5 points under the parent run's 52.0% at step 150, not a clear difference either. The evaluation doesn't resolve a difference between the two.

## What happened to the KL penalty

![Two log-scale panels from step 145 to 199. Left, exact per-token KL to the base model: all runs start at 0.14; k3 in the loss falls steadily to about 0.017 and k2 in the loss to about 0.045; k1 in the reward falls to about 0.075 by step 176 and then rises to about 1 during its collapse; the no-change and seed-2 controls and the entropy bonus rise to between 1 and 3, k1 in the loss peaks at 2.1 at step 160, and the recovered seed-1 control drops back to about 0.2. Right, policy entropy: k3 rises from 0.07 to about 0.3 and k2 to about 0.17; the entropy bonus tracks the controls until step 163, then rises to about 10.6 nats; k1 in the loss reaches 10 nats at step 170, drops to 0.13 at step 176 and rises again](/images/kl-entropy-keeping-grpo-stable/kl_entropy.png)

Every branch logged the exact KL (full vocabulary, at each sampled position) next to the estimators. At step 145 the policy was already 0.136 nats per token from the base model, about 34 per response. k3 pulled that down to 0.017 by step 199 and k2 to 0.044. Both raised entropy, from 0.07 to 0.29 (k3) and 0.17 (k2) over the last ten steps. That ordering fits k3's mode-covering pull, though it's one run each.

k3 got there the hard way. Its gradient norm was 3.9 on the first update and spiked to 48.7 on the fourth, against about 0.2 for the plain loss, so the clipped gradient was almost all KL. The cause is k3's exponential tail. When the policy has nearly ruled out a token the base model likes, $e^d$ explodes. Across steps 145–155 of the no-change branch, the average within-step standard deviation of the token-level error was 106 for k3 and 0.44 for k1. During the collapse, k3's mean reached 1.7 billion per token at step 168. That tail produces extreme estimates even on-policy. Once the sampler and trainer disagree, the unbiasedness guarantee is gone as well.

Applied at step 145, the entropy bonus barely changed average policy entropy over the next 15 steps: 0.082 nats against 0.078 without it. After the run broke, the bonus pushed entropy to 10.4 nats in steps 190–199. A uniform distribution over the vocabulary has 11.9.

## Would an earlier entropy bonus help?

![Two panels over steps 0 to 199 for the plain rerun (gray), the entropy-bonus run from step 0 (orange) and C1's run with k3 KL at 0.04 from step 0 (blue). Training accuracy: plain collapses at about step 170, the entropy run a few steps later, the KL run stays near 0.5 to 0.6. Entropy proxy: plain falls from 0.4 to about 0.08, the entropy run levels near 0.17 to 0.2, the KL run near 0.25; both collapsing runs jump above 1 at the end](/images/kl-entropy-keeping-grpo-stable/from_scratch.png)

To rule out "too late", I also ran the bonus from step 0. Its entropy proxy, the mean −log p of the sampled tokens, was 0.173 over steps 140–149, more than twice the plain rerun's 0.077. It collapsed anyway. Training accuracy fell below 0.3 at step 175, against 172 for plain, and GSM8K hit 0.0% at step 200. Doubling entropy didn't prevent collapse, while C1's lr 5e-6 run survived with an entropy proxy of 0.134.

In all eight collapses, the mismatch crossed 0.1 three to eleven steps before training accuracy fell below 0.3, as in C1's GRPO collapse and both of C2's. Mismatch is averaged over the responses used for training. The KL and entropy runs train on zero-advantage groups that the plain loss skips, so their absolute mismatch levels aren't strictly comparable with the controls'.

## What I'd change in a GRPO trainer

Check how the KL penalty enters the loss. If your trainer backpropagates through sampled k1 values, look at the gradient. Under on-policy sampling at a fixed prefix, its expectation is zero. Use k2 or k3 in the loss, or k1 in the reward (in my one run that still collapsed, just later than the controls). Watch the rollout/trainer mismatch next to training accuracy, and keep the full curves. One of my controls spent a dozen steps near zero and still finished as the best run at step 200; a single final eval would have called it healthy.

I only tested one checkpoint from one training seed, with one run and one coefficient per branch. The two stable KL runs are suggestive, not a rate, and training at this size isn't bit-reproducible either. I added the penalty when the KL was already large, which isn't how it's normally used.

**Next:** sharpening vs expansion. Is RL teaching the model to solve problems it couldn't solve before, or making it more likely to pick a solution it could already sample? Comparing pass@k before and after training should separate the two.

## References

- Schulman, J. (2020). Approximating KL Divergence. [joschu.net/blog/kl-approx.html](http://joschu.net/blog/kl-approx.html)
- Tang, Y., & Munos, R. (2025). On a few pitfalls in KL divergence gradient estimation for RL. [arXiv:2506.09477](https://arxiv.org/abs/2506.09477)
- Shao, Z., et al. (2024). DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (introduces GRPO). [arXiv:2402.03300](https://arxiv.org/abs/2402.03300)
- Cobbe, K., et al. (2021). Training Verifiers to Solve Math Word Problems (GSM8K). [arXiv:2110.14168](https://arxiv.org/abs/2110.14168)
