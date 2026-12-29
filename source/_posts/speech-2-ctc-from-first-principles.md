---
title: "Speech Models, Part 2: CTC from First Principles"
date: 2025-12-09 10:00:00
mathjax: true
toc: true
tags:
  - machine-learning
  - speech
  - asr
  - ctc
  - pytorch
categories:
  - Machine Learning
---

My little speech model spelled "seven" correctly. It also emitted the "s" about 300 milliseconds before the speaker started talking.

<audio controls preload="none" src="/audio/speech2/seven-022cd682_nohash_0.mp3"></audio>

Audio: Speech Commands v2 (CC BY 4.0, Warden, 2018), clip seven/022cd682_nohash_0.wav.

To see how both can be true, I implemented Connectionist Temporal Classification (CTC; Graves et al., 2006) from scratch, checked it against brute force and PyTorch, and trained a small speller with it. CTC is the first answer to the alignment problem from [Part 0](/2025/11/08/speech-0-audio-features-alignment/): we have about 7 frames per character and no labels saying which frame belongs to which letter. CTC doesn't pick an alignment. It adds up all of them.

<!-- more -->

## How CTC spells a word

At every frame the model outputs a probability distribution over the alphabet **plus one extra symbol, the blank** (written ∅ here). A frame-level sequence of these symbols is called a *path*. Paths map to transcripts with a collapse rule $\mathcal{B}$: first merge consecutive repeated symbols, then remove blanks.

```
s s ∅ ∅ e v v ∅ e n n ∅   →  s ∅ e v ∅ e n ∅   →  seven
```

The blank lets the model say "nothing new here", and it separates genuine double letters: "hello" needs `l ∅ l`, because `l l` would merge into one "l".

The probability of a transcript $y$ is the sum over every path that collapses to it. The outputs at different frames are treated as conditionally independent given the audio $x$:

<div>
$$p(y \mid x) = \sum_{\pi \in \mathcal{B}^{-1}(y)} \prod_{t=1}^{T} p_t(\pi_t \mid x)$$
</div>

The loss is $-\log p(y \mid x)$. No alignment labels are needed.

## Adding up $10^{71}$ paths

Even tiny cases have a lot of paths. With three symbols (∅, a, b) and five frames there are $3^5 = 243$ paths, and 35 of them collapse to `ab`. A 1-second clip in this post has about 50 output frames and 27 symbols, roughly $27^{50} \approx 10^{71}$ paths. Summing them one by one is out of the question.

Start with three frames. For target `aa` the only valid path is `a ∅ a`: `a a a` collapses to a single "a", so the blank is mandatory. For target `ab` there are five: `a a b`, `a b b`, `a b ∅`, `a ∅ b` and `∅ a b`. The difference is the skip from "a" straight to "b". It's allowed when the letters differ and forbidden when they repeat.

The way out is to notice that once two paths reach the same position in the target at the same frame, their possible continuations are identical. So we only need to track the total probability of reaching each position, not every path.

**Extended label sequence.** Insert a blank between every label and at both ends. For a target of $U$ labels, "cat" ($U = 3$) becomes $l^{\prime} =$ `∅ c ∅ a ∅ t ∅`, with $S = 2U + 1$ states. Every valid path walks through $l^{\prime}$ from left to right.

**Forward variable.** $\alpha_t(s)$ is the total probability of all path prefixes that are in state $s$ at frame $t$. At each frame a path can **stay** in the same state, **step** to the next one, or **skip** over a blank to the next label, which is allowed only when that label differs from the current one (the `aa` case above):

<div>
$$\alpha_t(s) = p_t(l^{\prime}_s) \Big[\alpha_{t-1}(s) + \alpha_{t-1}(s-1) + \mathbb{1}[\text{skip ok}] \alpha_{t-1}(s-2)\Big]$$
</div>

A path may end on the last label or on the final blank, so $p(y \mid x) = \alpha_T(S) + \alpha_T(S-1)$. That's $O(T \cdot S)$ work instead of exponential.

![CTC forward variables for a recording of "seven", with the best path](/images/ctc/lattice.png)

This is $\log \alpha$ for the "seven" recording, using the trained model below. The rows are the 11 states of `∅ s ∅ e ∅ v ∅ e ∅ n ∅`, and probability flows from top left to bottom right. Replace the sum with a max and backtrack, and you get the orange line: the single most likely path consistent with the transcript (Viterbi, or forced alignment). Keep in mind that this is the most likely path under the model, which is not the same as when each sound was spoken.

## Implementing CTC in PyTorch

In log space, so that products of small probabilities don't underflow:

```python
import torch

BLANK = 0
NEG = -1e30  # finite stand-in for log 0 (see below)

def ctc_forward(log_probs, target):          # log_probs: (T, V) on CPU, target: non-empty list of ids
    ext = [BLANK]
    for y in target:
        ext += [y, BLANK]
    S, T = len(ext), log_probs.shape[0]
    alpha = torch.full((S,), NEG, dtype=log_probs.dtype)
    alpha[0] = log_probs[0, ext[0]]           # start on the leading blank...
    alpha[1] = log_probs[0, ext[1]]           # ...or on the first label
    skip_ok = torch.tensor([s >= 2 and ext[s] != BLANK and ext[s] != ext[s - 2] for s in range(S)])
    neg = torch.tensor([NEG], dtype=log_probs.dtype)
    for t in range(1, T):
        stay = alpha
        step = torch.cat([neg, alpha[:-1]])
        skip = torch.where(skip_ok, torch.cat([neg, neg, alpha[:-2]]), neg)
        alpha = torch.logsumexp(torch.stack([stay, step, skip]), 0) + log_probs[t, ext]
    return -torch.logsumexp(alpha[-2:], 0)    # end on the last label or the final blank
```

One trap I hit: my first version used `float("-inf")` for log 0. The loss was correct, but **every gradient was NaN**. When all inputs to `logsumexp` are −∞, its gradient is 0/0. A large finite negative number avoids that here. It's a hack with limits: an impossible alignment returns a huge finite loss instead of infinity, and `-1e30` doesn't fit in float16.

| Check | Sizes | Max absolute difference |
|---|---|---|
| Forward vs. brute force over every path | five tiny cases (T = 4 to 8, up to 16,384 paths) | 1.8×10⁻¹⁵ |
| Forward vs. `F.ctc_loss`, loss | T up to 200, target up to 60 labels | 0.0 |
| Forward vs. `F.ctc_loss`, gradient w.r.t. logits | same | 2.1×10⁻¹³ |

All checks used float64 and `reduction="sum"` (PyTorch's default `"mean"` divides by target length). For training I used `F.ctc_loss`, which is much faster.

## Can a model trained on 30 words spell a new one?

I reused the Speech Commands recordings from [Part 1](/2025/11/20/speech-1-keyword-spotting/) and changed the targets from word labels to character sequences. The model (1.2M parameters) is 80-bin log-mel features, a stride-2 convolution down to 50 frames per second, two bidirectional GRU layers, and a softmax over 26 letters plus the blank. It trained for 25 epochs on 77k clips, 10 minutes on the RTX 3080. The bidirectional part matters later: every output can see the whole clip.

To test whether it learned letters, **five words were held out entirely**: "dog", "follow", "learn", "tree" and "wow". The model never heard or saw them in training.

| Test set | Word accuracy (exact spelling) | Character error rate |
|---|---|---|
| 30 words seen in training (10,053 clips) | 88.6% | 7.5% |
| 5 words never seen (952 clips) | **0.0%** | 73.3% |

On the seen words its mistakes are mostly the confusions from Part 1 ("four" for "forward" 14 times), plus near-misses like "thre" and "forwar". On the held-out words it never once produces the right spelling. It usually writes a familiar word or a fragment of one: "tree" came out as "three" 174 times, and "dog" as "down" 95 times.

The CTC assumption is about the outputs: given the audio, each frame's prediction is independent. But the encoder is a bidirectional RNN that hears the whole clip first, and with only 30 distinct training transcripts it can get very low loss by mapping each sound pattern to a word it knows. This experiment shows that 30 words weren't enough for this model to learn spelling that transfers to new words. It doesn't tell us how many would be.

## Why the first letter arrives 300 ms early

![Posteriors for one recording of "seven" during training](/images/ctc/peaky.png)

Following the "seven" recording through training shows CTC's best-known behaviour. At step 0 all 27 outputs are about equally likely. By step 50, blank wins on every frame. Letters then appear as small bumps, and from about step 1,000 each letter is a narrow spike a few frames wide, with blank everywhere else. This "peaky" behaviour is well documented, and why it happens is subtler than it looks (Zeyer et al., 2021).

At the end, 40 of the 51 output frames (78%) are blank, and the best path is:

```
s------------------------eeevvv---eenn-------------
```

The "s" fires on the **very first frame**. But the audio is silent until about 0.30 s, the "s" is audible from about 0.30 to 0.45 s, and the vowel starts at about 0.46 s.

That makes sense once you've seen the loss. CTC rewards the model for producing the letters in the right *order* and gives it no deadline for each one. A bidirectional model can see the whole utterance from frame 0, so it's free to emit early. If you need word timings, CTC spikes from a bidirectional model can be off by hundreds of milliseconds.

## From commands to sentences

The bigger problem was vocabulary. Across 952 recordings of five unfamiliar words, the model didn't spell a single one correctly. In [Part 3](/2025/12/28/speech-3-deepspeech2-librispeech/), I train a DeepSpeech2-style recognizer on 100 hours of audiobooks, with an open vocabulary, to see how far character-level CTC gets on real sentences.

## References

1. Graves, A., Fernández, S., Gomez, F., and Schmidhuber, J. "Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks." ICML 2006. [PDF](https://www.cs.toronto.edu/~graves/icml_2006.pdf)
2. Graves, A. *Supervised Sequence Labelling with Recurrent Neural Networks*, Chapter 7. Springer, 2012.
3. Hannun, A. "Sequence Modeling with CTC." Distill, 2017. [distill.pub/2017/ctc](https://distill.pub/2017/ctc/)
4. Zeyer, A., Schlüter, R., and Ney, H. "Why does CTC result in peaky behavior?" 2021. [arXiv:2105.14849](https://arxiv.org/abs/2105.14849)
5. PyTorch [`torch.nn.functional.ctc_loss`](https://pytorch.org/docs/stable/generated/torch.nn.functional.ctc_loss.html).
