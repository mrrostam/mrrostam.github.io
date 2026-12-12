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

[Part 0](/2025/11/08/speech-0-audio-features-alignment/) ended with the alignment problem: about 7 audio frames per character, a ratio that varies, and no labels saying which frame belongs to which letter. Connectionist Temporal Classification (CTC; Graves et al., 2006) solves it with one idea. Don't pick an alignment: **sum over all of them**.

This post derives CTC, implements its forward algorithm by hand, and checks it three ways:
- against brute-force enumeration of every alignment;
- against PyTorch's `ctc_loss`, for the loss value;
- against PyTorch's `ctc_loss`, for the gradients.

Then it trains a small model to spell words and looks at what CTC actually learns, including two behaviours that surprise most people.

<!-- more -->

## The idea: a blank and a many-to-one map

The model outputs a probability distribution over the alphabet **plus one extra symbol, the blank** (written ∅ here), at every frame. A frame-level sequence of these symbols is called a *path*. Paths map to transcripts with a simple rule, $\mathcal{B}$:

1. merge consecutive repeated symbols;
2. remove blanks.

```
s s ∅ ∅ e v v ∅ e n n ∅   →  s ∅ e v ∅ e n ∅   →  seven
```

The blank does two jobs:
- It lets the model say "nothing new here" on most frames.
- It separates genuine double letters. "hello" needs `l ∅ l`, because `l l` would merge into one "l".

The probability of a transcript $y$ is the sum over every path that maps to it. Frames are treated as independent given the audio:

$$p(y \mid x) = \sum_{\pi \in \mathcal{B}^{-1}(y)} \prod_{t=1}^{T} p_t(\pi_t \mid x)$$

The loss is $-\log p(y \mid x)$. No alignment labels needed.

## How many paths are there?

Far too many to enumerate. I counted them for tiny sizes, with an alphabet of $V$ symbols (including blank) and $T$ frames:

| T (frames) | V (symbols) | Target | All paths ($V^T$) | Paths that collapse to the target |
|---|---|---|---|---|
| 4 | 3 | `a` | 81 | 10 |
| 5 | 3 | `ab` | 243 | 35 |
| 6 | 3 | `aa` | 729 | 35 |
| 7 | 4 | `abc` | 16,384 | 210 |
| 8 | 3 | `bba` | 6,561 | 210 |

A 1-second clip in this post has about 50 frames and 27 symbols: roughly $27^{50} \approx 10^{71}$ paths. Summing them one by one is out of the question.

## The forward algorithm

The trick is dynamic programming, the same as for hidden Markov models.

**Extended label sequence.** Insert a blank between every label and at both ends: "cat" becomes $l^{\prime} =$ `∅ c ∅ a ∅ t ∅`, which has $S = 2U + 1$ states. Every valid path walks through $l^{\prime}$ from left to right, one state per frame.

**Forward variable.** $\alpha_t(s)$ is the total probability of all path prefixes that are in state $s$ at frame $t$. At each frame a path can:
- **stay** in the same state (a repeated symbol);
- **step** to the next state;
- **skip** over a blank to the next label. This is allowed only when the next label differs from the current one, because `a ∅ a` must keep its blank.

<div>
$$\alpha_t(s) = p_t(l^{\prime}_s)\,\Big[\alpha_{t-1}(s) + \alpha_{t-1}(s-1) + \mathbb{1}[\text{skip ok}]\,\alpha_{t-1}(s-2)\Big]$$
</div>

A path may end on the last label or on the final blank, so $p(y \mid x) = \alpha_T(S) + \alpha_T(S-1)$. That's $O(T \cdot S)$ work instead of exponential.

In log space, so that products of small probabilities don't underflow:

```python
NEG = -1e30  # "log 0"

def ctc_forward(log_probs, target):          # log_probs: (T, V), target: list of label ids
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

One trap I hit: my first version used `float("-inf")` for log 0. The loss was correct, but **every gradient was NaN**. When all inputs to `logsumexp` are −∞, its gradient is 0/0. A large finite negative number avoids it.

## Checking it three ways

| Check | Sizes | Max absolute difference |
|---|---|---|
| Forward vs. brute force over every path | the five tiny cases above | 1.8×10⁻¹⁵ |
| Forward vs. `F.ctc_loss`, loss | T up to 200, target up to 60 labels | 0.0 |
| Forward vs. `F.ctc_loss`, gradient w.r.t. logits | same | 2.1×10⁻¹³ |

All in float64. The hand-written version agrees with brute force and with PyTorch's CUDA-ready implementation to machine precision. From here on, training uses `F.ctc_loss`, which is much faster, knowing exactly what it computes.

![CTC forward variables for a recording of "seven", with the best path](/images/ctc/lattice.png)

The figure shows $\log \alpha$ for a real recording of "seven", using the trained model below:
- **Rows** are the 11 states of `∅ s ∅ e ∅ v ∅ e ∅ n ∅`.
- **Probability** flows from the top left to the bottom right.
- **The orange line** is the single most likely path, found by replacing the sum with a max (the Viterbi algorithm). That's **forced alignment**: given the audio and the transcript, find which frames belong to which letter.

This is the recording (1 s, original 16 kHz, saved as 64 kbps MP3 with no level normalization):

<table>
<thead><tr><th>Word</th><th>Audio</th></tr></thead>
<tbody>
<tr><td>seven</td><td><audio controls preload="none" src="/audio/speech2/seven-022cd682_nohash_0.mp3"></audio></td></tr>
</tbody>
</table>

Audio: Speech Commands v2 (CC BY 4.0, Warden, 2018), clip seven/022cd682_nohash_0.wav.

## Training a speller

To see CTC learn, I trained a small model on Speech Commands from [Part 1](/2025/11/20/speech-1-keyword-spotting/). This time it doesn't classify the word; it **spells** it, letter by letter.

**Model** (1.2M parameters):
- 80-bin log-mel features;
- a stride-2 convolution, giving 50 frames per second;
- two bidirectional GRU layers;
- a softmax over 26 letters plus the blank.

**Training:** 25 epochs on 77k clips, 10 minutes on the RTX 3080.

To test whether it really learned letters, **five words were held out entirely**: "dog", "follow", "learn", "tree", "wow". The model never heard or saw them in training.

| Test set | Word accuracy (exact spelling) | Character error rate |
|---|---|---|
| 30 words seen in training (10,053 clips) | 88.6% | 7.5% |
| 5 words never seen (952 clips) | **0.0%** | 73.3% |

On the seen words it does well. Its mistakes are mostly the confusions from Part 1 ("four" for "forward" 14 times), plus a few near-misses like "thre" and "forwar".

On the held-out words it never once produces the right spelling. Instead it writes the nearest word it knows:

| Held-out word | What the model wrote (top 3) |
|---|---|
| tree | three (174), two (6), to (2) |
| dog | down (95), go (18), don (11) |
| follow | four (54), forward (26), forwar (10) |
| learn | nine (36), one (26), no (12) |
| wow | one (29), nine (21), no (17) |

### Lesson 1: with a tiny vocabulary, CTC memorizes words, not letters

CTC assumes each frame's output is independent given the audio, so in principle it can't learn a language model. In practice, a bidirectional RNN sees the whole utterance before emitting anything, and with only 30 distinct training transcripts it simply learns "this sound pattern spells *three*". An internal language model forms anyway.

To learn letters that generalize, you need thousands of different words, so the model is forced to map sounds to letters rather than recordings to words. That's exactly why Part 3 moves to LibriSpeech, with 100 hours of read books and an open vocabulary.

### Lesson 2: CTC is peaky

![Posteriors for one recording of "seven" during training](/images/ctc/peaky.png)

Watching one recording through training shows CTC's signature behaviour:

1. **Step 0:** all 27 outputs are about equally likely.
2. **Step 50:** the model learns the easy thing first. It predicts **blank everywhere**, because most frames in every alignment are blank.
3. **Step 200:** letters start to emerge as small bumps.
4. **Step 1,000 onwards:** each letter becomes a **single sharp spike**, one or two frames wide, and everything else is blank.

At the end, 78% of frames are blank. The best path is:

```
s------------------------eeevvv---eenn-------------
```

This "peaky" behaviour is well documented (Zeyer et al., 2021). It's convenient for decoding, since you can read the transcript off the spikes. It also lets you drop many frames cheaply in streaming systems.

### Lesson 3: the spikes are not timestamps

Look again at the path above. The "s" fires on the **very first frame**, but the audio is silent until about 0.30 s. The fricative "s" is audible from about 0.30 to 0.45 s, and the vowel starts at about 0.46 s.

The loss only cares that the letters come out in the right *order*, not *when*. A bidirectional model can see the whole utterance from frame 0, so it's free to emit early.

If you need word timings (subtitles, keyword timestamps, diarization), CTC spikes from a bidirectional model can be off by hundreds of milliseconds. Unidirectional (streaming) models drift *later* instead, since they must wait for evidence. Dedicated forced aligners constrain the model or add priors to fix this.

## Takeaways

- CTC solves alignment by adding a blank symbol and summing over every path that collapses to the transcript.
- The forward algorithm makes that sum $O(T \cdot S)$. About 25 lines of PyTorch, matching brute force and `F.ctc_loss` to machine precision. Use a finite "log 0", or the gradients go NaN.
- Replace the sum with a max and you get forced alignment.
- CTC outputs are peaky: mostly blank, with one-frame spikes per letter.
- The spikes don't mark *when* a letter was spoken, especially with bidirectional encoders.
- With a tiny vocabulary the model memorizes whole words. Generalizing to new words takes a large vocabulary.

**Next:** [Part 3](/2025/12/28/speech-3-deepspeech2-librispeech/) scales this up into a DeepSpeech2-style recognizer: convolutions plus bidirectional LSTMs, trained with CTC on 100 hours of LibriSpeech, with SortaGrad and SpecAugment. It's the first model in the series that transcribes real sentences.

## References

1. Graves, A., Fernández, S., Gomez, F., and Schmidhuber, J. "Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks." ICML 2006. [PDF](https://www.cs.toronto.edu/~graves/icml_2006.pdf)
2. Graves, A. *Supervised Sequence Labelling with Recurrent Neural Networks*, Chapter 7. Springer, 2012.
3. Hannun, A. "Sequence Modeling with CTC." Distill, 2017. [distill.pub/2017/ctc](https://distill.pub/2017/ctc/)
4. Zeyer, A., Schlüter, R., and Ney, H. "Why does CTC result in peaky behavior?" 2021. [arXiv:2105.14849](https://arxiv.org/abs/2105.14849)
5. PyTorch [`torch.nn.functional.ctc_loss`](https://pytorch.org/docs/stable/generated/torch.nn.functional.ctc_loss.html).
