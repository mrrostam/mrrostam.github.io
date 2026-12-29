---
title: "Speech Models, Part 6: RNN-Transducer"
date: 2026-02-28 10:00:00
mathjax: true
toc: true
tags:
  - machine-learning
  - speech
  - asr
  - ctc
  - language-model
categories:
  - Machine Learning
---

My RNN-Transducer got 12.68% word error rate on LibriSpeech test-clean with greedy decoding, the best result in this series without an external language model. My beam search scored 32.60%. Greedy decoding with one setting changed scored even worse: 34.99%.

The setting was how many characters the decoder may write on one audio frame. This post explains why that matters for a transducer, and what the model I trained actually does with its frames.

<!-- more -->

## How RNN-T remembers what it wrote

In [Part 5](/2026/02/01/speech-5-listen-attend-spell/), Listen, Attend and Spell gave the decoder access to everything it had written, but nothing forced its attention to move forward through the audio, and without a CTC loss it never did. CTC ([Part 2](/2025/12/09/speech-2-ctc-from-first-principles/)) has the opposite trade: a sum over monotonic alignments, but each frame's output is independent of the letters already written.

The RNN-Transducer (Graves, 2012) gives the decoder access to previous characters while keeping the alignment monotonic. It has three networks:

- The **encoder** reads the audio and gives one vector $f_t$ per frame.
- The **prediction network** reads the characters emitted so far and gives one vector $g_u$. It sees no audio, so it acts like a character language model.
- The **joint network** combines the two into a distribution over the 28 characters plus a blank:

<div>
$$z_{t,u} = W_o \tanh\left(W_e f_t + W_p g_u\right), \qquad P(k \mid t, u) = \operatorname{softmax}(z_{t,u})_k$$
</div>

## A blank moves the clock forward

Picture a grid with encoder frames $t = 1, \dots, T$ on the horizontal axis and output positions $u = 0, \dots, U$ on the vertical one. Node $(t, u)$ means "at frame $t$, after emitting the first $u$ characters". At each node the model can:

- emit **a character** $y_{u+1}$ and move up to $(t, u+1)$. It stays on the same frame, so it can emit several characters on one frame;
- emit **blank** and move right to $(t+1, u)$, meaning "nothing more on this frame, read the next one".

This is different from CTC. There, every frame emits exactly one symbol, and a blank fills a frame with nothing new. In RNN-T the blank is the only way to advance in time, and a frame can carry zero, one or several characters. Hold on to that.

A path starts at $(1, 0)$ and ends by emitting a blank from $(T, U)$. Before that it takes $U$ character steps and $T - 1$ blank steps in any order, so there are $\binom{T+U-1}{U}$ paths. For the 4-second utterance in the alignment figure below ($T = 101$, $U = 57$), that's about $3 \times 10^{43}$ alignments.

As in CTC, a forward recursion sums them. Write $\varnothing(t, u)$ for the blank probability at node $(t, u)$ and $\hat{y}(t, u)$ for the probability of the correct next character $y_{u+1}$. The forward variable $\alpha(t, u)$ is the total probability of all partial paths that reach $(t, u)$, with out-of-grid terms set to zero:

<div>
$$\alpha(t, u) = \alpha(t-1, u) \varnothing(t-1, u) + \alpha(t, u-1) \hat{y}(t, u-1), \qquad \alpha(1, 0) = 1$$
</div>

<div>
$$\mathcal{L} = -\log P(y \mid x) = -\log\left[\alpha(T, U) \varnothing(T, U)\right]$$
</div>

A node is reached either from the left (a blank on the previous frame) or from below (a character on this frame). The grid costs $O(TU)$ to fill. I trained with `torchaudio.functional.rnnt_loss`, after checking it against a hand-written float64 version of this recursion (they agreed to within 1e-4 nats).

I got the training loss down to 0.087 nats per character on a 32-utterance overfitting test (no SpecAugment, 400 steps). The greedy decoder still printed nothing: blank was the most likely symbol at each node it visited. Training sums probability over all alignments of the reference, while greedy decoding follows one sequence of local decisions, and the two can disagree badly. On the real data this didn't recur, but it's why I watched dev WER from the first epoch.

## Training on 100 hours of LibriSpeech

Data, features, SpecAugment and batching are the same as in Parts 3 and 5: 100.3 hours of train-clean-100. The encoder is the Part 5 listener, which has the same parameter count as the Part 3 encoder but an extra stride, so it outputs one frame per 40 ms instead of 20 ms. It's 5 bidirectional LSTM layers, so this model reads the whole utterance before emitting anything: it does not stream, and this post says nothing about streaming accuracy or latency. The prediction network is a 256-dim character embedding and a 1-layer LSTM-512, and the joint is additive with a 320-dim hidden layer. That's **32.3 million parameters** in total. The loss is pure RNN-T, with no auxiliary CTC, and the optimizer settings are copied from Part 5 untuned. One seed.

The joint network is the memory problem. It runs at every node of the lattice for every utterance, so its hidden layer is a $B \times T \times (U + 1) \times 320$ tensor. I detach the encoder and prediction outputs, build the joint and the loss for a few utterances at a time (at most 1,000,000 nodes per chunk), back-propagate each chunk, and then send the accumulated gradients through the encoder and prediction network once. Peak GPU memory was 4.86 GiB.

Training took 20 epochs, **2.19 hours** on an RTX 3080 Laptop GPU, about 6.6 minutes per epoch. Part 3 took 2.9 hours over 30 epochs and Part 5's LAS + CTC 3.0 hours over 16.

![Greedy dev-clean WER per epoch for three models. RNN-T starts at 62.0% after epoch 1 and falls to 12.2% at epoch 20. The Part 3 DS2 + CTC model starts at 80.9% and reaches 13.1% at epoch 30. LAS + CTC is above 100% for six epochs, then falls to 19.4% at epoch 16. RNN-T is measured on every third dev-clean utterance, the others on all of dev-clean](/images/rnnt/dev-wer.png)

There was no stall this time. RNN-T read words after one epoch, 62.0% dev WER against 80.9% for the Part 3 model and 174% for LAS + CTC, and it ended at 12.2%. Its dev WER is measured on every third dev-clean utterance (901 of 2,703), so the curves are close but not identical measurements.

## Two letters in 40 milliseconds

To see the alignment, I computed for one test-clean utterance the posterior probability that reference character $u$ is emitted at frame $t$, given the audio and the transcript. This comes from the forward-backward pass over the lattice.

![Alignment posterior for test-clean utterance 3575-170457-0031, 4.0 s, 101 frames, 57 characters: "on august twenty seventh eighteen thirty seven she writes". The probability mass forms a thin staircase from the bottom left to the top right, almost one cell wide. Orange rings mark where greedy decoding emitted each character and sit on the dark cells. In several places two rings sit on top of each other in the same column](/images/rnnt/alignment.png)

For this utterance, most characters have a sharply peaked emission time, and greedy decoding (the orange rings) follows those peaks closely. The first and last characters are emitted at frames 10 and 82, with only blanks before and after.

Now look at the columns with two rings. On 10 frames of this utterance, the model emits two characters at once: "th" (twice), "ee", "wr", "st" and a few others, including two word endings with their space. The lattice allows this, and nothing in the loss penalizes it.

## Why my beam search failed

I ran three decoders. Standard RNN-T greedy search keeps emitting the most likely character on a frame until blank wins, with a cap of 4 characters per frame. Then I set that cap to 1. The third is a "modified" beam search with 8 hypotheses (Kang et al., 2023), which extends each hypothesis by either a blank or one character per frame and merges hypotheses with the same text.

| Decoder | test-clean WER | test-other WER | test-clean word deletions | Throughput (× real time, test-clean) |
|---|---|---|---|---|
| Greedy, up to 4 characters per frame | **12.68%** | **34.61%** | 608 | 958 |
| Greedy, 1 character per frame | 34.99% | 52.95% | 6,819 | 1,734 |
| Modified beam search, beam 8, 1 character per frame | 32.60% | 49.70% | 6,506 | 329 |

Capping greedy decoding at one character per frame almost triples WER on test-clean, and deletions go up elevenfold, from 608 to 6,819 words. Under the same cap, the beam improves on greedy by 2.39 points, but it can't get past the cap itself, so it ends up about 20 points worse than plain greedy. Standard transducer beam search (Graves, 2012) allows several characters per frame. I hadn't implemented that version. Kang et al. pair their one-symbol decoding with training that enforces the same constraint; I applied the restricted decoder to a model trained with the ordinary RNN-T loss.

Why does the cap hurt so much? It's not that the speech is too fast on average. The test-clean references have 281,530 characters over 487,781 encoder frames, 0.577 characters per frame, and no single utterance averages more than one. A one-character decoder has enough room in principle.

The trained model doesn't spread its characters out evenly, though:

![Share of encoder frames by the number of characters greedy decoding emitted on them. test-clean: 52.8% of frames emit nothing, 38.1% emit one character, 8.1% two, 0.96% three, 0.09% four (the cap). test-other is similar: 55.0%, 35.8%, 8.0%, 1.1% and 0.13%](/images/rnnt/symbols-per-frame.png)

On test-clean, greedy decoding emits characters on only 47% of frames, and 9.1% of frames get two or more. Of the 280,441 characters it emits, 17.9% are the second, third or fourth character on their frame. The loss never asked the model to space its characters one per frame, so it packs letter pairs together. A one-character decoder has to push those characters to later frames, a situation the model never saw in training. The deletion counts suggest it often drops them instead, though I didn't trace individual decoding steps to see exactly where each word disappeared. In the saved examples, short words vanish:

```
REF          stuff it into you his belly counselled him
greedy       stuff it into you his belly counseled him
1 per frame  stuff into you his belly counselem
```

<audio controls preload="none" src="/audio/speech6/1089-134686-0001-counselled.mp3"></audio>

```
REF          a cold lucid indifference reigned in his soul
greedy       a cold lucid indifference reigned in his soul
1 per frame  a cold lucid indifference reigned his soul
```

<audio controls preload="none" src="/audio/speech6/1089-134686-0007-reigned.mp3"></audio>

Audio: LibriSpeech (CC BY 4.0), utterances 1089-134686-0001 and 1089-134686-0007.

Both one-per-frame decoders give the same output on these two. The cap of 4 in normal greedy decoding matters much less: only 0.09% of test-clean frames reached it.

## Where RNN-T lands against CTC and LAS

| Model | Parameters | Training | test-clean WER | test-other WER |
|---|---|---|---|---|
| DS2 + CTC, greedy (Part 3) | 30.2M | 30 epochs, 2.9 h | 13.77% | 37.59% |
| DS2 + CTC, 4-gram + lexicon (Part 4) | same model | same | **11.67%** | 35.08% |
| LAS + CTC 0.3, beam 8 (Part 5) | 34.2M | 16 epochs, 3.0 h | 16.87% | 40.86% |
| **RNN-T, greedy** | 32.3M | 20 epochs, 2.19 h | 12.68% | **34.61%** |
| RNN-T, beam 8, 1 character per frame | same model | same | 32.60% | 49.70% |

With greedy decoding and no external language model, RNN-T is about 8% better (relative) than the Part 3 CTC model on both test sets: 1.09 points on test-clean and 2.98 on test-other. It beats the CTC model with a 4-gram and lexicon on test-other, but not on test-clean. It's ahead of LAS + CTC with beam search by 4.2 points on test-clean.

I trained each model once, and the encoders run at different frame rates, so I don't know how stable this ranking is. I also saved only the first eight outputs per evaluation, not full per-utterance predictions, so I couldn't run a paired significance test. The comparison is corpus WER on the same test sets, nothing more.

## What I'd change in the decoder

The number I'll remember from this experiment is 9.1%: how often the model wrote more than one character on a single frame. Taking that ability away sent word deletions from 608 to 6,819. If I came back to this decoder, I'd start with a beam search that lets the model finish writing before it advances the frame, or train with the same one-per-frame constraint the decoder uses. I tried neither here.

Since Part 3 I've kept reading the audio with the same stack of bidirectional LSTMs. Part 7 replaces it with a Conformer, to see how much the encoder itself matters.

## References

1. Graves, A. "Sequence Transduction with Recurrent Neural Networks." ICML 2012 Workshop on Representation Learning. [arXiv:1211.3711](https://arxiv.org/abs/1211.3711)
2. Graves, A., Fernández, S., Gomez, F., and Schmidhuber, J. "Connectionist Temporal Classification." ICML 2006.
3. Chan, W., Jaitly, N., Le, Q., and Vinyals, O. "Listen, Attend and Spell." ICASSP 2016. [arXiv:1508.01211](https://arxiv.org/abs/1508.01211)
4. Kang, W., et al. "Fast and Parallel Decoding for Transducer." ICASSP 2023. [arXiv:2211.00484](https://arxiv.org/abs/2211.00484)
5. Xu, H., et al. "Efficient Sequence Transduction by Jointly Predicting Tokens and Durations." ICML 2023. [arXiv:2304.06795](https://arxiv.org/abs/2304.06795)
6. Panayotov, V., Chen, G., Povey, D., and Khudanpur, S. "LibriSpeech: An ASR corpus based on public domain audio books." ICASSP 2015. [OpenSLR 12](https://www.openslr.org/12)
