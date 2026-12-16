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

[Part 5](/2026/02/01/speech-5-listen-attend-spell/) replaced CTC with attention. The decoder could finally see what it had already written, but nothing forced its attention to move forward through the audio, and without a CTC loss to help it never did.

The RNN-Transducer (Graves, 2012) keeps both good parts. Like LAS, it has a decoder that conditions on the characters already written. Like CTC, it sums over monotonic alignments, so it can't lose its place in the audio. I trained one on the same 100 hours as Parts 3 and 5, with the same encoder and no auxiliary loss:

1. **Greedy decoding gives 12.68% WER on test-clean and 34.61% on test-other.** That is better than the Part 3 CTC model with greedy decoding (13.77% / 37.59%) and better than LAS + CTC with beam search (16.87% / 40.86%). It trained in 2.19 hours, against 2.9 hours for Part 3.
2. **My beam search made things much worse: 32.60% on test-clean.** It allows only one character per 40 ms frame, and this model needs more than that on 9% of its frames. That's a flaw in my decoder, not in RNN-T, and I explain below how the numbers show it.

<!-- more -->

## Three ways to factor P(y | x)

All three models in this series map audio frames $x_1, \dots, x_T$ to a character string $y_1, \dots, y_U$. They differ in what each output is allowed to depend on.

**CTC** (Parts 2 to 4) outputs one symbol per frame, either a character or a blank, and sums over every alignment $a$ that collapses to $y$:

<div>
$$P_{\text{CTC}}(y \mid x) = \sum_{a \in \mathcal{B}^{-1}(y)} \prod_{t=1}^{T} P(a_t \mid x)$$
</div>

Each frame's symbol depends on the audio only. Given $x$, the outputs are independent of each other, so the model can't learn that "th" is often followed by "e" except through what the encoder sees in the audio. Part 4 needed an external language model and a lexicon to fix its spelling.

**Attention** (Part 5) drops the alignment and predicts each character from all the previous ones, $P(y_i \mid y_{<i}, x)$. That removes the independence assumption, but nothing ties output step $i$ to any place in the audio. Plain LAS never found the alignment on 100 hours.

**The transducer** keeps CTC's sum over monotonic alignments, but lets every output depend on the characters emitted so far:

<div>
$$P_{\text{RNN-T}}(y \mid x) = \sum_{a \in \mathcal{A}(x, y)} \prod_{i=1}^{T+U} P\left(a_i \mid x, y_{1:u(i)}\right)$$
</div>

Here $a$ is a path of $T + U$ steps, and $u(i)$ counts how many characters the path has emitted before step $i$. The next section explains what a path is.

## The lattice and the blank

Picture a grid with encoder frames $t = 1, \dots, T$ on the horizontal axis and output positions $u = 0, \dots, U$ on the vertical one. Node $(t, u)$ means "at frame $t$, after emitting the first $u$ characters". At each node the model outputs a distribution over the 28 characters plus a blank:

- **A character** $y_{u+1}$ moves up to $(t, u+1)$. The model stays on the same frame, so it can emit several characters on one frame.
- **Blank** moves right to $(t+1, u)$. It means "nothing more on this frame, read the next one".

A path starts at $(1, 0)$ and ends by emitting a blank from $(T, U)$. Before that final blank it takes exactly $U$ character steps and $T - 1$ blank steps, in any order, so there are $\binom{T+U-1}{U}$ paths. For the 4-second utterance in the figure below, with $T = 101$ and $U = 57$, that is about $3 \times 10^{43}$ alignments.

The blank does something different here than in CTC. In CTC a blank fills a frame that has nothing new, and each frame emits exactly one symbol. In RNN-T the blank is the only way to advance in time, and a frame can carry zero, one or several characters. That difference matters for the decoding results below.

The distribution at each node comes from three networks:

- The **encoder** reads the audio and gives one vector $f_t$ per frame.
- The **prediction network** reads the characters emitted so far and gives one vector $g_u$. It sees no audio, so it acts like a character language model.
- The **joint network** combines the two:

<div>
$$z_{t,u} = W_o \tanh\left(W_e f_t + W_p g_u\right), \qquad P(k \mid t, u) = \operatorname{softmax}(z_{t,u})_k$$
</div>

Because the prediction network depends on $u$ but not on $t$, and the encoder depends on $t$ but not on $u$, the model can compute $W_e f_t$ once per frame and $W_p g_u$ once per character, then add them at every node.

## The loss is a sum over alignments

As in CTC, the sum over paths is computed with a forward recursion. Write $\varnothing(t, u)$ for the blank probability at node $(t, u)$ and $\hat{y}(t, u)$ for the probability of the correct next character $y_{u+1}$. The forward variable $\alpha(t, u)$ is the total probability of all partial paths that reach $(t, u)$:

<div>
$$\alpha(t, u) = \alpha(t-1, u) \varnothing(t-1, u) + \alpha(t, u-1) \hat{y}(t, u-1), \qquad \alpha(1, 0) = 1$$
</div>

<div>
$$\mathcal{L} = -\log P(y \mid x) = -\log\left[\alpha(T, U) \varnothing(T, U)\right]$$
</div>

A node can be reached either from the left (the previous frame ended with a blank) or from below (a character was just emitted on this frame). The whole grid costs $O(TU)$ to fill, in log space for stability.

I used `torchaudio.functional.rnnt_loss` for training. Before the full run I checked it against a hand-written version of the recursion above in float64. They agreed to within 1e-4 nats, including padded batches where utterances have different $T$ and $U$.

**A warning from the smoke test.** The loss is a sum over all paths. A low loss means that the paths together carry most of the probability, not that any single path is likely. In a small overfitting test (32 utterances, no SpecAugment, 400 steps) the loss fell to 0.087 nats per character, but greedy decoding output nothing. The mass was spread over many alignments, and at each node blank was the single most likely symbol. On the real data the alignments sharpened, so this didn't recur, but it's why I watched dev WER from the first epoch.

## Monotonic, and streaming-friendly in principle

Every path in the lattice moves right or up, never back. Like CTC, the transducer can't attend to the wrong part of the audio, which is exactly what plain LAS did in Part 5. Unlike CTC, each output can still use the characters before it.

This structure also makes the transducer the standard choice for streaming: the prediction network depends only on past outputs, and the decoder moves through the frames in order, so with an encoder that only looks at past audio it can emit text as the audio arrives. **The model in this post is not streaming.** Its encoder is a stack of bidirectional LSTMs, which read the whole utterance before producing any frame. The plan for this part included a streaming-versus-offline comparison and the TDT variant (Xu et al., 2023); I ran neither, so this post makes no claims about streaming WER or latency.

## The model

The data, features and training setup are copied from Parts 3 and 5: train-clean-100 without utterances over 17 s (28,488 utterances, 100.3 h), 80 log-mel features, SpecAugment (two frequency masks of up to 27 bins, two time masks of up to 40 frames), SortaGrad in the first epoch, batches of 320 s of audio, and the 29-symbol set (blank, space, apostrophe, a–z).

| Part | What it is | Parameters |
|---|---|---|
| Encoder | The LAS listener from Part 5: DS2 convolutions with stride 2 in time in both (4× reduction, one frame per 40 ms), then 5 × BiLSTM-512 and LayerNorm | 30,178,528 |
| Prediction network | Character embedding 256 and a 1-layer LSTM-512. The blank id doubles as the start symbol | 1,584,384 |
| Joint network | Additive: $1024 \to 320$ and $512 \to 320$, tanh, $320 \to 29$ | 501,149 |
| CTC head | Linear layer on the encoder, unused (CTC weight 0) | 29,725 |

Total: **32.3 million parameters**. The encoder is the same size as Part 3's whole model (30,208,253 parameters), so most of the difference from Part 3 is in the loss and the decoder, not in capacity. The prediction and joint networks add 2.1 million parameters.

**Memory.** The joint network is evaluated at every node of the lattice, for every utterance in the batch. Its hidden layer alone is a $B \times T \times (U + 1) \times 320$ tensor, plus 29 logits per node. A 15-second utterance has about 375 frames and, at the test-clean average of 0.58 characters per frame, about 220 characters: roughly 80,000 nodes. A 320-second batch holds about 20 such utterances. To keep memory bounded, the training code detaches the encoder and prediction outputs, then builds the joint and the loss for a few utterances at a time, with at most 1,000,000 nodes per chunk, and back-propagates each chunk on its own. The accumulated gradients then go through the encoder and prediction network once. I checked this against the unchunked computation: the gradients matched to a relative difference of 2.6e-6. The log shows 1 to 3 chunks per batch, and peak GPU memory of 4.86 GiB.

**Training.** AdamW at a peak learning rate of 1e-3 (betas 0.9 and 0.98, weight decay 0.01), 2,000 warmup steps then cosine decay to 1e-5, gradient clipping at 5, bf16 autocast for everything except the loss. The loss is the RNN-T negative log-likelihood summed over the batch and divided by the number of target characters. **Pure RNN-T, no auxiliary CTC loss.** One seed.

**Budget.** 20 epochs, 23,100 steps, **2.19 hours** of training on an RTX 3080 Laptop GPU, or about 6.6 minutes per epoch. Part 3 took 2.9 hours (30 epochs) and Part 5's LAS + CTC 3.0 hours (16 epochs), so this model had the least training time of the three. Most logged intervals ran at 2.9 to 3.1 steps per second (about 940 seconds of audio per second). A few stretches in epochs 1 to 5 ran at about 2.0 to 2.5 steps per second, and the log doesn't say why. No other training job was using the GPU: the previous job finished before RNN-T started, and the next one in the queue waited until RNN-T's evaluation had finished.

**Dev WER during training** is greedy decoding on every third dev-clean utterance (901 of 2,703, all speakers), to keep the per-epoch check to 7 seconds. Parts 3 and 5 used all of dev-clean, so the curves below are close but not identical measurements.

## Training: no stall this time

![Greedy dev-clean WER per epoch for three models. RNN-T starts at 62.0% after epoch 1 and falls to 12.2% at epoch 20. The Part 3 DS2 + CTC model starts at 80.9% and reaches 13.1% at epoch 30. LAS + CTC is above 100% for six epochs, then falls to 19.4% at epoch 16. RNN-T is measured on every third dev-clean utterance, the others on all of dev-clean](/images/rnnt/dev-wer.png)

RNN-T read words after one epoch: 62.0% dev WER, against 80.9% for the Part 3 model and 174% for LAS + CTC. It then fell steadily: 35.5% after epoch 2, 27.3% after epoch 3, 23.7% after epoch 4, and 12.6% at epoch 15. The best value was 12.1% at epoch 19, and the last was 12.2%. I evaluated the last checkpoint, as for Part 3.

The smoke test had made me plan a fallback: if dev WER was still near 100% after three epochs, add a CTC loss as Part 5 needed. It wasn't needed. My explanation, which I didn't test: the monotonic lattice gives the encoder a useful gradient from the first step, the same way CTC does, so there was nothing like LAS's stall.

The curve is below Part 3's at every epoch. With different dev subsets and one seed each, I read that as "at least as fast", not as a measured gap.

## What the model learned to align

To see the alignment, I computed the posterior probability that character $u$ of the reference is emitted at frame $t$, given the audio and the transcript. It's the occupancy of the forward-backward pass over the lattice, which I took as the gradient of $\log P(y \mid x)$ with respect to the log-probabilities. I recomputed it on the CPU in float32 for one test-clean utterance; the GPU evaluation ran in bf16, but the greedy output on the CPU matches the reference exactly.

![Alignment posterior for test-clean utterance 3575-170457-0031, 4.0 s, 101 frames, 57 characters: "on august twenty seventh eighteen thirty seven she writes". The probability mass forms a thin staircase from the bottom left to the top right, almost one cell wide. Orange rings mark where greedy decoding emitted each character and sit on the dark cells. In several places two rings sit on top of each other in the same column](/images/rnnt/alignment.png)

The posterior is almost a single path: for this utterance, the model puts nearly all the probability on one alignment. Greedy decoding (the orange rings) follows it closely. The path starts at frame 10 and ends at frame 82, and the model emits only blanks before and after that stretch.

Look at the columns with two rings. On 10 of the frames in this utterance, the model emits two characters at once. The pairs are "n" plus a space (twice), "st", "nt", "th" (twice), "gh", "ee", "he" and "wr": common letter pairs, and two word endings. The lattice allows this, and nothing in the loss penalizes it. I think this is the main reason for the results in the next section, though I didn't test it directly.

## Results

| | test-clean greedy | test-other greedy |
|---|---|---|
| WER | **12.68%** | **34.61%** |
| CER | 5.07% | 17.46% |
| Substitutions / deletions / insertions | 5,267 / 608 / 791 | 14,314 / 1,861 / 1,943 |
| Real-time factor (RTFx, batched on the GPU) | 958 | 1,068 |

Greedy decoding here means the standard RNN-T greedy search: at each frame, keep emitting the most likely character until blank wins, then move to the next frame, with a cap of 4 characters per frame.

| Utterance length | test-clean | test-other |
|---|---|---|
| under 5 s | 14.8% | 37.9% |
| 5–10 s | 12.6% | 34.2% |
| 10–15 s | 12.1% | 32.8% |
| over 15 s | 11.7% | 33.0% |

As with the earlier models, short utterances are the hardest. The longest bucket is no worse than the middle ones.

## The one-character-per-frame problem

I also ran two decoders that allow at most one character per frame: greedy with the cap set to 1, and a "modified" beam search with 8 hypotheses (Kang et al., 2023), which extends each hypothesis by either a blank or one character per frame and merges hypotheses with the same text.

| | test-clean WER | CER | deletions | test-other WER | CER | deletions | RTFx (test-clean) |
|---|---|---|---|---|---|---|---|
| Greedy, up to 4 characters per frame | **12.68%** | 5.07% | 608 | **34.61%** | 17.46% | 1,861 | 958 |
| Greedy, 1 character per frame | 34.99% | 16.26% | 6,819 | 52.95% | 28.39% | 8,118 | 1,734 |
| Modified beam search, beam 8, 1 character per frame | 32.60% | 15.12% | 6,506 | 49.70% | 26.55% | 7,739 | 329 |

Capping greedy decoding at one character per frame almost triples WER on test-clean, and the deletions go up elevenfold, from 608 to 6,819 words. The beam search recovers a little of that (34.99% → 32.60%), so the search itself works, but it can't get past the same cap. **The beam search is about 20 points worse than plain greedy decoding on test-clean.** That is a limitation of my decoder, not of RNN-T: standard transducer beam search (Graves, 2012) allows several characters per frame, and I didn't implement that version.

Why does the cap hurt so much? It's not that the speech is too fast on average. The test-clean references have 281,530 characters over 487,781 encoder frames, or 0.577 characters per frame (dev-clean: 0.593). No single test utterance needs more than one character per frame on average; the highest is 0.875 on test-clean and 0.934 on test-other. A decoder that emits one character per frame has enough room in principle.

The trained model doesn't spread its characters out evenly, though. The greedy decoder's emission statistics show how it uses the frames:

![Share of encoder frames by the number of characters greedy decoding emitted on them. test-clean: 52.8% of frames emit nothing, 38.1% emit one character, 8.1% two, 0.96% three, 0.09% four (the cap). test-other is similar: 55.0%, 35.8%, 8.0%, 1.1% and 0.13%](/images/rnnt/symbols-per-frame.png)

On test-clean, the greedy decoder emits characters on only 47% of the frames, and 44,606 frames (9.1%) get two or more. Of the 280,441 characters it emits, 50,204, or 17.9%, are the second, third or fourth character on their frame (19.0% on test-other). The loss never asked the model to space its characters one per frame, and in the alignment plot above it packs letter pairs onto one frame instead.

A one-character decoder has to emit those characters on later frames instead. The model was never trained for that situation, and the deletion counts suggest it often skips the character instead of moving it to the next frame. That's my reading of the counts and the saved examples; I didn't trace individual decodes to confirm it. The two examples below are typical of the saved outputs:

```
REF          stuff it into you his belly counselled him
greedy       stuff it into you his belly counseled him
1 per frame  stuff into you his belly counselem

REF          a cold lucid indifference reigned in his soul
greedy       a cold lucid indifference reigned in his soul
1 per frame  a cold lucid indifference reigned his soul
```

Both one-per-frame decoders give the same output on these two; short words like "it" and "in" vanish.

The cap of 4 for normal greedy decoding matters much less: 448 frames on test-clean (0.09%) reached it. The decoder moves on after the fourth character, so any further character on those frames had to come out later or not at all; I didn't count how often that happened.

I didn't save per-utterance outputs, so I can't test whether the one-per-frame decoders do worse on faster speakers. By length, the cap costs 20 to 23.4 points of WER on test-clean in every bucket, slightly less for the longest utterances.

Two ways to fix this would be a beam search that allows several characters per frame, or training with a constraint that matches the decoder. I tried neither.

## Against the earlier models

![Test WER for the Part 3 DS2 + CTC model (greedy, and with the Part 4 4-gram and lexicon), LAS + CTC 0.3 with beam 8 from Part 5, and RNN-T with three decoders. On test-clean: 13.77, 11.67, 16.87, 12.68 (RNN-T greedy), 32.60 (RNN-T beam 8, one character per frame) and 34.99 (RNN-T greedy, one character per frame). On test-other: 37.59, 35.08, 40.86, 34.61, 49.70 and 52.95](/images/rnnt/test-wer.png)

| Model | Parameters | Training | test-clean WER | test-other WER |
|---|---|---|---|---|
| DS2 + CTC, greedy (Part 3) | 30.2M | 30 epochs, 2.9 h | 13.77% | 37.59% |
| DS2 + CTC, 4-gram + lexicon (Part 4) | same model | same | **11.67%** | 35.08% |
| LAS + CTC 0.3, beam 8 (Part 5) | 34.2M | 16 epochs, 3.0 h | 16.87% | 40.86% |
| **RNN-T, greedy** | 32.3M | 20 epochs, 2.19 h | 12.68% | **34.61%** |
| RNN-T, beam 8, 1 character per frame | same model | same | 32.60% | 49.70% |

With greedy decoding and no external language model, RNN-T is 1.09 points better than the Part 3 CTC model on test-clean and 2.98 points better on test-other, both about 8% relative. It is also ahead of the CTC model with a 4-gram and a lexicon on test-other (34.61% against 35.08%), though not on test-clean (12.68% against 11.67%). It beats LAS + CTC with beam search by 4.2 points on test-clean and 6.3 on test-other.

How much of this to believe:

- **Same data, comparable encoders.** All three trained on the same 100.3 hours with the same features and augmentation. RNN-T's encoder is the same size as the whole DS2 model, but it runs at 40 ms per frame against DS2's 20 ms. RNN-T trained for less time (2.19 h against 2.9 h).
- **One seed each.** I don't know how much any of these models varies between seeds, so I can't say whether a 1.09-point gap on test-clean is larger than that variation.
- **Corpus WER only.** None of the evaluations saved per-utterance outputs, so I couldn't run a paired or bootstrap test against DS2. The comparison is of corpus WER on the same test sets, nothing more.
- **Untuned.** I copied Part 5's learning rate, schedule and augmentation and didn't tune anything for RNN-T.

Here are the three test-clean utterances from Part 5, with the outputs of each model. All outputs are copied from the saved evaluation results (each evaluation keeps its first 8 test-clean outputs). The recordings are the original 16 kHz audio saved as 64 kbps MP3, with no level normalization.

<table>
<thead><tr><th>Reference</th><th>DS2 + CTC, greedy</th><th>LAS + CTC, beam 8</th><th>RNN-T, greedy</th><th>RNN-T, beam 8 (1 per frame)</th><th>Audio</th></tr></thead>
<tbody>
<tr><td>stuff it into you his belly counselled him</td><td>stuff at into you his belly counseled him</td><td>stuff it into you his belly counselled him</td><td>stuff it into you his belly counseled him</td><td>stuff into you his belly counselem</td><td><audio controls preload="none" src="/audio/speech6/1089-134686-0001-counselled.mp3"></audio></td></tr>
<tr><td>hello bertie any good in your mind</td><td>hellowberty any good in your mind</td><td>hellow barty and he good in your mind</td><td>helberty and he good in your mind</td><td>helberty any good you mind</td><td><audio controls preload="none" src="/audio/speech6/1089-134686-0003-hello-bertie.mp3"></audio></td></tr>
<tr><td>a cold lucid indifference reigned in his soul</td><td>a cold lucid indifference areigned in his soul</td><td>a cold lucid indifference arranged in his soul</td><td>a cold lucid indifference reigned in his soul</td><td>a cold lucid indifference reigned his soul</td><td><audio controls preload="none" src="/audio/speech6/1089-134686-0007-reigned.mp3"></audio></td></tr>
</tbody>
</table>

Audio: LibriSpeech (CC BY 4.0), utterances 1089-134686-0001, 1089-134686-0003 and 1089-134686-0007 (3.3 s, 2.7 s and 4.3 s).

RNN-T greedy gets the third sentence exactly right, where the CTC model wrote the non-word "areigned" and LAS + CTC wrote "arranged". It shares DS2's "counseled" for "counselled" and LAS's "and he" for "any". These are three examples, not a measurement; I didn't count non-words over the test sets for RNN-T.

## Takeaways

- An RNN-Transducer with the Part 5 encoder, a small LSTM prediction network and an additive joint (32.3M parameters), trained for 2.19 hours on 100 hours with no auxiliary loss, reaches **12.68% WER on test-clean and 34.61% on test-other** with greedy decoding and no language model.
- That is better than the Part 3 CTC model with greedy decoding (13.77% / 37.59%) and better than LAS + CTC with beam search (16.87% / 40.86%), on the same data and with less training time. It's one seed and corpus WER only.
- Unlike LAS, it never stalled: 62.0% dev WER after one epoch, with no CTC loss.
- The loss is a sum over all alignments, so a low loss doesn't guarantee a decodable model: a 32-utterance overfit test reached 0.087 nats per character and still decoded to nothing.
- The trained model puts two or more characters on 9.1% of the frames. My one-character-per-frame beam search can't follow it and gets 32.60% on test-clean, 20 points worse than greedy decoding. That's my decoder's limitation, not RNN-T's.
- This encoder is bidirectional, so this model doesn't stream, and I didn't measure streaming WER.

**Next:** Part 7 replaces the BiLSTM encoder with a Conformer.

## References

1. Graves, A. "Sequence Transduction with Recurrent Neural Networks." ICML 2012 Workshop on Representation Learning. [arXiv:1211.3711](https://arxiv.org/abs/1211.3711)
2. Graves, A., Fernández, S., Gomez, F., and Schmidhuber, J. "Connectionist Temporal Classification." ICML 2006.
3. Chan, W., Jaitly, N., Le, Q., and Vinyals, O. "Listen, Attend and Spell." ICASSP 2016. [arXiv:1508.01211](https://arxiv.org/abs/1508.01211)
4. Kang, W., et al. "Fast and Parallel Decoding for Transducer." ICASSP 2023. [arXiv:2211.00484](https://arxiv.org/abs/2211.00484)
5. Xu, H., et al. "Efficient Sequence Transduction by Jointly Predicting Tokens and Durations." ICML 2023. [arXiv:2304.06795](https://arxiv.org/abs/2304.06795)
6. Panayotov, V., Chen, G., Povey, D., and Khudanpur, S. "LibriSpeech: An ASR corpus based on public domain audio books." ICASSP 2015. [OpenSLR 12](https://www.openslr.org/12)
