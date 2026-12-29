---
title: "Text-to-Speech, Part 3: Tacotron 2 and the Attention Alignment Problem"
date: 2026-03-22 10:00:00
mathjax: true
toc: true
tags:
  - machine-learning
  - speech
  - tts
  - nlp
  - pytorch
categories:
  - Machine Learning
---

After 10,000 training steps my Tacotron 2 was getting steadily better at predicting speech, and its attention was still parked on the same few characters for the whole sentence. By step 15,000 the attention plot looked completely different.

![Attention matrices for LJ006-0136 at steps 5,000, 13,000, 15,000 and 60,000. At 5,000 the attention is spread in horizontal bands over a few characters. At 13,000 a blurry diagonal has formed. At 15,000 and 60,000 it is a sharp, monotonic line](/images/tts3/alignment-snapshots.png)

That's one held-out sentence, LJ006-0136 (*"These wardsmen, besides thus ruling the roast, had numerous special privileges, if such they can be called."*), at four points in training. At step 5,000 the attention sits in horizontal bands: every decoder step looks at the same few characters, wherever it is in the sentence. At 13,000 there's a blurry diagonal. By 15,000 it's a sharp line with short flat stretches where the decoder spends several steps on one character.

[Part 1](/2026/02/15/tts-1-griffin-lim/) turned mel spectrograms into audio and [Part 2](/2026/03/01/tts-2-text-front-end/) prepared the text. This post is the piece in between: I trained Tacotron 2 (Shen et al., 2018) from scratch on LJSpeech, on one laptop GPU, for 60,000 steps, and tracked exactly when it learned to read.

<!-- more -->

## Why 55 characters become 294 frames

*"The various wards were all about eleven feet in height,"* is 55 characters. Its recording is 294 mel frames. Each character covers a different number of frames: a stressed vowel lasts longer than a consonant, and a comma can be a long pause or nothing.

One way to handle this is to predict a duration for every input symbol and stretch the input to match, which needs duration labels from a forced aligner. FastSpeech 2 (Part 5) does that. Tacotron instead lets an autoregressive decoder generate frames step by step and, at each step, *attend* over the characters to decide which part of the text it's reading. No labels needed. The catch is that this alignment is also how Tacotron fails. If attention skips a word, the audio skips it. If it gets stuck, the decoder repeats a sound until it hits the length limit.

## How Tacotron keeps its place

I used the paper's architecture at the paper's sizes:

| Part | What it does | Parameters |
|---|---|---|
| **Encoder** | 512-dim character embedding, 3 convolutions (kernel 5), a bidirectional LSTM | 5.53M |
| **Decoder** | a 2-layer prenet (256), an attention LSTM and a decoder LSTM (1,024 each), location-sensitive attention, a projection to mel frames and a stop token | 18.38M |
| **Post-net** | 5 convolutions that add a residual correction to the decoder's mel | 4.35M |
| **Total** | | **28.26M** |

The input is LJSpeech's normalized text as lowercase characters plus punctuation, as in the paper.

At decoder step $t$, the attention LSTM's state $s_t$ scores every encoder output $h_j$:

<div>
$$e_{t,j} = w^\top \tanh\big(W s_t + V h_j + U f_{t,j}\big) + b, \qquad \alpha_{t} = \mathrm{softmax}(e_{t})$$
</div>

The weights $\alpha_{t,j}$ say how much the decoder reads character $j$ at step $t$, and the context vector is $\sum_j \alpha_{t,j} h_j$. The first two terms are content-based attention: they match what the decoder wants against what each character is. The bidirectional encoder gives each character some context, but nothing in those two terms says where the decoder was a moment ago. The third term does. $f_{t,j}$ comes from 32 convolution filters (width 31) run over the previous step's attention weights and the running sum of all earlier ones. So the attention can see where it was and how much of the text it has already used, and "move forward a little" becomes an easy pattern to learn.

## Training on a laptop

A few changes from the paper. Dropout 0.1 on the two decoder LSTM states replaces zoneout, as in NVIDIA's reference implementation. The stop-token loss weights positive frames 5×, because each utterance has only one or a few of them. And two changes to fit the laptop:

- **Reduction factor $r=2$**: the decoder emits two frames per step, so a sentence takes half as many decoder steps. On the laptop's RTX 3080 (16 GB) at batch 48, $r=1$ ran at 0.71 steps/s and $r=2$ at 1.48 steps/s, both in bf16.
- **bf16 autocast**, which matched fp32 closely in a short check.

The loss is mean squared error on both the decoder's and the post-net's mel, plus binary cross-entropy for the stop token. Adam at $10^{-3}$, held for the first 18,000 steps and then decayed exponentially to $10^{-5}$, gradient norm clipped at 1. The training set is the 13,000 LJSpeech clips (23.76 hours) left after removing the series' 100 held-out sentences. 60,000 steps at batch 48 took about 11 hours.

## The 2,500 steps where it learned to read

Every 500 steps I ran the 100 held-out sentences with teacher forcing and logged three alignment numbers. Teacher forcing means the decoder gets the real previous audio as input instead of its own prediction (with $r=2$, the last real frame of the previous pair).

- **Focus**: the average over decoder steps of the largest attention weight. It's 1 when every step attends to a single character.
- **Diag**: the share of attention within ±10% of the straight diagonal from the first character to the last. Uniform attention scores about 0.2. A good alignment isn't perfectly straight, because speaking rate varies, but it stays close.
- **Cover**: the share of characters that are the top choice of at least one decoder step. An alignment that skips words has low cover.

The model never trained on these sentences, and I didn't use them to pick a checkpoint: the evaluation uses the final step.

![Validation loss and alignment metrics over 60,000 steps. Mel loss falls steadily. Focus, diag and cover stay low until about step 12,000, then jump: focus crosses 0.3 at 13.5k and 0.5 at 15k. They end at focus 0.67, diag 0.86, cover 0.95](/images/tts3/training-curves.png)

For the first 10,000 steps the mel loss falls, but diag stays at 0.17–0.19, the uniform-attention level. The attention isn't random (focus and cover move a little), but there's no monotonic alignment. My guess is that the decoder is learning what LJSpeech sounds like on average, predicting the next frame from the previous one without following the text.

| Step | Focus | Diag | Cover | Decoder mel loss |
|---|---|---|---|---|
| 10,000 | 0.16 | 0.19 | 0.16 | 0.709 |
| 12,500 | 0.17 | 0.34 | 0.30 | 0.709 |
| 13,000 | 0.21 | 0.50 | 0.52 | 0.661 |
| 15,000 | 0.51 | 0.75 | 0.92 | 0.568 |
| 60,000 | 0.67 | 0.86 | 0.95 | 0.434 |

Look at 10,000 and 12,500. The mel loss is 0.709 at both while diag nearly doubles. The alignment starts forming before the loss notices. Then the loss drops to 0.57 by step 15,000. Once the decoder knows which character it's on, it predicts the frames much better.

One oddity: the teacher-forced validation stop-token loss spiked from 0.011 at step 11,000 to 3.68 at step 18,000, while the training stop loss kept falling. It settled below 0.15 from step 26,500 and ended at 0.0053. The timing matches the alignment forming, but I didn't establish why it happened.

This is one run with one seed. Another seed, batch size or learning rate could move the transition or prevent it.

## Does it work without teacher forcing?

For evaluation the model runs free: each decoder step gets its own previous output, and generation ends when the stop probability passes 0.5, or at 1,000 frames. Prenet dropout stays on at inference, as in the paper. The predicted mels go through the same vocoder as the real ones: fast Griffin-Lim, 32 iterations, from Part 1.

| Condition | WER | CER | UTMOS (95% CI) | Speaker similarity |
|---|---|---|---|---|
| Real recording (Part 0) | 1.97% | 0.71% | 4.37 (4.35–4.39) | (0.959 to another clip) |
| Ground-truth mel, fast GL ×32 | 1.97% | 0.70% | 2.10 (2.02–2.18) | 0.981 |
| **Tacotron 2 mel, fast GL ×32** | **2.65%** | **0.92%** | **1.39 (1.36–1.42)** | **0.949** |

Speaker similarity is measured against the original recording of the same sentence.

The middle row puts each test sentence's *real* mel through Griffin-Lim, so it's the baseline for this vocoder: a model that predicted the real mel exactly would score about 2.10. That UTMOS matches Part 1. Part 1's WER for this condition was 2.2%, with a different random starting phase. It isn't a hard ceiling (a different predicted mel could in principle score higher), but it shows how much of the gap to real speech belongs to Griffin-Lim.

Whisper made few extra mistakes. On 82 of the 100 sentences the two mel conditions have the same WER. Tacotron is worse on 13 and better on 5, usually by one word: "access" came back as "axis", "FBI" as "FBA". UTMOS tells a different story. It falls from 2.10 to 1.39, and Tacotron scores lower than the real mel on all 100 sentences. Part 0 found that UTMOS bottoms out around 1.3, so 1.39 is close to the floor, and the metric can't say how far below the baseline the model really is.

Tacotron's 100 outputs total 608.5 s against 636.1 s for the recordings, 4.3% shorter. All 100 generations ended before the frame limit: the longest output is 860 frames, against 869 for the longest recording. The mean focus of the free-running attention is 0.673, close to the teacher-forced 0.669, so the attention stays about as concentrated at inference. I didn't measure free-running diag or cover.

### Listening samples

The first three test sentences, each through both conditions. The players are 64 kbps MP3 previews of the scored 16 kHz audio, with no level normalization. The numbers are for these clips only. LJSpeech is in the public domain (Keith Ito, 2017).

<table>
<thead><tr><th>Sentence</th><th>Condition</th><th>WER</th><th>UTMOS</th><th>Audio</th></tr></thead>
<tbody>
<tr><td rowspan="2">LJ001-0019: <i>"and which developed more completely and satisfactorily on the side of the "lower-case" than the capital letters;"</i></td><td>Tacotron 2 + GL</td><td>0%</td><td>1.32</td><td><audio controls preload="none" src="/audio/tts3/tacotron2-LJ001-0019.mp3"></audio></td></tr>
<tr><td>Ground-truth mel + GL</td><td>0%</td><td>2.21</td><td><audio controls preload="none" src="/audio/tts3/gt-mel-LJ001-0019.mp3"></audio></td></tr>
<tr><td rowspan="2">LJ002-0045: <i>"The various wards were all about eleven feet in height,"</i></td><td>Tacotron 2 + GL</td><td>0%</td><td>1.39</td><td><audio controls preload="none" src="/audio/tts3/tacotron2-LJ002-0045.mp3"></audio></td></tr>
<tr><td>Ground-truth mel + GL</td><td>0%</td><td>2.57</td><td><audio controls preload="none" src="/audio/tts3/gt-mel-LJ002-0045.mp3"></audio></td></tr>
<tr><td rowspan="2">LJ003-0141: <i>"Felons who could pay the price were permitted, irrespective of their character or offenses,"</i></td><td>Tacotron 2 + GL</td><td>0%</td><td>1.33</td><td><audio controls preload="none" src="/audio/tts3/tacotron2-LJ003-0141.mp3"></audio></td></tr>
<tr><td>Ground-truth mel + GL</td><td>14.3%</td><td>2.37</td><td><audio controls preload="none" src="/audio/tts3/gt-mel-LJ003-0141.mp3"></audio></td></tr>
</tbody>
</table>

The Tacotron version of LJ003-0141 is 446 frames against 565 for the ground truth, 21% shorter, the second-largest gap in the test set. Whisper still got every word.

## The name Whisper got wrong three times

I checked for two kinds of failure: generation that never stops, and sentences with WER over 50%. None hit the length limit. One crossed the WER threshold: LJ031-0024, *"Gene C. Akin;"*, which Whisper transcribed as "Jean C. Aiken." for 66.7% WER. It transcribed the ground-truth-mel audio the same way, with the same 66.7%, and Part 0 found the same mishearing on the real recording. That's Whisper's spelling of a name. Tacotron's version is also shorter, 138 frames against 181, so I can't call the clip flawless either.

These checks catch a model that loses its place entirely. They don't catch a skipped or repeated word inside a long sentence, and the test sentences are short (the longest is 10.1 s) and from the same books as the training data. Tacotron's attention failures are known to show up on long or unusual inputs, which this test doesn't cover.

## Next: how much was Griffin-Lim's fault?

If I trained Tacotron 2 again, the first thing on the dashboard would be an attention plot. The mel loss had been falling for 10,000 steps before the model started following the text, and between steps 10,000 and 12,500 it was flat at about 0.71 while the alignment was already forming.

That leaves one uncomfortable number. Whisper got almost every word right, yet the synthesized speech scored 1.39 on UTMOS, and even the real mels only reached 2.10 through Griffin-Lim. In [Part 4](/2026/04/12/tts-4-neural-vocoders-hifigan/) I keep the exact same Tacotron predictions and change only the vocoder.

## References

1. Shen, J., et al. "Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram Predictions" (Tacotron 2). ICASSP 2018. [arXiv:1712.05884](https://arxiv.org/abs/1712.05884)
2. Wang, Y., et al. "Tacotron: Towards End-to-End Speech Synthesis." Interspeech 2017. [arXiv:1703.10135](https://arxiv.org/abs/1703.10135)
3. Chorowski, J., et al. "Attention-Based Models for Speech Recognition." NeurIPS 2015. [arXiv:1506.07503](https://arxiv.org/abs/1506.07503)
4. NVIDIA. "Tacotron 2 (without wavenet)." [github.com/NVIDIA/tacotron2](https://github.com/NVIDIA/tacotron2)
5. Ito, K., and Johnson, L. "The LJ Speech Dataset." 2017. [keithito.com/LJ-Speech-Dataset](https://keithito.com/LJ-Speech-Dataset/)
6. Griffin, D., and Lim, J. "Signal Estimation from Modified Short-Time Fourier Transform." IEEE TASSP, 1984.
7. Perraudin, N., Balazs, P., and Søndergaard, P. L. "A Fast Griffin-Lim Algorithm." IEEE WASPAA, 2013.
8. Ren, Y., et al. "FastSpeech 2: Fast and High-Quality End-to-End Text to Speech." ICLR 2021. [arXiv:2006.04558](https://arxiv.org/abs/2006.04558)
