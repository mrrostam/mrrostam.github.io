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

[Part 1](/2026/02/15/tts-1-griffin-lim/) turned mel spectrograms back into audio, and [Part 2](/2026/03/01/tts-2-text-front-end/) turned raw text into something a model can read. This post builds the piece in between: an **acoustic model** that maps characters to a mel spectrogram. I trained Tacotron 2 (Shen et al., 2018) from scratch on LJSpeech, on one laptop GPU, for 60,000 steps.

The hard part of Tacotron 2 is **alignment**. Nothing in the data says which character each audio frame belongs to, so the model has to learn that with attention. For the first 10,000 steps it doesn't. Then, between steps 12,500 and 15,000, a clean diagonal appears.

The results, on the same 100 held-out sentences as every part of this series:

- Whisper WER 2.65%, against 1.97% when the *real* mel spectrograms go through the same vocoder.
- UTMOS 1.39, against 2.10 for the real mels. Both go through Griffin-Lim, which caps the quality. No neural vocoder was available offline, so that comparison waits for Part 4.

<!-- more -->

## From characters to frames

A TTS acoustic model has a length problem. The sentence *"The various wards were all about eleven feet in height,"* is 55 characters. Its recording is 294 mel frames. Each character covers a different number of frames: a vowel in a stressed word lasts longer than a consonant, and a comma can be a long pause or nothing.

There are two ways to handle this:

- **Explicit durations.** Predict how many frames each input symbol gets, then stretch the input to match. This needs duration labels from somewhere, usually a forced aligner. FastSpeech 2 (Part 5) works this way.
- **Learned alignment.** Let an autoregressive decoder generate frames one at a time and, at each step, *attend* to the characters, choosing for itself which part of the text it's reading. No labels needed. This is Tacotron's approach.

Learned alignment is elegant, and it's also the main way Tacotron fails. If the attention skips a word, the audio skips it. If it gets stuck, the decoder repeats a sound until it hits the length limit. If it never forms at all, the model mumbles.

## The model

I followed the paper's architecture, at the paper's sizes:

| Part | What it does | Parameters |
|---|---|---|
| **Encoder** | 512-dim character embedding, 3 convolutions (kernel 5), a bidirectional LSTM | 5.53M |
| **Decoder** | a 2-layer prenet (256), an attention LSTM and a decoder LSTM (1,024 each), location-sensitive attention, a projection to mel frames and a stop token | 18.38M |
| **Post-net** | 5 convolutions that add a residual correction to the decoder's mel | 4.35M |
| **Total** | | **28.26M** |

The input is characters, as in the paper: lowercase letters, 11 punctuation marks, a space and an end-of-sentence symbol. Part 2 ended on this choice. LJSpeech's text is already normalized, so on the test sentences the front end has nothing to do.

### Location-sensitive attention

At decoder step $t$, the attention LSTM's state $s_t$ scores every encoder output $h_j$:

<div>
$$e_{t,j} = w^\top \tanh\big(W s_t + V h_j + U f_{t,j}\big) + b, \qquad \alpha_{t} = \mathrm{softmax}(e_{t})$$
</div>

The weights $\alpha_{t,j}$ say how much the decoder reads character $j$ at step $t$, and the context vector is $\sum_j \alpha_{t,j} h_j$. The first two terms are ordinary content-based attention, which has no notion of order: "the" at the start and "the" at the end of a sentence look the same. The third term, $f_{t,j}$, fixes that. It comes from 32 convolution filters (width 31) run over the previous step's weights and the sum of all earlier weights. The attention can see where it was and how much of the text it has already used up, so moving forward a little is easy to learn.

### Departures from the paper

All of them are standard in NVIDIA's reference implementation, except the last two, which were about fitting the run on this laptop:

- dropout 0.1 on the two decoder LSTM states instead of zoneout;
- the stop-token loss weights positive frames 5×, because each utterance has only one or a few of them;
- **reduction factor $r=2$**: the decoder emits two frames per step, so a sentence takes half as many decoder steps. In a benchmark on the laptop's RTX 3080 (16 GB) at batch 48, $r=1$ ran at 0.71 steps/s and $r=2$ at 1.48 steps/s, both in bf16;
- **bf16 autocast**. In a 200-step check against fp32 the losses matched closely (mel 3.08 vs. 3.05).

The loss is the mean squared error of the decoder's mel and of the post-net's mel against the real log-mel, plus binary cross-entropy for the stop token. Adam at learning rate $10^{-3}$, held for the first 18,000 steps (30% of the run) and then decayed exponentially to $10^{-5}$. Gradient norm clipped at 1.

The training set is the 13,000 LJSpeech clips (23.76 hours) left after removing the series' 100 held-out sentences. The run took about 11 hours: 60,000 steps at batch 48, roughly 221 passes over the data, averaging 1.52 steps/s with a peak of 8.2 GB of GPU memory. No step had a non-finite loss.

## Measuring alignment

Every 500 steps I ran the 100 held-out sentences through the model with teacher forcing (the decoder sees the real previous frame) and recorded the losses and three alignment numbers. For one sentence with $N$ decoder steps and $J$ characters:

<div>
$$\text{focus} = \frac{1}{N}\sum_{t=1}^{N} \max_j \alpha_{t,j}, \qquad \text{diag} = \frac{1}{N}\sum_{t=1}^{N} \sum_{j:\ \left|\frac{t-1}{N-1} - \frac{j-1}{J-1}\right| \le 0.1} \alpha_{t,j}, \qquad \text{cover} = \frac{\big|\{\arg\max_j \alpha_{t,j}\}_{t=1}^{N}\big|}{J}$$
</div>

- **Focus** is 1 when every decoder step attends to a single character, and $1/J$ for uniform attention.
- **Diag** is the share of attention within ±10% of the straight diagonal. Uniform attention scores about 0.2. A good alignment isn't perfectly straight, because speaking rate varies within a sentence, but it stays near the diagonal.
- **Cover** is the share of characters that are the top choice of at least one decoder step. An alignment that skips words has low cover.

These 100 sentences are the same ones used for the final evaluation. The model never trained on them, and I didn't pick a checkpoint with them: the evaluation uses the final step.

## When the alignment emerged

![Validation loss and alignment metrics over 60,000 steps. Mel loss falls steadily. Focus, diag and cover stay near their chance levels until about step 12,000, then jump: focus crosses 0.3 at 13.5k and 0.5 at 15k. They end at focus 0.67, diag 0.86, cover 0.95](/images/tts3/training-curves.png)

For the first 10,000 steps the mel loss falls but the attention doesn't learn anything. Diag stays at 0.17–0.19 from step 500 to step 10,000, which is the chance level for uniform attention. Presumably the decoder is learning what LJSpeech sounds like *on average*, predicting the next frame from the previous one without knowing what the text says.

Then the alignment forms quickly:

| Step | Focus | Diag | Cover | Decoder mel loss |
|---|---|---|---|---|
| 10,000 | 0.16 | 0.19 | 0.16 | 0.709 |
| 12,500 | 0.17 | 0.34 | 0.30 | 0.709 |
| 13,000 | 0.21 | 0.50 | 0.52 | 0.661 |
| 13,500 | 0.33 | 0.64 | 0.76 | 0.625 |
| 14,000 | 0.43 | 0.71 | 0.88 | 0.589 |
| 15,000 | 0.51 | 0.75 | 0.92 | 0.568 |
| 60,000 | 0.67 | 0.86 | 0.95 | 0.434 |

Focus crossed 0.3 at step 13,500, diag crossed 0.7 at step 14,000, and focus crossed 0.5 at step 15,000. The jump is also visible in the mel loss: it had been flat at about 0.71 for 2,500 steps and dropped to 0.57 by step 15,000. Once the decoder knows which character it's on, it can predict the frames much better.

Here is the attention for one held-out sentence, LJ006-0136 (*"These wardsmen, besides thus ruling the roast, had numerous special privileges, if such they can be called."*), at four points in training:

![Attention matrices for LJ006-0136 at steps 5,000, 13,000, 15,000 and 60,000. At 5,000 the attention is spread in horizontal bands over a few characters. At 13,000 a blurry diagonal has formed. At 15,000 and 60,000 it is a sharp, monotonic line](/images/tts3/alignment-snapshots.png)

At step 5,000 the attention sits in horizontal bands: every decoder step looks at the same few characters, wherever it is in the sentence. At step 13,000 there is a blurry diagonal. By step 15,000 it's a sharp line with small flat stretches, where the decoder spends several steps on one character. The step 60,000 matrix is sharper still but has the same shape.

One thing I can't fully explain: the teacher-forced stop-token loss on the validation set went from 0.011 at step 11,000 up to 3.68 at step 18,000, while the training stop-token loss kept falling smoothly. It stayed high and noisy until about step 25,000, settled below 0.15 from step 26,500 on, and ended at 0.0053. The timing matches the alignment forming. Validation runs in eval mode, so dropout is off and batch norm uses its running statistics, and either could make the stop logits behave differently while the model is changing fast. I didn't investigate further, because the final model stops correctly on all 100 sentences (below).

## Results

For evaluation the model runs free: each decoder step gets its own previous output, and generation ends when the stop token's probability passes 0.5, or at 1,000 frames. Prenet dropout stays on at inference, as in the paper. The predicted mels go through the same vocoder as the real ones: fast Griffin-Lim, 32 iterations, from Part 1.

![Whisper WER and UTMOS. Real recording: 1.97%, 4.37. Ground-truth mel through fast Griffin-Lim: 1.97%, 2.10. Tacotron 2 mel through fast Griffin-Lim: 2.65%, 1.39](/images/tts3/results.png)

| Condition | WER | CER | UTMOS (95% CI) | Speaker similarity |
|---|---|---|---|---|
| Real recording (Part 0) | 1.97% | 0.71% | 4.37 (4.35–4.39) | (0.959 to another clip) |
| Ground-truth mel, fast GL ×32 | 1.97% | 0.70% | 2.10 (2.02–2.18) | 0.981 |
| **Tacotron 2 mel, fast GL ×32** | **2.65%** | **0.92%** | **1.39 (1.36–1.42)** | **0.949** |

Speaker similarity is measured against the original recording of the same sentence.

**Griffin-Lim sets the ceiling here.** The middle row uses the *real* mel spectrogram of each test sentence, so it's what a model that predicted the real mel exactly would score with this vocoder. Its UTMOS is 2.10, matching Part 1's 2.10 for the same condition. A perfect Tacotron would still score about 2.1. I wanted a neural vocoder row as well. It wasn't possible offline: the installed torchaudio ships no HiFi-GAN or WaveGlow model, its one LJSpeech vocoder (WaveRNN) expects different mel settings (hop 275, FFT size 2,048, lowest frequency 40 Hz) than mine (hop 256, FFT size 1,024, 0–8,000 Hz), and NVIDIA's WaveGlow checkpoint wasn't downloaded. So this post only compares mels against mels through the same vocoder, and Part 4 trains one.

Against that ceiling:

- **Intelligibility is close.** WER is 2.65% against 1.97%. On 82 of the 100 sentences the two conditions have the same WER. Tacotron is worse on 13 and better on 5. Where it's worse, Whisper's transcript usually differs on one word: "subpoenaed" came back as "saponade", "St. Sepulchre's" as "set sepulchres", "access" as "axis", "probative" as "provative", "FBI" as "FBA". Some of these words are rare in the training text: "subpoenaed" never appears in it, and "Sepulchre's" appears once. Others aren't: "access" appears 34 times and "FBI" 164 times. So rarity explains some of the gap, not all of it.
- **Naturalness drops.** UTMOS falls from 2.10 to 1.39, and Tacotron scores lower than the real mel on all 100 sentences. The post-net's validation loss ended at 0.307, so the predicted mels are still measurably different from the real ones, even with teacher forcing. A caveat on the scale: Part 0 found UTMOS saturates around 1.3 (10 dB noise scored 1.43, random phase 1.29), so 1.39 is close to the floor, and the metric can't say much about how far below the ceiling the model really is.
- **Speaker similarity** is 0.949 against 0.981. For scale, Part 0 found two different recordings of the same speaker score 0.959 and different speakers 0.710 (a slightly different comparison: there the reference was another clip, here it's the same sentence).
- **Timing.** Tacotron's 100 outputs total 608.5 s against 636.1 s for the recordings, 4.3% shorter. 68 of the 100 are shorter than the recording. Per sentence, the length ratio ranges from 0.76 to 1.15.
- **Alignment holds at inference.** The mean focus of the free-running attention is 0.673, about the same as the teacher-forced 0.669.

### Listening samples

The first three of the 100 test sentences, each through both conditions. The files are the exact audio that was scored: 16 kHz, no level normalization, saved as 64 kbps MP3. The numbers are for these clips only. LJSpeech is in the public domain (Keith Ito, 2017); the clips are LJ001-0019, LJ002-0045 and LJ003-0141.

<table>
<thead><tr><th>Sentence</th><th>Condition</th><th>WER</th><th>UTMOS</th><th>Whisper heard</th><th>Audio</th></tr></thead>
<tbody>
<tr><td rowspan="2">LJ001-0019: <i>"and which developed more completely and satisfactorily on the side of the "lower-case" than the capital letters;"</i></td><td>Tacotron 2 + GL</td><td>0%</td><td>1.32</td><td>and which developed more completely and satisfactorily on the side of the lower case than the capital letters</td><td><audio controls preload="none" src="/audio/tts3/tacotron2-LJ001-0019.mp3"></audio></td></tr>
<tr><td>Ground-truth mel + GL</td><td>0%</td><td>2.21</td><td>and which developed more completely and satisfactorily on the side of the lower case than the capital letters.</td><td><audio controls preload="none" src="/audio/tts3/gt-mel-LJ001-0019.mp3"></audio></td></tr>
<tr><td rowspan="2">LJ002-0045: <i>"The various wards were all about eleven feet in height,"</i></td><td>Tacotron 2 + GL</td><td>0%</td><td>1.39</td><td>The various wards were all about 11 feet in height.</td><td><audio controls preload="none" src="/audio/tts3/tacotron2-LJ002-0045.mp3"></audio></td></tr>
<tr><td>Ground-truth mel + GL</td><td>0%</td><td>2.57</td><td>The various wards were all about 11 feet in height,</td><td><audio controls preload="none" src="/audio/tts3/gt-mel-LJ002-0045.mp3"></audio></td></tr>
<tr><td rowspan="2">LJ003-0141: <i>"Felons who could pay the price were permitted, irrespective of their character or offenses,"</i></td><td>Tacotron 2 + GL</td><td>0%</td><td>1.33</td><td>Felons who could pay the price were permitted irrespective of their character or offenses.</td><td><audio controls preload="none" src="/audio/tts3/tacotron2-LJ003-0141.mp3"></audio></td></tr>
<tr><td>Ground-truth mel + GL</td><td>14.3%</td><td>2.37</td><td>Felons who could pay the price or permitted irrespective of their character or offenses or</td><td><audio controls preload="none" src="/audio/tts3/gt-mel-LJ003-0141.mp3"></audio></td></tr>
</tbody>
</table>

The Tacotron version of LJ003-0141 is 5.17 s long against 6.55 s for the ground-truth version: 446 frames instead of 565, 21% shorter. That's the second-largest gap in the test set. Whisper still got every word.

## The one failure

I counted two kinds of failure: generation that never stops (hits the 1,000-frame limit) and sentences with WER over 50%. **No sentence hit the length limit.** The longest real recording in the test set is 869 frames, and the longest Tacotron output is 860. That's the classic attention failure, and it didn't happen on these 100 sentences.

**One sentence had WER over 50%**: LJ031-0024, *"Gene C. Akin;"*. Whisper transcribed the Tacotron audio as "Jean C. Aiken." for a WER of 66.7%. But it transcribed the ground-truth-mel audio as "Jean C. Aiken", with the same 66.7%, and Part 0 found the same mishearing on the real recording. Three words, two of them a name spelled another way. It counts as a failure under the rule, but it's Whisper's spelling of a name, not the model losing its place. Tacotron's output for it is 138 frames against 181 for the recording, and its speaker similarity is 0.873, below the mean of 0.949, so it isn't a perfect clip either. With only Whisper's transcript and these numbers, I can't say more.

So on this test set Tacotron 2 had **zero alignment failures** that the metrics can detect.

## Limitations

- **Griffin-Lim hides most of the quality.** Both conditions are capped near UTMOS 2.1 by the vocoder, and the Tacotron number sits close to where UTMOS saturates. The gap between Tacotron's mels and the real ones may look different through a neural vocoder. I couldn't test that offline.
- **In-domain, short sentences only.** The 100 test sentences come from the same books, reader and normalization as the training set, and the longest is 10.1 s. Attention failures in Tacotron are known to show up on long or unusual inputs. Zero failures here says nothing about those.
- **One run, one seed.** The alignment emerged at step 13,500 in this run. Another seed, batch size, learning rate or reduction factor could move that, or prevent it. I didn't measure the spread.
- **Departures from the paper.** $r=2$, bf16, dropout instead of zoneout and a shortened learning-rate schedule were chosen to fit 11 hours on a laptop. I didn't run the paper's exact setup to compare.
- **The failure rule is coarse.** WER over 50% catches dropped sentences, not a skipped or repeated word in a long one. The per-sentence transcripts show mostly single-word differences, but a repeated syllable that Whisper smooths over wouldn't show.
- **The metrics are models.** As Part 0 showed, Whisper WER doesn't hear artifacts, speaker similarity can't hear phase artifacts, and UTMOS saturates near 1.3. I can't listen to the clips myself, so every claim here is a measured number.

## Takeaways

- Tacotron 2 learns its text-to-audio alignment with location-sensitive attention, with no duration labels. That's elegant and also its main failure mode.
- On LJSpeech with $r=2$ and bf16, the attention stayed at chance level (diag 0.17–0.19) for the first 10,000 steps. It formed in about 2,500 steps: focus 0.3 at step 13,500, diag 0.7 at 14,000, focus 0.5 at 15,000. The mel loss dropped at the same time.
- Through fast Griffin-Lim, Tacotron's mels score WER 2.65% and UTMOS 1.39. The real mels through the same vocoder score 1.97% and 2.10. Griffin-Lim caps UTMOS at about 2.1, so this isn't a measure of how good the acoustic model could sound.
- No sentence ran to the length limit. The one sentence with WER over 50% is a name that Whisper misspells on the real recording too.

**Next:** [Part 4](/2026/04/12/tts-4-neural-vocoders-hifigan/) replaces Griffin-Lim with a neural vocoder, from WaveNet to HiFi-GAN, and puts the same Tacotron mels through it.

## References

1. Shen, J., et al. "Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram Predictions" (Tacotron 2). ICASSP 2018. [arXiv:1712.05884](https://arxiv.org/abs/1712.05884)
2. Wang, Y., et al. "Tacotron: Towards End-to-End Speech Synthesis." Interspeech 2017. [arXiv:1703.10135](https://arxiv.org/abs/1703.10135)
3. Chorowski, J., et al. "Attention-Based Models for Speech Recognition." NeurIPS 2015. [arXiv:1506.07503](https://arxiv.org/abs/1506.07503)
4. NVIDIA. "Tacotron 2 (without wavenet)." [github.com/NVIDIA/tacotron2](https://github.com/NVIDIA/tacotron2)
5. Ito, K., and Johnson, L. "The LJ Speech Dataset." 2017. [keithito.com/LJ-Speech-Dataset](https://keithito.com/LJ-Speech-Dataset/)
6. Griffin, D., and Lim, J. "Signal Estimation from Modified Short-Time Fourier Transform." IEEE TASSP, 1984.
7. Perraudin, N., Balazs, P., and Søndergaard, P. L. "A Fast Griffin-Lim Algorithm." IEEE WASPAA, 2013.
8. Ren, Y., et al. "FastSpeech 2: Fast and High-Quality End-to-End Text to Speech." ICLR 2021. [arXiv:2006.04558](https://arxiv.org/abs/2006.04558)
