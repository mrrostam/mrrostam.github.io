---
title: "Text-to-Speech, Part 0: Why Broken Speech Can Get a Good Score"
date: 2026-01-25 10:00:00
mathjax: true
toc: true
tags:
  - machine-learning
  - speech
  - tts
  - evaluation
  - pytorch
categories:
  - Machine Learning
---

The two clips below are the same recording. For the second one I kept the magnitude of its short-time Fourier transform (STFT) and replaced the phase with random numbers before turning it back into audio. Listen to both.

<table>
<thead><tr><th>Clip</th><th>Audio</th></tr></thead>
<tbody>
<tr><td>Real recording</td><td><audio controls preload="none" src="/audio/tts0/original.mp3"></audio></td></tr>
<tr><td>Same magnitudes, random phase</td><td><audio controls preload="none" src="/audio/tts0/random-phase.mp3"></audio></td></tr>
</tbody>
</table>

<small>LJ006-0232 from LJSpeech (public domain, Keith Ito, 2017): *"More often they occurred at night, and were continued to the bitter end."*</small>

I did the same thing to 100 recordings and scored them. Whisper's word error rate was 2.0% on the originals and 2.0% on the random-phase versions. A speaker-verification model rated the damaged clips 0.958 similar, on average, to their clean originals. The naturalness predictor, UTMOS, fell from 4.37 to 1.29.

This series builds text-to-speech (TTS) systems on one laptop GPU, starting with Griffin-Lim and the classic neural pipeline and ending with language-model TTS post-trained with RL. Every model will be judged by those three numbers, so before I trust them I wanted to know what they miss.

<!-- more -->

## One sentence, eight different readings

Speech recognition is usually scored against a fixed reference transcript. TTS runs the other way, and there are many acceptable answers for the same input.

LJSpeech, the dataset I use for most of the series, shows this directly. It's 23.9 hours of one woman, Linda Johnson, reading non-fiction. Several of the books are volumes of the Warren Commission report, and each chapter opens with the same title, so the corpus contains *"Report of the President's Commission on the Assassination of President Kennedy."* read 8 separate times by the same speaker.

![Pitch contours of the eight readings. The shortest reading (3.69 s, median pitch 186 Hz) and the longest (4.44 s, median 204 Hz) are highlighted; they rise and fall in different places](/images/tts0/one-to-many.png)

With silence trimmed, the shortest reading takes 3.69 s and the longest 4.44 s, a 20% spread. Median pitch across the eight ranges from 186 to 215 Hz, and the pitch peaks land in different places.

<table>
<thead><tr><th>Reading</th><th>Duration (trimmed)</th><th>Median pitch</th><th>Audio</th></tr></thead>
<tbody>
<tr><td>Shortest (LJ043-0001)</td><td>3.69 s</td><td>186 Hz</td><td><audio controls preload="none" src="/audio/tts0/repeat-shortest-LJ043-0001.mp3"></audio></td></tr>
<tr><td>Longest (LJ034-0001)</td><td>4.44 s</td><td>204 Hz</td><td><audio controls preload="none" src="/audio/tts0/repeat-longest-LJ034-0001.mp3"></audio></td></tr>
</tbody>
</table>

<small>The files keep the silence at both ends, so they play for 3.77 s and 4.50 s.</small>

All eight readings are correct. A model trained with squared error against readings like these learns something close to their conditional mean. These contours aren't time-aligned, so the average flattens their peaks and smooths out the variation that makes any single reading sound alive. That over-smoothing is one reason early neural TTS tended toward a flat delivery. Most of the later models in this series are, in different ways, methods for sampling one plausible reading instead of predicting the average.

## What a synthesizer has to get right

Most TTS systems split the job into three stages. A **front end** turns raw text into normalized words or phonemes ("Dr." is "doctor" or "drive"). An **acoustic model** turns those into a mel spectrogram, which decides durations, pitch and pauses. A **vocoder** turns the mel spectrogram into a waveform. A mel spectrogram keeps only coarse frequency magnitudes and throws away phase, so the vocoder has to invent it. The random-phase clip above is what you get when that invention fails completely. Some models learn several stages together, but the three problems remain.

The gold standard for judging the result is a listening test: people rate clips from 1 to 5 and the average is the mean opinion score (MOS). That's slow and expensive, so papers increasingly report automatic proxies. So will I:

| Metric | What it is | What it's meant to catch |
|---|---|---|
| **Intelligibility** | word error rate of an ASR model (here Whisper large-v3-turbo) on the synthesized audio, against the input text | wrong, missing or garbled words |
| **Naturalness** | UTMOS (Saeki et al., 2022), a network trained to predict human MOS ratings | buzz, noise, robotic or unnatural sound |
| **Speaker similarity** | cosine similarity of speaker embeddings (here WavLM-base-plus-sv) | a cloned voice that sounds like someone else |

Whisper's transcripts and the references both go through Whisper's English text normalizer before WER is computed, so casing and most punctuation don't count. UTMOS is a predictor of listener ratings. I haven't run a human listening test for any of this.

## What real speech scores

I fixed 100 held-out LJSpeech sentences as the evaluation set for the whole series. No model I train will see them. Here are the real recordings:

| Measurement | Value |
|---|---|
| Whisper WER on real LJSpeech | 2.0% (CER 0.7%) |
| UTMOS, LJSpeech | 4.37 (95% CI 4.35–4.39) |
| Speaker similarity, two different clips of Linda Johnson | 0.959 |
| Speaker similarity, Linda Johnson vs. LibriSpeech speakers | 0.710 |

The 2.0% WER isn't the speaker mumbling. Reading the mismatches, Whisper drops a parenthetical ("possibly undue"), spells names its own way ("Gene C. Akin" becomes "Jean C Aiken", "Hidell" becomes "Hedell"), and writes "(three)" as "3.". So 2.0% is a reference point for what natural speech gets on these sentences. It isn't a hard floor: a synthesizer that speaks more clearly than Linda Johnson, or in a way Whisper likes better, could score lower.

For the same-speaker number, each evaluation clip is paired with a randomly chosen other LJSpeech clip. For the different-speaker number, each is paired with a random LibriSpeech test-clean clip. Note how compressed the scale is: different people, recorded in different conditions, still score 0.71.

## How much damage can the scores miss?

I then damaged the same 100 recordings in three ways:

- **white noise** at signal-to-noise ratios from 30 to 0 dB;
- **low-pass filtering** at 4 kHz and 2 kHz, which removes the upper frequencies;
- **random phase**: take the STFT (1024-point window, hop 256), keep its magnitude, draw a uniform random phase for every bin, and invert.

Each STFT bin is a complex number: magnitude says how much energy there is at that frequency in that frame, and phase says where in its cycle that sinusoid is. Overlapping frames only add up to a clean signal if their phases agree with each other. With random phases they interfere, so the waveform you get back doesn't even have exactly the magnitudes you started from. What survives is the coarse energy pattern over time and frequency, which is where the words and much of the voice identity live. That's the exact situation a vocoder is in when it gets the spectrogram right and the phase wrong.

![Three metrics under each condition. WER barely moves except at 0 dB noise (6.2%). UTMOS falls from 4.37 to 1.43 at 10 dB noise and to 1.29 with random phase. Speaker similarity stays above 0.83 everywhere, and random phase scores 0.958](/images/tts0/metrics.png)

<small>Speaker similarity uses two different references. For the real recording it's measured against a different clip of the same speaker (0.959). For the damaged versions it's measured against the clean original of the same clip, which is an easier comparison. Don't read the two bars as equal.</small>

Here are two more conditions on the same clip. The UTMOS values are averages over all 100 clips. The players are 64 kbps MP3 previews of the scored 16 kHz audio, with no level normalization.

<table>
<thead><tr><th>Condition</th><th>UTMOS (100 clips)</th><th>Audio (one clip)</th></tr></thead>
<tbody>
<tr><td>Real recording</td><td>4.37</td><td><audio controls preload="none" src="/audio/tts0/original.mp3"></audio></td></tr>
<tr><td>Noise, 10 dB</td><td>1.43</td><td><audio controls preload="none" src="/audio/tts0/noise-10db.mp3"></audio></td></tr>
<tr><td>Low-pass, 2 kHz</td><td>3.99</td><td><audio controls preload="none" src="/audio/tts0/lowpass-2khz.mp3"></audio></td></tr>
<tr><td>Random phase</td><td>1.29</td><td><audio controls preload="none" src="/audio/tts0/random-phase.mp3"></audio></td></tr>
</tbody>
</table>

## Why I still listen to the samples

Whisper is very robust. WER stays between 2.0% and 3.1% for everything except noise as loud as the speech, where it reaches 6.2%. Random phase leaves it at 2.0%. A low WER tells me the words are recoverable and very little about how the voice sounds.

UTMOS is the only metric that reacts to random phase, but it has two weak spots. It saturates: from 10 dB of noise down, every condition lands between 1.28 and 1.43, and 5 dB scores slightly lower than 0 dB. And it barely reacts to bandwidth: cutting everything above 2 kHz still scores 3.99. A predicted MOS is a network's guess at what listeners would say, trained on the kinds of defects that were in its training data. It can rank a defect it rarely saw far more leniently than a person would.

Speaker similarity stayed at 0.958 under random phase. I can't conclude from one experiment that WavLM ignores phase in general, but for this model and this corruption, a badly damaged version of the right voice keeps a near-perfect score.

So each number checks one thing. In the rest of the series I report all three on the same 100 sentences, and when a number surprises me I listen to the samples before believing it.

## Next: can we recover the phase?

The random-phase clip is a useful starting point for building a synthesizer. We already have the right magnitudes. How much of the voice comes back if we only have to recover the phase?

In [Part 1](/2026/02/15/tts-1-griffin-lim/) I implement Griffin-Lim, the 1984 algorithm that guesses the phase iteratively, and run it twice: once on the original magnitudes and once on an 80-bin mel spectrogram. The gap between those two runs is why modern TTS needs a learned vocoder.

## References

1. Ito, K., and Johnson, L. "The LJ Speech Dataset." 2017. [keithito.com/LJ-Speech-Dataset](https://keithito.com/LJ-Speech-Dataset/)
2. Shen, J., et al. "Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram Predictions" (Tacotron 2). ICASSP 2018. [arXiv:1712.05884](https://arxiv.org/abs/1712.05884)
3. Radford, A., et al. "Robust Speech Recognition via Large-Scale Weak Supervision" (Whisper). 2022. [arXiv:2212.04356](https://arxiv.org/abs/2212.04356)
4. Saeki, T., et al. "UTMOS: UTokyo-SaruLab System for VoiceMOS Challenge 2022." Interspeech 2022. [arXiv:2204.02152](https://arxiv.org/abs/2204.02152)
5. Chen, S., et al. "WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing." 2021. [arXiv:2110.13900](https://arxiv.org/abs/2110.13900)
6. Griffin, D., and Lim, J. "Signal Estimation from Modified Short-Time Fourier Transform." IEEE TASSP, 1984.
