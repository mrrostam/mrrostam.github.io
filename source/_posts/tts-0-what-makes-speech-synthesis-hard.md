---
title: "Text-to-Speech, Part 0: What Makes Speech Synthesis Hard, and How to Measure It"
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

This is the first post in a series on text-to-speech (TTS), from turning a spectrogram back into audio to language-model TTS that gets post-trained with RL. Every model in the series is trained or run on one laptop GPU and scored with the same three numbers. So before building anything, this post does two things:

1. explains why TTS is a hard problem even though speech recognition, its mirror image, has a single right answer;
2. measures the three metrics on **real recordings**, and on real recordings deliberately damaged, to find out what each metric can and cannot see.

The main finding: each metric is blind to something important. Scrambling the phase of a recording turns it into a metallic buzz. Whisper still transcribes it perfectly, and a speaker-verification model still says it's the same person. Only the naturalness predictor notices.

<!-- more -->

## The series

| Part | Topic |
|---|---|
| **0** | What makes synthesis hard, and the metrics (this post) |
| 1–2 | Spectrogram back to audio (Griffin-Lim); the text front end |
| 3–8 | The neural era: Tacotron 2, neural vocoders, FastSpeech 2, Glow-TTS, VITS, many voices |
| 9–12 | Diffusion and flow matching: Grad-TTS, Matcha-TTS, F5-TTS, StyleTTS 2 |
| 13–18 | Language-model TTS: speech tokens, VALL-E, CosyVoice, LLM-backbone TTS, streaming, control |
| 19–22 | Post-training TTS with DPO and GRPO, benchmarking, detecting synthetic speech |

## The pipeline

Almost every TTS system, old or new, has the same three stages:

| Stage | Input → output | Why it's hard |
|---|---|---|
| **Front end** | raw text → normalized text or phonemes | "Dr." is "doctor" or "drive"; "1984" is a year or a number; English spelling is a poor guide to pronunciation |
| **Acoustic model** | phonemes → mel spectrogram | how long each sound lasts, where the pitch rises and falls, where to pause |
| **Vocoder** | mel spectrogram → waveform | the mel spectrogram throws away phase and fine frequency detail, which have to be reinvented |

End-to-end models blur these boundaries, but the three problems remain, and the series takes them in order.

## Why it's one-to-many

Speech recognition maps audio to text. There's one right transcript, and word error rate measures distance from it. TTS goes the other way, and there is no single right answer.

LJSpeech, the dataset used for most of this series, makes this concrete. It's 13,100 clips (23.9 hours) of one woman, Linda Johnson, reading non-fiction books. Several of those books are volumes of the Warren Commission report, and each chapter starts with the same title. So the corpus contains the sentence *"Report of the President's Commission on the Assassination of President Kennedy."* read **8 separate times** by the same speaker, in the same recording setup.

![Pitch contours of the eight readings. The shortest reading (3.69 s, median pitch 186 Hz) and the longest (4.44 s, median 204 Hz) are highlighted; they rise and fall in different places](/images/tts0/one-to-many.png)

| | Shortest reading | Longest reading | Range over all 8 |
|---|---|---|---|
| Duration (silence trimmed) | 3.69 s | 4.44 s | 20% |
| Median pitch | 186 Hz | 204 Hz | 186–215 Hz |

Same speaker, same text, same microphone. The duration varies by 20%, the median pitch by 29 Hz, and the pitch peaks fall in different places. A longer title sentence that appears 12 times varies from 9.66 to 10.03 seconds, with median pitch from 182 to 218 Hz.

You can play the two highlighted readings, LJ043-0001 and LJ034-0001. The files keep the silence at the ends, so they run 3.77 s and 4.50 s.

<table>
<thead><tr><th>Reading</th><th>Duration (trimmed)</th><th>Median pitch</th><th>Audio</th></tr></thead>
<tbody>
<tr><td>Shortest (LJ043-0001)</td><td>3.69 s</td><td>186 Hz</td><td><audio controls preload="none" src="/audio/tts0/repeat-shortest-LJ043-0001.mp3"></audio></td></tr>
<tr><td>Longest (LJ034-0001)</td><td>4.44 s</td><td>204 Hz</td><td><audio controls preload="none" src="/audio/tts0/repeat-longest-LJ034-0001.mp3"></audio></td></tr>
</tbody>
</table>

Across the whole corpus the speaking rate varies too:

![Histogram of speaking rate across LJSpeech: 5th percentile 12.7, median 15.2, 95th percentile 17.8 characters per second](/images/tts0/speaking-rate.png)

All of these readings are correct. A model trained to minimize the squared error against one of them learns to predict their *average*. For pitch, the average of many contours that peak in different places is a flat line. This is why early neural TTS sounded monotone. Much of the history in this series is about escaping that average: autoregressive sampling, normalizing flows, VAEs, diffusion and flow matching, and finally sampling from a language model are all ways to pick *one* plausible reading instead of the mean of all of them.

## How TTS is evaluated

The gold standard is a listening test: people rate samples from 1 to 5, and the average is the **mean opinion score (MOS)**. It's slow, expensive and noisy, so research papers increasingly report three automatic proxies, and so will this series:

| Metric | What it is | What it's meant to catch |
|---|---|---|
| **Intelligibility** | word error rate of an ASR model (here Whisper large-v3-turbo) on the synthesized audio, against the input text | wrong, missing or garbled words |
| **Naturalness** | UTMOS (Saeki et al., 2022), a network trained to predict human MOS ratings | buzz, noise, robotic or unnatural sound |
| **Speaker similarity** | cosine similarity of speaker embeddings (here WavLM-base-plus-sv) | a cloned voice that sounds like someone else |

They are all models, so they have blind spots. To find them, I scored 100 held-out LJSpeech recordings: first as they are, then with controlled damage. These 100 sentences are fixed for the whole series, and no model will train on them.

### The ceiling: real recordings

| Measurement | Value |
|---|---|
| Whisper WER on real LJSpeech | 2.0% (CER 0.7%) |
| UTMOS, LJSpeech | 4.37 (95% CI 4.35–4.39) |
| UTMOS, LibriSpeech test-clean (for comparison) | 4.13 |
| Speaker similarity, two different clips of Linda Johnson | 0.959 |
| Speaker similarity, Linda Johnson vs. LibriSpeech speakers | 0.710 |

The 2.0% WER on real speech is the floor no TTS model can beat with this metric, and it's mostly not mishearing. Looking at the mismatches: Whisper drops a parenthetical ("possibly undue"), spells names its own way ("Gene C. Akin" → "Jean C Aiken", "Hidell" → "Hedell"), and turns "(three)" into "3.". A TTS model can only push WER down to about 2% on these sentences.

The speaker-similarity scale is compressed. Two clips of the same person score 0.96, but a *different* person still scores 0.71. A cloned voice at 0.85 is therefore closer to "a different person" than the number suggests.

### Breaking the audio on purpose

Each condition below is applied to the same 100 recordings:

- **white noise** at signal-to-noise ratios from 30 to 0 dB;
- **low-pass filtering** at 4 kHz and 2 kHz, which sounds muffled, like a phone line;
- **random phase**: keep the magnitude of the short-time Fourier transform (STFT) exactly, and replace its phase with random values before converting back to audio. This is the failure of a vocoder that gets the spectrogram right but the phase wrong. It sounds like a metallic, buzzing version of the same voice.

![Three metrics under each condition. WER barely moves except at 0 dB noise (6.2%). UTMOS falls from 4.37 to 1.43 at 10 dB noise and to 1.29 with random phase. Speaker similarity stays above 0.83 everywhere, and random phase scores 0.958](/images/tts0/metrics.png)

<small>*For the real recording, speaker similarity is measured against a different clip of the same speaker. For the damaged versions, it's measured against the clean original of the same clip.</small>

| Condition | WER | UTMOS | Similarity to the clean clip |
|---|---|---|---|
| Real recording | 2.0% | 4.37 | (0.959 to another clip) |
| Noise, 30 dB | 2.1% | 4.13 | 0.988 |
| Noise, 20 dB | 2.2% | 3.50 | 0.972 |
| Noise, 10 dB | 2.5% | 1.43 | 0.941 |
| Noise, 5 dB | 3.1% | 1.28 | 0.903 |
| Noise, 0 dB | 6.2% | 1.37 | 0.832 |
| Low-pass, 4 kHz | 2.0% | 4.32 | 0.989 |
| Low-pass, 2 kHz | 2.0% | 3.99 | 0.962 |
| **Random phase** | **2.0%** | **1.29** | **0.958** |

Here is one of the 100 clips, LJ006-0232 (4.5 s): *"More often they occurred at night, and were continued to the bitter end."* The UTMOS numbers are averages over all 100 clips; the players show this one clip. Each file is the exact audio that was scored, resampled to 16 kHz like the rest of the evaluation, with no level normalization, and saved as 64 kbps MP3. LJSpeech is in the public domain (Keith Ito, 2017).

<table>
<thead><tr><th>Condition</th><th>UTMOS (100 clips)</th><th>Audio (one clip)</th></tr></thead>
<tbody>
<tr><td>Real recording</td><td>4.37</td><td><audio controls preload="none" src="/audio/tts0/original.mp3"></audio></td></tr>
<tr><td>Noise, 20 dB</td><td>3.50</td><td><audio controls preload="none" src="/audio/tts0/noise-20db.mp3"></audio></td></tr>
<tr><td>Noise, 10 dB</td><td>1.43</td><td><audio controls preload="none" src="/audio/tts0/noise-10db.mp3"></audio></td></tr>
<tr><td>Noise, 0 dB</td><td>1.37</td><td><audio controls preload="none" src="/audio/tts0/noise-0db.mp3"></audio></td></tr>
<tr><td>Low-pass, 2 kHz</td><td>3.99</td><td><audio controls preload="none" src="/audio/tts0/lowpass-2khz.mp3"></audio></td></tr>
<tr><td>Random phase</td><td>1.29</td><td><audio controls preload="none" src="/audio/tts0/random-phase.mp3"></audio></td></tr>
</tbody>
</table>

What each metric sees:

- **Whisper WER only measures intelligibility, and Whisper is very robust.** It still gets 94% of the words right when the noise is as loud as the speech. Random phase, which sounds clearly broken, doesn't change it at all. A low WER means "the words are there", nothing more.
- **UTMOS is the only one that hears artifacts.** It drops to 1.3 for both heavy noise and random phase. But it saturates: below about 10 dB of noise everything scores around 1.3, and 5 dB scores slightly *lower* than 0 dB. It also barely notices bandwidth: cutting everything above 2 kHz, which sounds like a telephone, still scores 3.99.
- **Speaker similarity ignores phase entirely.** The random-phase version scores 0.958 against its clean original, as high as a genuine second recording of the speaker. The speaker model evidently keys on the spectral envelope and ignores phase, so a vocoder can produce a terrible-sounding version of the right voice and score perfectly.

So the three numbers are complementary, and none of them is enough alone. A model that scores well on all three is probably good. A model that is good on one has passed only that test. When the series reports a result, it reports all three, and for any surprising number I'll listen to the samples.

## Takeaways

- TTS is one-to-many. One speaker reading one sentence eight times varies by 20% in duration and 29 Hz in median pitch. Models that predict the average sound flat, and escaping the average drives the history of the field.
- Real recordings set the ceiling: WER 2.0% (Whisper's own errors and spelling choices), UTMOS 4.37, speaker similarity 0.96. Speaker similarity between *different* people is still 0.71.
- Whisper WER only checks that the words are there. Speaker similarity can't hear phase artifacts. UTMOS hears artifacts but saturates and barely notices bandwidth loss. Report all three.

**Next:** [Part 1](/2026/02/15/tts-1-griffin-lim/) meets the vocoder problem head on: recovering a waveform from a mel spectrogram with Griffin-Lim, the 1984 algorithm that iteratively guesses the phase. The random-phase result above is its starting point.

## References

1. Ito, K., and Johnson, L. "The LJ Speech Dataset." 2017. [keithito.com/LJ-Speech-Dataset](https://keithito.com/LJ-Speech-Dataset/)
2. Shen, J., et al. "Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram Predictions" (Tacotron 2). ICASSP 2018. [arXiv:1712.05884](https://arxiv.org/abs/1712.05884)
3. Radford, A., et al. "Robust Speech Recognition via Large-Scale Weak Supervision" (Whisper). 2022. [arXiv:2212.04356](https://arxiv.org/abs/2212.04356)
4. Saeki, T., et al. "UTMOS: UTokyo-SaruLab System for VoiceMOS Challenge 2022." Interspeech 2022. [arXiv:2204.02152](https://arxiv.org/abs/2204.02152)
5. Chen, S., et al. "WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing." 2021. [arXiv:2110.13900](https://arxiv.org/abs/2110.13900)
6. Griffin, D., and Lim, J. "Signal Estimation from Modified Short-Time Fourier Transform." IEEE TASSP, 1984.
