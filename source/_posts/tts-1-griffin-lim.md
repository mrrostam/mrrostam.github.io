---
title: "Text-to-Speech, Part 1: From Spectrogram Back to Audio with Griffin-Lim"
date: 2026-02-15 10:00:00
mathjax: true
toc: true
tags:
  - machine-learning
  - speech
  - tts
  - signal-processing
  - pytorch
categories:
  - Machine Learning
---

Across 100 test sentences, Whisper's word error rate was about 2% both for the real recordings and for copies made like the second clip below. UTMOS, the naturalness predictor from [Part 0](/2026/01/25/tts-0-what-makes-speech-synthesis-hard/), averaged 4.37 and 1.28.

<table>
<thead><tr><th>Clip</th><th>UTMOS (100 clips)</th><th>Audio (one clip)</th></tr></thead>
<tbody>
<tr><td>Original recording</td><td>4.37</td><td><audio controls preload="none" src="/audio/tts1/original.mp3"></audio></td></tr>
<tr><td>True magnitude, random phase</td><td>1.28</td><td><audio controls preload="none" src="/audio/tts1/random-phase.mp3"></audio></td></tr>
</tbody>
</table>

The second clip has exactly the same spectrogram magnitude going in. Only the phase was replaced with noise. Most TTS models output a mel spectrogram, which has no phase at all, so something has to put it back. That's the vocoder's job.

This post does it the classical way, with the Griffin-Lim algorithm from 1984, which the first Tacotron (2017) used as its vocoder. I implement it by hand along with its accelerated variant and run it from two starting points: the true spectrogram magnitude, and an 80-bin mel spectrogram like the one a TTS model actually predicts.

<!-- more -->

## What disappeared from the spectrogram?

A short-time Fourier transform (STFT) cuts audio into overlapping windows and takes the Fourier transform of each. Each time-frequency cell is a complex number with a **magnitude** (the amplitude of that frequency component; its square is the energy) and a **phase** (where in its cycle that component is). A spectrogram keeps the magnitude and drops the phase.

With LJSpeech's standard settings (22,050 Hz audio, 1,024-sample windows, a hop of 256), each frame has 513 frequency bins. A **mel spectrogram** compresses those 513 bins into 80 using triangular filters that are narrow at low frequencies and wide at high ones, roughly like the ear. I used the HiFi-GAN configuration, which also discards everything above 8 kHz.

So by the time a TTS model hands over its output, two things are gone: phase, and frequency detail.

## How overlapping windows pin down the phase

If every window were independent, any phase would do, and there'd be nothing to recover. They aren't. With a 1,024-sample window and a hop of 256, every audio sample shows up in 4 consecutive frames. Those 4 frames have to agree about what that sample was. Pick phases at random and the frames disagree: when you add them back together with an inverse STFT, they partly cancel, and the waveform you get doesn't even have the magnitudes you started with.

So not every complex array is the STFT of some real signal. Those that are, are called *consistent*. Griffin and Lim's idea is to alternate between two sets:

1. **Consistent arrays.** Projecting onto this set means an inverse STFT followed by a forward STFT.
2. **Arrays with the right magnitude $M$.** Projecting onto this set means keeping the current phase and replacing the magnitude with $M$.

Start from random phase and bounce between the two. Plain Griffin-Lim never increases the magnitude error from one iteration to the next, but it can settle on a poor reconstruction, and progress gets slow. It finds *a* phase consistent with $M$, which isn't necessarily the original one. Perraudin et al. (2013) added Nesterov-style momentum, extrapolating each consistent projection in the direction it just moved. That's **fast Griffin-Lim**:

```python
N_FFT, HOP = 1024, 256
WINDOW = torch.hann_window(N_FFT)

def stft(x):
    return torch.stft(x, N_FFT, HOP, window=WINDOW.to(x.device), return_complex=True)

def istft(X, length):
    return torch.istft(X, N_FFT, HOP, window=WINDOW.to(X.device), length=length)

def griffin_lim(mag, length, n_iter=32, momentum=0.0):
    X = torch.polar(mag, torch.rand_like(mag) * 2 * math.pi)   # random initial phase
    prev = torch.zeros_like(X)
    for _ in range(n_iter):
        C = stft(istft(X, length))                 # project onto consistent spectrograms
        T = C + momentum * (C - prev)              # fast GL: extrapolate (momentum = 0.99)
        prev = C
        X = mag * torch.exp(1j * torch.angle(T))   # project onto the target magnitude
    return istft(X, length)
```

As a check, `griffin_lim(mag, length, 32, momentum=0.99)` reaches a spectral convergence of 0.057 over 20 clips, against 0.054 for `torchaudio.transforms.GriffinLim` with the same STFT settings, 32 iterations, `power=1.0` and `momentum=0.99`.

## One algorithm, two inputs

The first input is the true linear magnitude of each recording. That isolates the phase problem.

The second is an 80-bin mel spectrogram. Griffin-Lim needs a linear magnitude, so I go back with the simplest method: the pseudo-inverse of the mel filterbank, with negative values clipped to zero. That's worth understanding, because it shapes the result. Each mel band is a weighted sum of many linear bins. The pseudo-inverse spreads a band's energy back across those bins, and it can't restore the harmonic peak and the gap next to it inside a band. Griffin-Lim only ever sees this estimate. It has no way to know the magnitude itself is wrong.

So the mel condition measures this whole pipeline (80 bands, the 8 kHz cut-off, the clipped pseudo-inverse, then phase estimation), not the cost of mel compression in the abstract.

## What more iterations can fix

I track progress with **spectral convergence**, the relative error between the magnitude of the rebuilt audio and the target:

<div>
$$
\mathrm{SC} = \frac{\big\Vert |\mathrm{STFT}(y)| - M \big\Vert_F}{\Vert M \Vert_F}
$$
</div>

Here $M$ is always the true linear magnitude of the original recording, even when Griffin-Lim started from the mel.

![Spectral convergence vs. iterations. From the true magnitude it falls from 0.37 to 0.04 (plain) and 0.015 (fast). From an 80-bin mel it stalls around 0.32 to 0.33](/images/tts1/convergence.png)

From the true magnitude, the error keeps falling. Fast Griffin-Lim needs about a quarter of the iterations: 32 fast iterations (0.057) beat 64 plain ones (0.085).

From the mel, both curves flatten at about 0.32 to 0.33 by 256 iterations, and momentum just gets there sooner. My reading, which I didn't measure directly: Griffin-Lim is fitting the magnitude the pseudo-inverse gave it, errors included, while spectral convergence measures the distance to the real one.

The next figure shows what that error looks like. Above 8 kHz there's nothing left. The harmonics, the thin horizontal lines in the original, come back smeared into blocks with bright artifacts.

![Linear magnitude of a recording next to the magnitude rebuilt from its 80-bin mel spectrogram. The rebuilt one is empty above 8 kHz and the harmonics are blurred](/images/tts1/mel-loss.png)

## Listen to the difference

All 100 evaluation sentences from Part 0, scored with the same three metrics:

| Reconstruction | UTMOS | Whisper WER | Speaker similarity |
|---|---|---|---|
| Original recording | 4.37 | 2.0% | 1.000 |
| True magnitude, plain GL ×256 | 3.57 | 2.2% | 0.988 |
| True magnitude, **fast GL ×32** | **3.51** | 2.2% | 0.988 |
| True magnitude, plain GL ×32 | 2.84 | 2.0% | 0.985 |
| 80-bin mel, fast GL ×256 | 2.17 | 2.0% | 0.982 |
| 80-bin mel, fast GL ×32 | 2.10 | 2.2% | 0.982 |
| 80-bin mel, plain GL ×32 | 1.79 | 2.1% | 0.980 |
| True magnitude, random phase | 1.28 | 2.1% | 0.968 |

UTMOS 95% confidence intervals are about ±0.07 per row. The 3.57 vs. 3.51 and 2.17 vs. 2.10 gaps are within that, and I don't read anything into them.

With the true magnitude, 32 fast iterations take naturalness from 1.28 to 3.51, close to what 256 plain iterations reach. That leaves a gap of about 0.9 to the original. Starting from the mel, the same 32 fast iterations score 2.10, about 1.4 below the true-magnitude run, and running 8 times longer adds 0.07. The mel route costs more than the phase that Griffin-Lim leaves unrecovered. A UTMOS gap isn't an additive measure of damage, but the ordering is clear.

Meanwhile WER stays between 2.0% and 2.2% and speaker similarity between 0.97 and 0.99 for every reconstruction. As Part 0 showed, neither metric separates these reconstructions. WER alone would make all eight look about equally good.

Here's one clip, LJ006-0232: *"More often they occurred at night, and were continued to the bitter end."* The UTMOS column is the 100-clip average. The players were regenerated on the CPU with the same code and settings, so their random starting phase differs from the scored run. They're 16 kHz (the rate the metrics used) 64 kbps MP3s. LJSpeech is in the public domain (Keith Ito, 2017).

<table>
<thead><tr><th>Reconstruction</th><th>UTMOS (100 clips)</th><th>Audio (one clip)</th></tr></thead>
<tbody>
<tr><td>Original recording</td><td>4.37</td><td><audio controls preload="none" src="/audio/tts1/original.mp3"></audio></td></tr>
<tr><td>True magnitude, fast GL ×32</td><td>3.51</td><td><audio controls preload="none" src="/audio/tts1/linear-fastgl32.mp3"></audio></td></tr>
<tr><td>True magnitude, plain GL ×32</td><td>2.84</td><td><audio controls preload="none" src="/audio/tts1/linear-gl32.mp3"></audio></td></tr>
<tr><td>80-bin mel, fast GL ×256</td><td>2.17</td><td><audio controls preload="none" src="/audio/tts1/mel-fastgl256.mp3"></audio></td></tr>
<tr><td>80-bin mel, plain GL ×32</td><td>1.79</td><td><audio controls preload="none" src="/audio/tts1/mel-gl32.mp3"></audio></td></tr>
<tr><td>True magnitude, random phase</td><td>1.28</td><td><audio controls preload="none" src="/audio/tts1/random-phase.mp3"></audio></td></tr>
</tbody>
</table>

<small>The random-phase numbers here (UTMOS 1.28, WER 2.1%, similarity 0.968) differ slightly from Part 0 (1.29, 2.0%, 0.958). They're separate runs: Part 0 randomized the phase of 16 kHz audio, this post randomizes it at 22,050 Hz with a different random draw.</small>

Griffin-Lim is cheap. 32 fast iterations run at about 50 times real time on the laptop's CPU, which makes it a handy way to listen to an acoustic model's output during development. From here on I use 32 fast iterations from the mel as the Griffin-Lim baseline: UTMOS 2.10.

## What a neural vocoder has to learn

Several different linear spectra produce the same 80 mel values, and none of them carry phase. Turning a mel back into audio isn't an inversion problem. Information is missing, and something has to invent plausible harmonics, high frequencies and phase. Griffin-Lim can only search for a phase that fits the magnitude it's given. A neural vocoder learns from data what real speech with a given mel spectrogram looks like, and generates the missing detail. That's Part 4, from WaveNet to HiFi-GAN, and 2.10 is the number it has to beat.

Before that, there's a problem at the other end of the pipeline. If the input says "£1400", should the voice say "fourteen hundred pounds" or "one thousand four hundred pounds"? In [Part 2](/2026/03/01/tts-2-text-front-end/) I build a text front end and check its decisions against the LJSpeech transcripts.

## References

1. Griffin, D., and Lim, J. "Signal Estimation from Modified Short-Time Fourier Transform." IEEE Transactions on Acoustics, Speech, and Signal Processing, 1984.
2. Perraudin, N., Balazs, P., and Søndergaard, P. L. "A Fast Griffin-Lim Algorithm." IEEE WASPAA, 2013.
3. Wang, Y., et al. "Tacotron: Towards End-to-End Speech Synthesis." Interspeech 2017. [arXiv:1703.10135](https://arxiv.org/abs/1703.10135)
4. Kong, J., Kim, J., and Bae, J. "HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis." NeurIPS 2020. [arXiv:2010.05646](https://arxiv.org/abs/2010.05646)
5. PyTorch [`torchaudio.transforms.GriffinLim`](https://pytorch.org/audio/stable/generated/torchaudio.transforms.GriffinLim.html).
