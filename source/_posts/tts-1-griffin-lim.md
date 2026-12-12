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

Most TTS models don't produce audio. They produce a **mel spectrogram**, and something else has to turn that into a waveform. That something is the *vocoder*, and for years it was the weakest link. [Part 0](/2026/01/25/tts-0-what-makes-speech-synthesis-hard/) ended with a hint of why: keep a recording's spectrogram magnitude exactly, replace the phase with noise, and naturalness collapses from 4.37 to 1.28 on UTMOS's 1–5 scale.

This post rebuilds audio the classical way, with the Griffin-Lim algorithm (1984). The first Tacotron (2017) used it as its vocoder. I implement it by hand, along with its accelerated variant, and measure two separate losses:

- the cost of **missing phase**, starting from the true spectrogram magnitude;
- the cost of the **mel compression**, starting from an 80-bin mel spectrogram, which is what a TTS model actually predicts.

The second one turns out to be the real problem, and no number of iterations fixes it.

<!-- more -->

## What a spectrogram throws away

A short-time Fourier transform (STFT) cuts audio into overlapping windows and takes the Fourier transform of each one. Each time-frequency cell is a complex number: a **magnitude** (how much energy) and a **phase** (where in its cycle that frequency component is). A spectrogram keeps the magnitude and discards the phase.

With LJSpeech's standard settings (22,050 Hz audio, 1,024-sample windows, a hop of 256), each frame has 513 frequency bins. A **mel spectrogram** then compresses those 513 bins into 80, using triangular filters that are narrow at low frequencies and wide at high ones, like the ear. I used the HiFi-GAN configuration, which also stops at 8 kHz: everything above it is discarded too.

So a TTS model's output has lost two things on the way: phase, and frequency detail.

## The Griffin-Lim algorithm

We want a real signal $y$ whose STFT magnitude matches a target $M$. Not every complex array is the STFT of some signal. Neighbouring windows overlap, so their contents must agree. Griffin and Lim's idea is to alternate between two sets:

1. **Consistent:** arrays that are the STFT of a real signal. Projecting onto this set means an inverse STFT followed by a forward STFT.
2. **Right magnitude:** arrays whose magnitude is $M$. Projecting onto it means keeping the current phase and replacing the magnitude with $M$.

Start from random phase and repeat:

<div>
$$
X_{k+1} = M \odot \exp\!\Big(i \,\angle\, \mathrm{STFT}\big(\mathrm{iSTFT}(X_k)\big)\Big)
$$
</div>

Each step can only reduce the mismatch between $|\mathrm{STFT}(y)|$ and $M$, so it converges, but to a local optimum, and slowly. Perraudin et al. (2013) added momentum in the style of Nesterov acceleration, extrapolating each consistent projection in the direction it just moved. This is **fast Griffin-Lim**:

```python
def griffin_lim(mag, length, n_iter=32, momentum=0.0):
    X = torch.polar(mag, torch.rand(mag.shape) * 2 * math.pi)   # random initial phase
    prev = torch.zeros_like(X)
    for _ in range(n_iter):
        C = stft(istft(X, length))          # project onto consistent spectrograms
        T = C + momentum * (C - prev)       # fast GL: extrapolate (momentum = 0.99)
        prev = C
        X = mag * torch.exp(1j * torch.angle(T))   # project onto the target magnitude
    return istft(X, length)
```

That's the whole algorithm. With 32 iterations, it matches `torchaudio.transforms.GriffinLim` (spectral convergence 0.057 vs. 0.054 over 20 clips; the difference is the random starting phase).

To go from a mel spectrogram back to a linear one, I use the simplest method: the pseudo-inverse of the mel filterbank, with negative values clipped to zero. It can't recover detail the filterbank merged, but it puts the energy in roughly the right place.

## How close does it get?

I measure progress with **spectral convergence**: the relative error between the magnitude of the rebuilt audio and the target,

<div>
$$
\mathrm{SC} = \frac{\big\| \,|\mathrm{STFT}(y)| - M \,\big\|_F}{\| M \|_F}
$$
</div>

where $M$ is always the true linear magnitude of the original recording.

![Spectral convergence vs. iterations. From the true magnitude it falls from 0.37 to 0.04 (plain) and 0.015 (fast). From an 80-bin mel it stalls around 0.32 to 0.33](/images/tts1/convergence.png)

Two different stories:

- **From the true magnitude**, the error keeps falling. Fast Griffin-Lim needs about a quarter of the iterations: 32 fast iterations (0.057) do better than 64 plain ones (0.085).
- **From a mel spectrogram**, the error stalls at about 0.32 after 16 iterations and never improves, with or without momentum. The phase is not the bottleneck any more. The *target itself* is wrong, because the pseudo-inverse can't restore what the mel filterbank merged.

The figure below shows the difference. Above 8 kHz there's nothing left, and the harmonics, the thin horizontal lines in the original, come back smeared into blocks with bright artifacts.

![Linear magnitude of a recording next to the magnitude rebuilt from its 80-bin mel spectrogram. The rebuilt one is empty above 8 kHz and the harmonics are blurred](/images/tts1/mel-loss.png)

## What it sounds like, in numbers

All 100 evaluation sentences from Part 0, scored with the same three metrics:

![UTMOS per reconstruction: original 4.37; from the true magnitude 3.57 (GL ×256), 3.51 (fast GL ×32), 2.84 (GL ×32); from the mel 2.17, 2.10, 1.79; random phase 1.28](/images/tts1/utmos.png)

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

UTMOS 95% confidence intervals are about ±0.07. The only neighbouring rows whose intervals overlap are the pairs that differ just in iteration count with fast Griffin-Lim (3.57 vs. 3.51, and 2.17 vs. 2.10).

- **Phase recovery works, partly.** With the true magnitude, fast Griffin-Lim lifts naturalness from 1.28 (random phase) to 3.51 in 32 iterations. It still isn't the original (4.37). That remaining gap is the metallic, "phasey" quality that the first Tacotron, which used Griffin-Lim, was known for.
- **The mel costs more than the phase.** Starting from an 80-bin mel, the best result is 2.17, and running 8 times longer adds 0.07. Most of the damage is done by the compression before Griffin-Lim even starts.
- **Intelligibility and speaker identity survive everything.** WER stays at the 2% floor and speaker similarity at 0.97–0.99 in every row. As Part 0 showed, those two metrics can't tell a buzzing reconstruction from the real thing. This is why UTMOS matters for vocoders.

Here is one of the 100 clips, LJ006-0232 (4.5 s): *"More often they occurred at night, and were continued to the bitter end."* The UTMOS numbers are averages over all 100 clips; the players show this one clip. The files are 16 kHz, the rate the metrics used, with no level normalization, saved as 64 kbps MP3. They were made on the CPU with the same code and settings, so the random starting phase differs from the scored run. LJSpeech is in the public domain (Keith Ito, 2017).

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

Griffin-Lim is cheap: 32 iterations of fast Griffin-Lim run at about 50 times real time on the laptop's CPU. It's still useful as a quick check while developing an acoustic model, but not as a final vocoder.

## Why neural vocoders won

A mel spectrogram has about 6 times fewer numbers than the linear spectrogram, and no phase. Turning it back into audio isn't an inversion problem: information is missing, and something has to *invent* plausible harmonics, high frequencies and phase. Griffin-Lim can only search for a phase that fits a given magnitude. A neural vocoder learns from data what real speech with that mel spectrogram looks like, and generates the missing detail. That's Part 4 (WaveNet to HiFi-GAN). The UTMOS of 2.17 here is the number it has to beat.

## Takeaways

- Griffin-Lim alternates two projections: onto consistent spectrograms and onto the target magnitude. Fast Griffin-Lim adds momentum and needs about a quarter of the iterations.
- From the true magnitude, 32 fast iterations reach UTMOS 3.51 (the original is 4.37): phase can be recovered, imperfectly.
- From an 80-bin mel spectrogram, the best is about 2.1–2.2 regardless of iterations. Information lost in the mel, not the phase, is the main problem.
- WER and speaker similarity barely change across all of these; only UTMOS separates them.

**Next:** [Part 2](/2026/03/01/tts-2-text-front-end/) goes to the other end of the pipeline: the text front end. Numbers, abbreviations and the pronunciation of words the model has never seen.

## References

1. Griffin, D., and Lim, J. "Signal Estimation from Modified Short-Time Fourier Transform." IEEE Transactions on Acoustics, Speech, and Signal Processing, 1984.
2. Perraudin, N., Balazs, P., and Søndergaard, P. L. "A Fast Griffin-Lim Algorithm." IEEE WASPAA, 2013.
3. Wang, Y., et al. "Tacotron: Towards End-to-End Speech Synthesis." Interspeech 2017. [arXiv:1703.10135](https://arxiv.org/abs/1703.10135)
4. Kong, J., Kim, J., and Bae, J. "HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis." NeurIPS 2020. [arXiv:2010.05646](https://arxiv.org/abs/2010.05646)
5. PyTorch [`torchaudio.transforms.GriffinLim`](https://pytorch.org/audio/stable/generated/torchaudio.transforms.GriffinLim.html).
