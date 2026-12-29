---
title: "Text-to-Speech, Part 4: Neural Vocoders, and Why a Tiny HiFi-GAN Beat BigVGAN on Tacotron's Mels"
date: 2026-04-12 10:00:00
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

I trained a 0.93M-parameter HiFi-GAN on my laptop and put it up against NVIDIA's 112M-parameter BigVGAN-v2. On mel spectrograms of real recordings, BigVGAN won easily: UTMOS 4.30 against 3.67. Then I gave both the same Tacotron 2 predictions from [Part 3](/2026/03/22/tts-3-tacotron-2/). Mine scored 3.75. BigVGAN fell to 1.91.

<table>
<thead><tr><th>LJ002-0045</th><th>UTMOS (this clip)</th><th>Audio</th></tr></thead>
<tbody>
<tr><td>Tacotron 2 → HiFi-GAN (ours)</td><td>3.97</td><td><audio controls preload="none" src="/audio/tts4/tacotron2-hifigan-LJ002-0045.mp3"></audio></td></tr>
<tr><td>Tacotron 2 → BigVGAN-v2</td><td>1.95</td><td><audio controls preload="none" src="/audio/tts4/tacotron2-bigvgan-LJ002-0045.mp3"></audio></td></tr>
</tbody>
</table>

<small>*"The various wards were all about eleven feet in height,"* LJSpeech (public domain, Keith Ito, 2017). The BigVGAN clip is output of NVIDIA's BigVGAN-v2 (MIT license).</small>

Part 3's Tacotron scored 1.39 through Griffin-Lim, and I wanted to know how much of that was the vocoder. The answer turned out to be less interesting than the ranking flip.

<!-- more -->

## What a vocoder has to invent

A mel spectrogram has no phase and only 80 frequency bands, cut off at 8 kHz. Turning it back into audio means inventing the phase, the harmonics inside each band and everything above 8 kHz. Griffin-Lim only searches for a phase, and [Part 1](/2026/02/15/tts-1-griffin-lim/) found that its baseline (32 fast iterations from the mel) scores 2.10. A neural vocoder learns from data what real speech with a given mel looks like and generates all the missing detail.

The first neural vocoders, like WaveNet (van den Oord et al., 2016), which Tacotron 2 was designed around, predicted audio one sample at a time: one second of 22,050 Hz audio takes 22,050 sequential forward passes. GAN vocoders such as MelGAN and HiFi-GAN upsample the mel to a waveform in one pass of a convolutional network, and a discriminator teaches it what real audio looks like.

## How HiFi-GAN turns 80 bands into a waveform

The input is the same log-mel as in Part 3: 22,050 Hz audio, FFT size 1,024, hop 256, 80 bands from 0 to 8,000 Hz. One frame covers 256 samples, so the generator has to upsample by exactly 256. It does that with four transposed convolutions with strides 8, 8, 2 and 2, and $8 \cdot 8 \cdot 2 \cdot 2 = 256$. After each one, three residual blocks with kernel sizes 3, 7 and 11 run in parallel and are averaged, so the network sees patterns at several time scales. I trained the paper's V2 size, 0.93M parameters.

The discriminators (70.7M parameters, thrown away after training) are where HiFi-GAN's main idea lives. The **multi-period discriminator** has five sub-discriminators with periods 2, 3, 5, 7 and 11. Each reshapes the waveform into a 2-D grid where column $k$ holds samples $k, k+p, k+2p, \dots$ and convolves down the columns, so it looks directly at periodic structure, which voiced speech is full of. A **multi-scale discriminator** from MelGAN judges the overall waveform shape at three resolutions.

The generator's loss has three parts: a least-squares adversarial term, a feature-matching term on the discriminators' internal activations, and an L1 loss on log-mels, weighted 45, that keeps the output close to the target. As in the official code, that mel loss covers the full 0 to 11,025 Hz, so the generator is penalized for wrong high frequencies the input never described.

## Training a vocoder on a laptop

I followed the paper and the official code (AdamW at $2 \times 10^{-4}$, batch 16, random 8,192-sample segments), with the discriminators under bf16 autocast for speed and the generator in fp32. The training set is the same 13,000 LJSpeech clips as Part 3. 125,000 steps took 12.1 hours on the RTX 3080. That's short: even the paper's ablation models trained for 500,000 steps.

(One methods note: the training audio segments sit half a hop, 128 samples, off the centered mel frames. A constant offset should be learnable, but I didn't test without it.) I saved the generator at several checkpoints and vocoded the real mels of 30 test sentences with each.

![Quality vs training steps on 30 held-out sentences. UTMOS rises from 1.24 at 1k steps to 2.75 at 25k, 3.23 at 50k and 3.56 at 100k and 125k; the real recordings score 4.34 and BigVGAN 4.26 on the same sentences, fast Griffin-Lim 2.21. Whisper WER falls from 23.3% at 1k to 1.6% at 25k and 0.6% at 125k. Validation mel L1 falls from 0.610 at 5k to 0.423 at 125k](/images/tts4/quality-vs-steps.png)

Intelligibility arrives first: after 25,000 steps (2.6 hours) WER on these 30 sentences is 1.6%, and from 50,000 steps on it stays between 0.6% and 1.0%. Naturalness takes much longer. UTMOS passes Griffin-Lim (2.21 on these sentences) somewhere between 10,000 and 25,000 steps and climbs to 3.56 at 100,000, then stays flat to 125,000 while the mel loss keeps falling slowly. With one run, I can't say whether UTMOS would start moving again with more training.

## Same sentences, three vocoders

The final generator on all 100 test sentences, with two kinds of input:

| Condition | WER | UTMOS (95% CI) | Speaker similarity |
|---|---|---|---|
| Real recording | 1.97% | 4.37 (4.35–4.39) | (0.959 to another clip) |
| Ground-truth mel → fast GL ×32 | 1.97% | 2.10 (2.02–2.18) | 0.981 |
| Tacotron 2 → fast GL ×32 | 2.65% | 1.39 (1.36–1.42) | 0.949 |
| **Ground-truth mel → HiFi-GAN (ours)** | **2.40%** | **3.67 (3.61–3.74)** | **0.987** |
| **Tacotron 2 → HiFi-GAN (ours)** | **3.20%** | **3.75 (3.69–3.81)** | **0.964** |
| Ground-truth mel → BigVGAN-v2 | 2.15% | 4.30 (4.26–4.33) | 0.997 |
| Tacotron 2 → BigVGAN-v2 | 2.58% | 1.91 (1.85–1.97) | 0.942 |

Speaker similarity is against the original recording of the same sentence. The Tacotron mels are the same free-running outputs as in Part 3, and the Griffin-Lim rows were rerun and match it. Every condition uses the same 100 sentences, so I compare them in pairs, with a bootstrapped 95% interval on the mean per-sentence difference (computed from unrounded scores, so it can differ by 0.01 from subtracting the table). UTMOS predicts listener ratings; I didn't run a listening test.

On Tacotron's mels, HiFi-GAN is 2.36 UTMOS higher (2.30 to 2.42), and higher on all 100 sentences. So Part 3's 1.39 was mostly Griffin-Lim. I couldn't resolve a WER difference: 3.20% against 2.65%, with an interval of −0.04 to +1.61 points.

Against the recordings, real mels through our HiFi-GAN score 0.70 below the recordings (0.64 to 0.76), lower on every sentence.

Through HiFi-GAN, Tacotron's mels score 3.75 against 3.67 for real mels. That looks like a win, but the paired interval is −0.01 to +0.16, so I can't tell them apart on UTMOS. Speaker similarity does separate them: 0.964 against 0.987, lower on 98 of 100 sentences. WER is 3.20% against 2.40%, an interval of +0.09 to +1.97 points: suggestive at best, given how many comparisons this post makes. Some of the extra errors follow Tacotron across both vocoders: "subpoenaed" came out as "saponate" here and as "saponade" through Griffin-Lim.

BigVGAN, on real mels, scores 4.30, 0.62 above our HiFi-GAN (0.56 to 0.68), and within about 0.07 of the recordings. On Tacotron's mels it scores 1.91: 2.39 below its own real-mel score and 1.84 below our HiFi-GAN, on all 100 sentences. Its WER on Tacotron's mels is 2.58%, so Whisper still gets the words. Its speaker similarity there, 0.942, is the lowest of any condition, but the big drop is in UTMOS.

### Listening samples

The players are 64 kbps MP3 previews of the scored audio, which was resampled from the vocoders' 22,050 Hz output to 16 kHz with no level normalization, so they can't show the full bandwidth. The numbers are for these clips only. LJSpeech is in the public domain (Keith Ito, 2017). The BigVGAN clips are outputs of NVIDIA's BigVGAN-v2 (`nvidia/bigvgan_v2_22khz_80band_fmax8k_256x`, MIT license, © 2024 NVIDIA Corporation). All five versions of LJ002-0045 have 0% WER.

<table>
<thead><tr><th>LJ002-0045: <i>"The various wards were all about eleven feet in height,"</i></th><th>WER</th><th>UTMOS</th><th>Audio</th></tr></thead>
<tbody>
<tr><td>Real recording</td><td>0%</td><td>4.38</td><td><audio controls preload="none" src="/audio/tts4/real-LJ002-0045.mp3"></audio></td></tr>
<tr><td>Ground-truth mel → HiFi-GAN</td><td>0%</td><td>3.77</td><td><audio controls preload="none" src="/audio/tts4/gt-hifigan-LJ002-0045.mp3"></audio></td></tr>
<tr><td>Tacotron 2 → HiFi-GAN</td><td>0%</td><td>3.97</td><td><audio controls preload="none" src="/audio/tts4/tacotron2-hifigan-LJ002-0045.mp3"></audio></td></tr>
<tr><td>Ground-truth mel → BigVGAN-v2</td><td>0%</td><td>4.36</td><td><audio controls preload="none" src="/audio/tts4/gt-bigvgan-LJ002-0045.mp3"></audio></td></tr>
<tr><td>Tacotron 2 → BigVGAN-v2</td><td>0%</td><td>1.95</td><td><audio controls preload="none" src="/audio/tts4/tacotron2-bigvgan-LJ002-0045.mp3"></audio></td></tr>
</tbody>
</table>

<details>
<summary>Two more sentences (LJ001-0019, LJ003-0141)</summary>

<table>
<thead><tr><th>Sentence</th><th>Condition</th><th>WER</th><th>UTMOS</th><th>Audio</th></tr></thead>
<tbody>
<tr><td rowspan="5">LJ001-0019: <i>"and which developed more completely and satisfactorily on the side of the "lower-case" than the capital letters;"</i></td><td>Real recording</td><td>11.1%</td><td>4.08</td><td><audio controls preload="none" src="/audio/tts4/real-LJ001-0019.mp3"></audio></td></tr>
<tr><td>Ground-truth mel → HiFi-GAN</td><td>11.1%</td><td>3.18</td><td><audio controls preload="none" src="/audio/tts4/gt-hifigan-LJ001-0019.mp3"></audio></td></tr>
<tr><td>Tacotron 2 → HiFi-GAN</td><td>0%</td><td>3.77</td><td><audio controls preload="none" src="/audio/tts4/tacotron2-hifigan-LJ001-0019.mp3"></audio></td></tr>
<tr><td>Ground-truth mel → BigVGAN-v2</td><td>11.1%</td><td>4.30</td><td><audio controls preload="none" src="/audio/tts4/gt-bigvgan-LJ001-0019.mp3"></audio></td></tr>
<tr><td>Tacotron 2 → BigVGAN-v2</td><td>0%</td><td>1.94</td><td><audio controls preload="none" src="/audio/tts4/tacotron2-bigvgan-LJ001-0019.mp3"></audio></td></tr>
<tr><td rowspan="5">LJ003-0141: <i>"Felons who could pay the price were permitted, irrespective of their character or offenses,"</i></td><td>Real recording</td><td>0%</td><td>4.38</td><td><audio controls preload="none" src="/audio/tts4/real-LJ003-0141.mp3"></audio></td></tr>
<tr><td>Ground-truth mel → HiFi-GAN</td><td>0%</td><td>3.92</td><td><audio controls preload="none" src="/audio/tts4/gt-hifigan-LJ003-0141.mp3"></audio></td></tr>
<tr><td>Tacotron 2 → HiFi-GAN</td><td>0%</td><td>3.87</td><td><audio controls preload="none" src="/audio/tts4/tacotron2-hifigan-LJ003-0141.mp3"></audio></td></tr>
<tr><td>Ground-truth mel → BigVGAN-v2</td><td>0%</td><td>4.34</td><td><audio controls preload="none" src="/audio/tts4/gt-bigvgan-LJ003-0141.mp3"></audio></td></tr>
<tr><td>Tacotron 2 → BigVGAN-v2</td><td>0%</td><td>1.51</td><td><audio controls preload="none" src="/audio/tts4/tacotron2-bigvgan-LJ003-0141.mp3"></audio></td></tr>
</tbody>
</table>

The 11.1% on LJ001-0019 is a spelling difference: after normalization the reference has "lower case" and Whisper writes "lowercase", which the scorer counts as two word errors out of 18. It happens on the real recording too. The Griffin-Lim versions are in [Part 3](/2026/03/22/tts-3-tacotron-2/#listening-samples).

</details>

## Why does BigVGAN struggle with Tacotron's mels?

The obvious explanation is that BigVGAN never saw predicted mels (its model card says it wasn't fine-tuned). But our HiFi-GAN never saw them either: it was trained only on mels of real recordings. So what's different about Tacotron's mels, and why does one vocoder cope?

First, a check that the inputs are compatible. BigVGAN-v2 (Lee et al., 2022; the `22khz_80band_fmax8k_256x` checkpoint) uses the same sample rate, FFT, hop, window and 80 Slaney mels from 0 to 8,000 Hz as I do. The only difference is framing: it doesn't center its frames, so its frame $t$ sits 128 samples later than mine. My mels of audio shifted by 128 samples match its mels to $1.6 \times 10^{-5}$ mean absolute difference, so my mels describe the same audio its own would, offset by 128 samples (5.8 ms). The model card doesn't itemize its training data, so the test sentences may have been in it. That could flatter its real-mel score. It can't explain the Tacotron score.

**Tacotron's mels are smoother.** Across the 100 test sentences, the mean absolute change between adjacent frames is 0.30 in Tacotron's log-mels against 0.46 in the real ones, 35% less. Between adjacent mel bins it's 0.39 against 0.57, 31% less. A plausible cause, which I didn't test, is Tacotron's mean-squared-error loss, which rewards predicting the average of plausible frames (Part 0's one-to-many problem again).

![Ground-truth and Tacotron 2 log-mel spectrograms of LJ002-0045 side by side. The Tacotron mel shows the same harmonic structure with less fine texture between harmonics and in the high bands](/images/tts4/mels.png)

To see whether smoothness alone produces the drop, I blurred the *real* mels until they were as smooth as Tacotron's and put all three inputs through both vocoders. This ran on the CPU on the first 20 test sentences:

```python
from scipy.ndimage import gaussian_filter

def smoothness(m):                    # m: (80 bins, T frames) log-mel
    d_time = np.abs(np.diff(m, axis=1)).mean()
    d_freq = np.abs(np.diff(m, axis=0)).mean()
    return d_time, d_freq

blurred = gaussian_filter(real_mel, sigma=(0.6, 0.9), mode="nearest")   # 0.6 bins, 0.9 frames
```

On these sentences the blur brings adjacent-frame change to 0.31 (Tacotron: 0.30) and adjacent-bin change to 0.38 (Tacotron: 0.38). The unblurred conditions reproduced the scored run's UTMOS to within 0.02 per sentence.

| Input mel (20 sentences) | HiFi-GAN (ours) | BigVGAN-v2 |
|---|---|---|
| Real | 3.60 | 4.25 |
| Real, blurred to Tacotron's smoothness | 3.06 | 2.53 |
| Tacotron 2 | 3.84 | 1.92 |

Blurring costs BigVGAN 1.72 UTMOS (1.60 to 1.84, lower on all 20) and our HiFi-GAN 0.54 (0.48 to 0.60). So BigVGAN is much more sensitive to this kind of smoothing. That doesn't mean smoothing explains 1.72 of its 2.33-point drop on these sentences: a Gaussian blur changes several properties at once and doesn't reproduce Tacotron's mels. Our HiFi-GAN scores 0.78 *higher* on Tacotron's mels than on blurred real mels, and BigVGAN 0.61 lower, so Tacotron's mels differ from real ones in ways the blur doesn't imitate.

I also measured how closely each vocoder reproduces the mel it's given: the mean absolute difference between the log-mel of its output and its input, with BigVGAN's output shifted back by 128 samples. For BigVGAN it's 0.10 on real mels and 0.14 on Tacotron's. For our HiFi-GAN it's 0.43 and 0.32. BigVGAN follows its input far more literally.

My hypothesis is that BigVGAN, a large vocoder built to turn any mel into the matching waveform, faithfully reproduces a too-smooth spectrogram, and UTMOS scores the result low. Our small HiFi-GAN fits its input more loosely, which on these inputs happens to help. Testing that properly would need a listening test and more than one model of each kind. The HiFi-GAN paper found that Tacotron 2's predicted mels were "already noisy" and fine-tuned its vocoders on them, which raised their listening-test scores. I haven't tried that yet, for either vocoder.

## Which vocoder would I use?

For this Tacotron, our HiFi-GAN. It's also fast: at batch 1 it runs 527 times faster than real time on the laptop GPU and 30 times on the CPU. BigVGAN runs at 19 times real time on the GPU and 1.2 times on the CPU (without its custom CUDA kernel, which the model card says speeds up inference).

If I'd picked a vocoder by resynthesizing real recordings, I'd have picked BigVGAN, and for this acoustic model that would have been the wrong choice. Test the vocoder on the mels your model actually produces.

**Next:** Part 5 keeps this HiFi-GAN and changes what feeds it. FastSpeech 2 predicts how long each sound lasts instead of learning where to put its attention, and generates all frames in parallel.

## References

1. Kong, J., Kim, J., and Bae, J. "HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis." NeurIPS 2020. [arXiv:2010.05646](https://arxiv.org/abs/2010.05646)
2. van den Oord, A., et al. "WaveNet: A Generative Model for Raw Audio." 2016. [arXiv:1609.03499](https://arxiv.org/abs/1609.03499)
3. Kumar, K., et al. "MelGAN: Generative Adversarial Networks for Conditional Waveform Synthesis." NeurIPS 2019. [arXiv:1910.06711](https://arxiv.org/abs/1910.06711)
4. Lee, S., et al. "BigVGAN: A Universal Neural Vocoder with Large-Scale Training." ICLR 2023. [arXiv:2206.04658](https://arxiv.org/abs/2206.04658). Weights: [huggingface.co/nvidia/bigvgan_v2_22khz_80band_fmax8k_256x](https://huggingface.co/nvidia/bigvgan_v2_22khz_80band_fmax8k_256x)
5. Mao, X., et al. "Least Squares Generative Adversarial Networks." ICCV 2017. [arXiv:1611.04076](https://arxiv.org/abs/1611.04076)
6. Shen, J., et al. "Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram Predictions" (Tacotron 2). ICASSP 2018. [arXiv:1712.05884](https://arxiv.org/abs/1712.05884)
7. Saeki, T., et al. "UTMOS: UTokyo-SaruLab System for VoiceMOS Challenge 2022." Interspeech 2022. [arXiv:2204.02152](https://arxiv.org/abs/2204.02152)
8. Ito, K., and Johnson, L. "The LJ Speech Dataset." 2017. [keithito.com/LJ-Speech-Dataset](https://keithito.com/LJ-Speech-Dataset/)
9. jik876. "HiFi-GAN" (official implementation). [github.com/jik876/hifi-gan](https://github.com/jik876/hifi-gan)
