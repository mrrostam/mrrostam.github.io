---
title: "Text-to-Speech, Part 4: Neural Vocoders, from WaveNet to HiFi-GAN"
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

Every part of this series so far has ended at the same wall. [Part 1](/2026/02/15/tts-1-griffin-lim/) showed that Griffin-Lim can't get past a UTMOS of about 2.1–2.2 from an 80-bin mel spectrogram, however many iterations it runs. [Part 3](/2026/03/22/tts-3-tacotron-2/) trained Tacotron 2, and its mels through Griffin-Lim scored UTMOS 1.39, against 2.10 for the real mels through the same vocoder. Both numbers were mostly a measurement of Griffin-Lim.

This post replaces Griffin-Lim with a neural vocoder. I trained HiFi-GAN V2 (Kong et al., 2020), a 0.93M-parameter generator, on LJSpeech for 125,000 steps (about 12 hours on the laptop's RTX 3080), and compared it with a large pretrained vocoder, NVIDIA's BigVGAN-v2. On the same 100 held-out sentences as every part of this series:

- Real mels through our HiFi-GAN score **UTMOS 3.67**, against 2.10 through Griffin-Lim and 4.37 for the real recordings.
- Tacotron 2's mels through our HiFi-GAN score **UTMOS 3.75**, up from 1.39 through Griffin-Lim. Whisper WER is 3.20%.
- The pretrained BigVGAN is better on real mels (UTMOS 4.30) but much worse on Tacotron's mels (1.91). It's the most surprising result of the post, and I spend a section on it.
- Our HiFi-GAN runs at 0.0019 times real time on the GPU and 0.033 on the CPU.

<!-- more -->

## The vocoder problem, again

A mel spectrogram has no phase and only 80 frequency bands. Turning it back into audio means inventing the phase, the harmonics within each band and the detail above 8 kHz. Griffin-Lim invents only the phase, by searching for one that's consistent with the given magnitudes, and Part 1 showed that the missing frequency detail, not the phase, is what holds it back. A neural vocoder learns what real speech with a given mel spectrogram looks like, and generates all of it.

Part 1 ended with a target: "The UTMOS of 2.17 here is the number it has to beat." That was fast Griffin-Lim with 256 iterations, averaged over the 100 test sentences. With 32 iterations, as used in Part 3 and here, it scores 2.10.

## Autoregressive vocoders: WaveNet and WaveRNN

The first neural vocoders treated audio as a sequence and predicted it one sample at a time. **WaveNet** (van den Oord et al., 2016) models the waveform $x$ as a product of conditionals,

<div>
$$p(x \mid c) = \prod_{t=1}^{T} p(x_t \mid x_1, \dots, x_{t-1}, c)$$
</div>

where $c$ is the conditioning (for a vocoder, the mel spectrogram). Each conditional is a softmax over quantized amplitude values, computed by a stack of dilated causal convolutions, so the receptive field grows exponentially with depth. Tacotron 2 was designed around a WaveNet vocoder; the title of its paper is "Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram Predictions".

The problem is speed. Generation is sequential: to produce sample $t$ the network needs sample $t-1$, so one second of 22,050 Hz audio takes 22,050 forward passes, one after another. Training is parallel, because the real previous samples are known, but inference isn't.

**WaveRNN** (Kalchbrenner et al., 2018) kept the autoregressive model and made each step cheap: a single recurrent layer instead of a deep convolution stack, weight pruning to make it sparse, and a "subscale" scheme that generates several interleaved parts of the waveform at once. It was fast enough to run on a phone CPU, but still one step per sample (or per group of samples).

The next generation removed the sequential dependency. Flow-based models (Parallel WaveNet, WaveGlow) generate all samples at once from noise. GAN vocoders went further: a plain convolutional network that upsamples the mel spectrogram to a waveform in one forward pass, trained against a discriminator. MelGAN (Kumar et al., 2019) showed that this works; HiFi-GAN made it work well. I didn't run WaveNet or WaveRNN here, so this post has no measured numbers for them.

## HiFi-GAN

HiFi-GAN has one generator and two families of discriminators. My implementation follows the paper and the official code (jik876/hifi-gan); the code is `lab/tts4.py`.

### The generator

The input is the same log-mel spectrogram as in Part 3: 22,050 Hz audio, FFT size 1,024, hop 256, 80 mel bands from 0 to 8,000 Hz, natural log clamped at $10^{-5}$. One frame per 256 samples, so the generator has to upsample by exactly 256.

It does that with four transposed convolutions, with strides 8, 8, 2 and 2 ($8 \cdot 8 \cdot 2 \cdot 2 = 256$). The channel count starts at 128 and halves at each stage. After each upsampling, a **multi-receptive-field fusion** (MRF) module runs three residual blocks in parallel, with kernel sizes 3, 7 and 11, each a stack of convolutions with dilations 1, 3 and 5, and averages their outputs. The different kernel sizes give the blocks different receptive fields, so each sees patterns at a different time scale. A final convolution and a $\tanh$ give the waveform.

The paper has three generator sizes. V1 starts at 512 channels; V2 is the same network at 128 channels; V3 has fewer layers. I trained V2 only: **0.93M parameters**. The reason is in the departures section below.

### Two kinds of discriminator

A single discriminator on the raw waveform tends to miss things, so HiFi-GAN uses two sets of them, 70.7M parameters in total, all thrown away after training:

- **Multi-period discriminator (MPD)**, 41.1M parameters. Five sub-discriminators with periods $p$ = 2, 3, 5, 7 and 11. Each reshapes the 1-D waveform of length $T$ into a 2-D array of shape $T/p \times p$, so that column $k$ holds samples $k, k+p, k+2p, \dots$, and runs 2-D convolutions with kernels of width 1 along the period axis. Each sub-discriminator therefore looks at the periodic structure of the signal at one spacing. The periods are prime so that they overlap as little as possible. This is HiFi-GAN's main new component: voiced speech is periodic, and the MPD looks at that directly.
- **Multi-scale discriminator (MSD)**, 29.6M parameters, from MelGAN. Three sub-discriminators of strided, grouped 1-D convolutions, on the raw waveform, on a 2× average-pooled version and on a 4× average-pooled version. They judge the waveform's overall shape at three resolutions.

### The losses

With $D_k$ one of the 8 sub-discriminators, $s$ the mel spectrogram, $x$ the real waveform and $G(s)$ the generated one, the adversarial losses are least-squares GAN losses:

<div>
$$\mathcal{L}_{\text{adv}}(D_k) = \mathbb{E}\Big[(D_k(x) - 1)^2 + D_k(G(s))^2\Big], \qquad \mathcal{L}_{\text{adv}}(G; D_k) = \mathbb{E}\Big[(D_k(G(s)) - 1)^2\Big]$$
</div>

Two more terms keep the generator anchored to the target. **Feature matching** compares the activations of every layer $i$ of every discriminator on the real and the generated audio, and a **mel loss** compares the log-mel spectrograms $\phi$ of the two waveforms:

<div>
$$\mathcal{L}_{\text{FM}}(G; D_k) = \mathbb{E}\Big[\sum_{i} \frac{1}{N_i}\big\Vert D_k^{i}(x) - D_k^{i}(G(s))\big\Vert_1\Big], \qquad \mathcal{L}_{\text{mel}}(G) = \mathbb{E}\Big[\big\Vert \phi(x) - \phi(G(s))\big\Vert_1\Big]$$
</div>

<div>
$$\mathcal{L}_G = \sum_{k} \Big[\mathcal{L}_{\text{adv}}(G; D_k) + 2 \mathcal{L}_{\text{FM}}(G; D_k)\Big] + 45 \mathcal{L}_{\text{mel}}(G), \qquad \mathcal{L}_D = \sum_k \mathcal{L}_{\text{adv}}(D_k)$$
</div>

The weights 2 and 45 are the paper's. As in the official code, the mel in the loss covers 0 to 11,025 Hz (the full band), not the 0 to 8,000 Hz of the input, so the generator is penalized for wrong high frequencies that the input never described. The mel loss pulls the output toward the right spectrogram; the adversarial and feature-matching terms push it toward detail that the discriminators accept as real.

Training follows the paper and the official code: AdamW at $2 \times 10^{-4}$ with $\beta = (0.8, 0.99)$, the learning rate multiplied by 0.999 after every epoch, batch 16, random segments of 8,192 samples (32 mel frames). Each step updates the discriminators once, then the generator once.

### Departures from the paper

- **Precision.** The generator runs in fp32 (with TF32 matrix multiplies allowed), the discriminators under bf16 autocast, and all losses in fp32. In 2,000-step benchmark runs, all-fp32 trained at 1.76 steps/s and the mixed setup at 2.91 steps/s. The discriminators are about 90% of each step (forward plus backward at batch 16: generator 35 ms in fp32, MPD 102 ms, MSD 168 ms), so that's where bf16 pays. All-bf16 was slightly faster still (2.98 steps/s), but it would put the output waveform itself in bf16, whose 8-bit mantissa means about −48 dB of quantization. In 2,000-step runs from the same seed, the validation mel L1 was 0.682 for fp32 and 0.761 for the mixed setup: fp32 was ahead per step, the mixed setup did 1.65 times more steps per hour. One seed, early in training.
- **Much shorter training.** 125,000 steps (154 epochs) at batch 16. The paper doesn't give the step count for its main LJSpeech models in the text, but even its ablation models were trained for 500,000 steps, four times this run. 150,000–300,000 steps would have taken 14–29 hours at this speed.
- **A half-hop offset.** Training pairs take mel frames $[s, s+32)$ from the precomputed Part 3 mels and audio samples $[256 s, 256 s + 8192)$. The mels come from a centered STFT, so frame $s$ is centered on sample $256 s$, and the audio segment is offset by half a hop (128 samples) from the frame centers. A constant offset like this should be within what the generator's receptive field can learn, but I didn't run a version without it.
- **V2 only.** The plan was V2 and V3. Since the discriminators dominate the step time, V3's smaller generator would barely have trained faster, and V2 scored better than V3 in the paper's listening tests, so I trained V2 once.
- **No fine-tuning on Tacotron mels.** The paper's end-to-end experiment fine-tuned HiFi-GAN on Tacotron 2's predicted mels (teacher-forced) for up to 100,000 steps. Mine is trained on mels of real recordings only, so every Tacotron result below is a vocoder seeing predicted mels for the first time.

### The pretrained reference

The series plan calls for a pretrained vocoder next to the home-trained one, so a weak HiFi-GAN can't hide differences between acoustic models. I used **BigVGAN-v2** (Lee et al., 2022; NVIDIA's `bigvgan_v2_22khz_80band_fmax8k_256x`, MIT license): 112M parameters, trained for 5M steps on what the model card calls a "large-scale compilation" of speech, environmental sounds and instruments. Its mel settings are identical to mine (sample rate, FFT, hop, window, 80 Slaney mels from 0 to 8,000 Hz, natural log, clamp at $10^{-5}$). The only difference is framing: BigVGAN pads by 384 samples and doesn't center, so its frame $t$ sits 128 samples later than mine. My mels of the audio shifted by 128 samples match its mels to $1.6 \times 10^{-5}$ mean absolute difference, so feeding it my mels just delays its output by 128 samples (5.8 ms), which none of the metrics care about.

Vocos, the other pretrained option in the plan, expects 24 kHz audio and 100 mel bands, so it can't take these mels and isn't in the comparison. The model card doesn't itemize BigVGAN's training data, so the test sentences may or may not have been in it.

## Training

The run took 12.1 hours from start to the end of training, at 2.92 steps/s for most of it, with a peak of 7.1 GB of GPU memory. The speed dipped twice, between steps 1,900 and 4,300 and between 21,900 and 23,800, to as low as 1.55 steps/s; the log doesn't say why. No step had a non-finite loss. The training set is the 13,000 LJSpeech clips left after removing the 100 test sentences.

Every 5,000 steps I measured the mel L1 (the loss's $\mathcal{L}_{\text{mel}}$) of full-length resynthesis on 20 of the test sentences. Separately, the generator was saved at 1k, 5k, 10k, 25k, 50k, 75k, 100k and 125k steps, and after training each snapshot vocoded the real mels of 30 test sentences, scored with the full metric suite.

![Quality vs training steps on 30 held-out sentences. UTMOS rises from 1.24 at 1k steps to 2.75 at 25k, 3.23 at 50k and 3.56 at 100k and 125k; the real recordings score 4.34 and BigVGAN 4.26 on the same sentences, fast Griffin-Lim 2.21. Whisper WER falls from 23.3% at 1k to 1.6% at 25k and 0.6% at 125k. Validation mel L1 falls from 0.610 at 5k to 0.423 at 125k](/images/tts4/quality-vs-steps.png)

| Step | Hours | UTMOS (95% CI) | WER | Mel L1 |
|---|---|---|---|---|
| 1,000 | 0.1 | 1.24 (1.24–1.25) | 23.3% | 0.803 |
| 5,000 | 0.6 | 1.34 (1.32–1.36) | 12.2% | 0.606 |
| 10,000 | 1.1 | 1.65 (1.58–1.73) | 5.8% | 0.575 |
| 25,000 | 2.6 | 2.75 (2.62–2.87) | 1.6% | 0.494 |
| 50,000 | 5.0 | 3.23 (3.11–3.34) | 0.6% | 0.466 |
| 75,000 | 7.4 | 3.48 (3.34–3.62) | 1.0% | 0.439 |
| 100,000 | 9.8 | 3.56 (3.44–3.68) | 0.8% | 0.432 |
| 125,000 | 12.1 | 3.56 (3.44–3.68) | 0.6% | 0.420 |

30 sentences, 485 words; mel L1 here is on those 30 sentences, and hours are wall-clock time since the start of training.

**How long until it talks?** Intelligibility comes first. By 25,000 steps (2.6 hours), Whisper's WER on these 30 sentences is 1.6%. From 50,000 steps on, it stays between 0.6% and 1.0%, which is 3 to 5 word errors in 485 words, and the differences between those snapshots are noise.

**Naturalness takes longer.** UTMOS passes fast Griffin-Lim (2.21 on these sentences) somewhere between 10,000 and 25,000 steps, and keeps climbing to 3.56 at 100,000 steps. It's flat from there to 125,000 (3.559 and 3.556), while the validation mel L1 was still falling slowly (0.435 at 100k, 0.423 at 125k). So more steps might still help the waveform match the mel, but UTMOS had stopped moving by the end of this budget. With one run, I can't say whether it would start moving again with more training.

## Results

The final generator (step 125,000) on all 100 test sentences, with three vocoders and two kinds of mel input:

![Whisper WER and UTMOS for seven conditions. Real recording 1.97%, 4.37. Ground-truth mel through fast Griffin-Lim 1.97%, 2.10; Tacotron 2 through fast Griffin-Lim 2.65%, 1.39. Ground-truth mel through our HiFi-GAN 2.40%, 3.67; Tacotron 2 through our HiFi-GAN 3.20%, 3.75. Ground-truth mel through BigVGAN-v2 2.15%, 4.30; Tacotron 2 through BigVGAN-v2 2.58%, 1.91](/images/tts4/results.png)

| Condition | WER | CER | UTMOS (95% CI) | Speaker similarity |
|---|---|---|---|---|
| Real recording | 1.97% | 0.71% | 4.37 (4.35–4.39) | (0.959 to another clip) |
| Ground-truth mel → fast GL ×32 | 1.97% | 0.70% | 2.10 (2.02–2.18) | 0.981 |
| Tacotron 2 → fast GL ×32 | 2.65% | 0.92% | 1.39 (1.36–1.42) | 0.949 |
| **Ground-truth mel → HiFi-GAN (ours)** | **2.40%** | **0.83%** | **3.67 (3.61–3.74)** | **0.987** |
| **Tacotron 2 → HiFi-GAN (ours)** | **3.20%** | **0.97%** | **3.75 (3.69–3.81)** | **0.964** |
| Ground-truth mel → BigVGAN-v2 | 2.15% | 0.68% | 4.30 (4.26–4.33) | 0.997 |
| Tacotron 2 → BigVGAN-v2 | 2.58% | 0.79% | 1.91 (1.85–1.97) | 0.942 |

Speaker similarity is against the original recording of the same sentence. The two Griffin-Lim rows were rerun in this evaluation and match Part 3's numbers. The Tacotron 2 mels are the same free-running outputs as in Part 3 (same checkpoint, same seed).

All seven conditions are scored on the same 100 sentences, so the comparisons below are **paired**: for each pair of conditions I took the per-sentence differences, counted how many sentences go each way, and bootstrapped a 95% interval on the mean difference. For WER the per-sentence difference is of per-sentence WER, so its mean isn't exactly the difference of the corpus WERs above.

### Our HiFi-GAN against Griffin-Lim

On real mels, HiFi-GAN beats Griffin-Lim by 1.57 UTMOS (paired 95% CI 1.49 to 1.65), and it scores higher on all 100 sentences. On Tacotron's mels the gap is 2.36 (2.30 to 2.42), again on all 100. So the Part 3 numbers were mostly Griffin-Lim: the same Tacotron mels go from 1.39 to 3.75.

WER doesn't move much. Tacotron's mels give 3.20% through HiFi-GAN against 2.65% through Griffin-Lim: 10 sentences worse, 3 better, 87 the same, and the interval on the mean difference includes zero (−0.04 to +1.61 points). On 100 sentences of about 16 words each, a difference of half a point is a handful of words, and I'd call it noise.

### Our HiFi-GAN against the real recordings

The gap that's left is in naturalness. Real mels through our HiFi-GAN score 0.70 UTMOS below the recordings (0.64 to 0.76), and lower on all 100 sentences. WER is 2.40% against 1.97%, with 7 sentences worse, 1 better and 92 the same. That's a small difference in a few sentences, consistent with noise or with a small real loss; 100 sentences can't separate the two.

### Tacotron mels against real mels, both through HiFi-GAN

- **WER: 3.20% against 2.40%.** Tacotron is worse on 14 sentences and better on 5. The interval on the mean per-sentence difference just excludes zero (+0.09 to +1.97 points), which makes this suggestive but no more, given how many comparisons this post makes. Four of the 14 are words Part 3 found misheard through Griffin-Lim too: "subpoenaed" heard as "saponate", "St. Sepulchre's" as "set sepulchres", "access" as "axis", "FBI" as "FBA". Those errors follow Tacotron's mels across both vocoders.
- **UTMOS: 3.75 against 3.67**, so Tacotron's mels score slightly *higher*. The paired difference is +0.07 with an interval of −0.01 to +0.16, and Tacotron is higher on 57 sentences and lower on 43. That's within noise. I have no measurement that explains it, so I'll only say the two are indistinguishable on UTMOS here.
- **Speaker similarity: 0.964 against 0.987**, lower on 98 of 100 sentences. Unlike UTMOS, this one clearly separates them.

### BigVGAN: best on real mels, worst neural result on Tacotron's

On real mels, BigVGAN scores **4.30**, 0.62 above our HiFi-GAN (0.56 to 0.68), and higher on 97 of 100 sentences. It's within 0.07 of the recordings themselves (0.04 to 0.10 below; lower on 71 sentences). Its speaker similarity is 0.997. Its WER of 2.15% against our 2.40% is noise (5 sentences worse, 7 better).

On Tacotron's mels, it scores **1.91**. That's 2.39 below its own score on real mels, and 1.84 below our HiFi-GAN on the same Tacotron mels; both gaps hold on all 100 sentences. It's still above Griffin-Lim on Tacotron mels (by 0.52, on 95 of 100 sentences). WER isn't affected: 2.58%, no different from our HiFi-GAN's 3.20% on the same mels (3 sentences worse, 10 better, interval −1.69 to +0.27 points). Whisper understands the words; UTMOS strongly dislikes the audio.

## Why does BigVGAN fail on Tacotron's mels?

One explanation that comes to mind is that BigVGAN was never trained on predicted mels. The model card lists it as not fine-tuned, so that's likely true, but it can't be the difference here: **our HiFi-GAN wasn't trained on predicted mels either.** Both vocoders only ever saw mels computed from real recordings. So the question is what's different about Tacotron's mels, and why one vocoder handles that difference and the other doesn't.

**Tacotron's mels are smoother.** Across all 100 test sentences, the mean absolute change between adjacent frames is 0.30 in Tacotron's log-mels against 0.46 in the real ones, 35% less. Between adjacent mel bins it's 0.39 against 0.57, 31% less. A likely reason, which I didn't test: Tacotron is trained with a mean-squared-error loss, which rewards predicting the average of plausible frames, and averages are smooth. Side by side:

![Ground-truth and Tacotron 2 log-mel spectrograms of LJ002-0045 side by side. The Tacotron mel shows the same harmonic structure with less fine texture between harmonics and in the high bands](/images/tts4/mels.png)

To test whether smoothness alone could do this, I ran a small follow-up on the CPU (`probe_tts4_bigvgan.py`, first 20 test sentences). I blurred the *real* mels with a small Gaussian (0.6 bins along frequency, 0.9 frames along time), which brings their smoothness to Tacotron's level (adjacent-frame change 0.31 against Tacotron's 0.30, adjacent-bin 0.38 against 0.38 on these sentences), and put all three kinds of mel through both vocoders. The UTMOS of the unblurred conditions reproduced the scored run to within 0.02 per sentence.

| Input mel (20 sentences) | HiFi-GAN (ours) | BigVGAN-v2 |
|---|---|---|
| Real | 3.60 | 4.25 |
| Real, blurred to Tacotron's smoothness | 3.06 | 2.53 |
| Tacotron 2 | 3.84 | 1.92 |

- **Blurring alone costs BigVGAN 1.72 UTMOS** (paired interval 1.60 to 1.84, lower on all 20 sentences), most of the 2.33 it loses on Tacotron's mels. It costs our HiFi-GAN 0.54 (0.48 to 0.60). So BigVGAN is much more sensitive to a smooth input than our model is.
- **Blurring isn't the whole story.** Our HiFi-GAN scores 0.78 *higher* on Tacotron's mels than on blurred real mels, and BigVGAN 0.61 lower. Tacotron's mels differ from real ones in ways a Gaussian blur doesn't imitate, and I haven't measured which.
- **BigVGAN follows its input more literally.** I measured how far each output's mel spectrogram is from the mel it was given (mean absolute difference of log-mels). For BigVGAN it's 0.10 on real mels and 0.14 on Tacotron's; for our HiFi-GAN it's 0.43 and 0.32. BigVGAN reproduces the smooth spectrogram it's handed; ours lands much further from its input in both cases.

My reading, which these numbers support but don't prove: BigVGAN is a large, general vocoder that turns any mel spectrogram, from any sound, into the waveform that matches it, so it reproduces a too-smooth input closely (the 0.14 above), and UTMOS scores the result low. Our small HiFi-GAN has only ever heard one speaker, and fits its input more loosely, which on these inputs happens to help. Testing that properly would need a listening test and more than one model of each kind. On these 20 sentences, by the way, our HiFi-GAN scores Tacotron's mels 0.24 above real ones (0.05 to 0.43); on all 100, as above, the gap is 0.07 and within noise, so I don't read anything into the subset.

The HiFi-GAN paper ran into the same thing from the other side. It found that Tacotron 2's predicted mels were "already noisy", and fine-tuned its vocoders on them (teacher-forced) for up to 100,000 steps, which raised their scores in its listening test. That's the standard fix, and the obvious next experiment here, for both vocoders.

## Speed

Real-time factor (RTF) is compute time divided by audio duration; below 1 is faster than real time. Batch 1, fp32 (TF32 allowed on the GPU), weight norm folded into the weights. The GPU numbers are over all 100 test sentences (636 s of audio), the CPU numbers over the first 10 (60 s) with 8 threads. Griffin-Lim's time includes the mel pseudo-inverse.

![Real-time factor on a log scale. GPU: our HiFi-GAN 0.0019, fast Griffin-Lim 0.0021, BigVGAN-v2 0.051. CPU: our HiFi-GAN 0.033, fast Griffin-Lim 0.014, BigVGAN-v2 0.82](/images/tts4/rtf.png)

| Vocoder | Parameters | RTF, GPU | RTF, CPU |
|---|---|---|---|
| HiFi-GAN V2 (ours) | 0.93M | 0.0019 (527× real time) | 0.033 (30×) |
| Fast Griffin-Lim ×32 | none | 0.0021 (484×) | 0.014 (71×) |
| BigVGAN-v2 | 112M | 0.051 (19×) | 0.82 (1.2×) |

This is the speed argument for GAN vocoders. One forward pass of a small convolutional network produces the whole waveform, so our HiFi-GAN is as fast as Griffin-Lim on the GPU and still 30 times faster than real time on a laptop CPU. BigVGAN is about 120 times bigger, 27 times slower on the GPU and 25 times slower on the CPU, where it only just keeps up with real time. I ran it without its custom CUDA kernel, which the model card says speeds up inference.

## Listening samples

The first three test sentences, as in Part 3, through each condition. The files are the audio that was scored: resampled to 16 kHz, no level normalization, saved as 64 kbps MP3. The numbers are for these clips only. LJSpeech is in the public domain (Keith Ito, 2017); the clips are LJ001-0019, LJ002-0045 and LJ003-0141. The BigVGAN clips are outputs of NVIDIA's BigVGAN-v2 (`nvidia/bigvgan_v2_22khz_80band_fmax8k_256x`, MIT license, © 2024 NVIDIA Corporation).

<table>
<thead><tr><th>Sentence</th><th>Condition</th><th>WER</th><th>UTMOS</th><th>Audio</th></tr></thead>
<tbody>
<tr><td rowspan="5">LJ001-0019: <i>"and which developed more completely and satisfactorily on the side of the "lower-case" than the capital letters;"</i></td><td>Real recording</td><td>11.1%</td><td>4.08</td><td><audio controls preload="none" src="/audio/tts4/real-LJ001-0019.mp3"></audio></td></tr>
<tr><td>Ground-truth mel → HiFi-GAN</td><td>11.1%</td><td>3.18</td><td><audio controls preload="none" src="/audio/tts4/gt-hifigan-LJ001-0019.mp3"></audio></td></tr>
<tr><td>Tacotron 2 → HiFi-GAN</td><td>0%</td><td>3.77</td><td><audio controls preload="none" src="/audio/tts4/tacotron2-hifigan-LJ001-0019.mp3"></audio></td></tr>
<tr><td>Ground-truth mel → BigVGAN-v2</td><td>11.1%</td><td>4.30</td><td><audio controls preload="none" src="/audio/tts4/gt-bigvgan-LJ001-0019.mp3"></audio></td></tr>
<tr><td>Tacotron 2 → BigVGAN-v2</td><td>0%</td><td>1.94</td><td><audio controls preload="none" src="/audio/tts4/tacotron2-bigvgan-LJ001-0019.mp3"></audio></td></tr>
<tr><td rowspan="5">LJ002-0045: <i>"The various wards were all about eleven feet in height,"</i></td><td>Real recording</td><td>0%</td><td>4.38</td><td><audio controls preload="none" src="/audio/tts4/real-LJ002-0045.mp3"></audio></td></tr>
<tr><td>Ground-truth mel → HiFi-GAN</td><td>0%</td><td>3.77</td><td><audio controls preload="none" src="/audio/tts4/gt-hifigan-LJ002-0045.mp3"></audio></td></tr>
<tr><td>Tacotron 2 → HiFi-GAN</td><td>0%</td><td>3.97</td><td><audio controls preload="none" src="/audio/tts4/tacotron2-hifigan-LJ002-0045.mp3"></audio></td></tr>
<tr><td>Ground-truth mel → BigVGAN-v2</td><td>0%</td><td>4.36</td><td><audio controls preload="none" src="/audio/tts4/gt-bigvgan-LJ002-0045.mp3"></audio></td></tr>
<tr><td>Tacotron 2 → BigVGAN-v2</td><td>0%</td><td>1.95</td><td><audio controls preload="none" src="/audio/tts4/tacotron2-bigvgan-LJ002-0045.mp3"></audio></td></tr>
<tr><td rowspan="5">LJ003-0141: <i>"Felons who could pay the price were permitted, irrespective of their character or offenses,"</i></td><td>Real recording</td><td>0%</td><td>4.38</td><td><audio controls preload="none" src="/audio/tts4/real-LJ003-0141.mp3"></audio></td></tr>
<tr><td>Ground-truth mel → HiFi-GAN</td><td>0%</td><td>3.92</td><td><audio controls preload="none" src="/audio/tts4/gt-hifigan-LJ003-0141.mp3"></audio></td></tr>
<tr><td>Tacotron 2 → HiFi-GAN</td><td>0%</td><td>3.87</td><td><audio controls preload="none" src="/audio/tts4/tacotron2-hifigan-LJ003-0141.mp3"></audio></td></tr>
<tr><td>Ground-truth mel → BigVGAN-v2</td><td>0%</td><td>4.34</td><td><audio controls preload="none" src="/audio/tts4/gt-bigvgan-LJ003-0141.mp3"></audio></td></tr>
<tr><td>Tacotron 2 → BigVGAN-v2</td><td>0%</td><td>1.51</td><td><audio controls preload="none" src="/audio/tts4/tacotron2-bigvgan-LJ003-0141.mp3"></audio></td></tr>
</tbody>
</table>

The 11.1% WER on LJ001-0019 is one word: Whisper writes "lowercase" for the reference's "lower-case", and the scorer counts that as an error. It happens on the real recording too. The Griffin-Lim versions are in [Part 3](/2026/03/22/tts-3-tacotron-2/#listening-samples).

## Limitations

- **One short run.** 125,000 steps against 500,000 for even the paper's ablation models, one seed, one configuration (V2). UTMOS had flattened by the end of this run, but a longer or differently tuned run could end elsewhere.
- **UTMOS is the only naturalness measure.** It's a model trained to predict human ratings, not a listening test, and Part 0 showed it saturates near 1.3. The BigVGAN-on-Tacotron result in particular is a UTMOS result: Whisper has no trouble with that audio. I can't listen to the clips, so every claim here is a measured number.
- **Small samples.** WER differences of a few tenths of a point on 100 sentences are a few words, and the quality-vs-steps curve uses 30 sentences. The CPU speed is measured on 10 sentences.
- **No fine-tuning on predicted mels.** Both vocoders see Tacotron's mels for the first time at test time. The paper's fix for that wasn't tried.
- **BigVGAN's training data isn't itemized**, so the test sentences may have been in it. That could flatter its real-mel numbers. It doesn't explain its Tacotron-mel numbers.
- **The departures** (mixed precision, the half-hop offset, the short budget) were each chosen for a reason, but none was compared against the paper's setup over a full run.

## Takeaways

- Autoregressive vocoders like WaveNet and WaveRNN generate one sample after another. GAN vocoders like HiFi-GAN generate the whole waveform in one pass, which is the speed argument for them: our 0.93M-parameter HiFi-GAN runs at 0.0019 times real time on the GPU and 0.033 on the CPU.
- HiFi-GAN V2, trained for 12 hours on a laptop, lifts real mels from UTMOS 2.10 (Griffin-Lim) to 3.67, and Tacotron 2's mels from 1.39 to 3.75. The real recordings score 4.37.
- It was intelligible early (WER 1.6% on 30 sentences at 25,000 steps, 2.6 hours) and its UTMOS stopped improving around 100,000 steps.
- Through our HiFi-GAN, Tacotron's mels and the real mels can't be told apart on UTMOS (3.75 against 3.67, within noise). Tacotron is slightly worse on WER and clearly worse on speaker similarity.
- The pretrained BigVGAN-v2 is far better on real mels (4.30) and far worse on Tacotron's (1.91). Neither vocoder was trained on predicted mels, so that alone doesn't explain it. Tacotron's mels are measurably smoother than real ones; blurring real mels to the same smoothness costs BigVGAN 1.72 UTMOS and our HiFi-GAN 0.54, and BigVGAN reproduces its input mel far more literally. That accounts for much of the gap, not all of it.

**Next:** Part 5 replaces Tacotron's attention with explicit durations: FastSpeech 2, a non-autoregressive acoustic model, through the HiFi-GAN trained here.

## References

1. Kong, J., Kim, J., and Bae, J. "HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis." NeurIPS 2020. [arXiv:2010.05646](https://arxiv.org/abs/2010.05646)
2. van den Oord, A., et al. "WaveNet: A Generative Model for Raw Audio." 2016. [arXiv:1609.03499](https://arxiv.org/abs/1609.03499)
3. Kalchbrenner, N., et al. "Efficient Neural Audio Synthesis" (WaveRNN). ICML 2018. [arXiv:1802.08435](https://arxiv.org/abs/1802.08435)
4. Kumar, K., et al. "MelGAN: Generative Adversarial Networks for Conditional Waveform Synthesis." NeurIPS 2019. [arXiv:1910.06711](https://arxiv.org/abs/1910.06711)
5. Prenger, R., Valle, R., and Catanzaro, B. "WaveGlow: A Flow-based Generative Network for Speech Synthesis." ICASSP 2019. [arXiv:1811.00002](https://arxiv.org/abs/1811.00002)
6. Lee, S., et al. "BigVGAN: A Universal Neural Vocoder with Large-Scale Training." ICLR 2023. [arXiv:2206.04658](https://arxiv.org/abs/2206.04658). Weights: [huggingface.co/nvidia/bigvgan_v2_22khz_80band_fmax8k_256x](https://huggingface.co/nvidia/bigvgan_v2_22khz_80band_fmax8k_256x)
7. Siuzdak, H. "Vocos: Closing the Gap between Time-Domain and Fourier-Based Neural Vocoders for High-Quality Audio Synthesis." 2023. [arXiv:2306.00814](https://arxiv.org/abs/2306.00814)
8. Mao, X., et al. "Least Squares Generative Adversarial Networks." ICCV 2017. [arXiv:1611.04076](https://arxiv.org/abs/1611.04076)
9. Shen, J., et al. "Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram Predictions" (Tacotron 2). ICASSP 2018. [arXiv:1712.05884](https://arxiv.org/abs/1712.05884)
10. Saeki, T., et al. "UTMOS: UTokyo-SaruLab System for VoiceMOS Challenge 2022." Interspeech 2022. [arXiv:2204.02152](https://arxiv.org/abs/2204.02152)
11. Ito, K., and Johnson, L. "The LJ Speech Dataset." 2017. [keithito.com/LJ-Speech-Dataset](https://keithito.com/LJ-Speech-Dataset/)
12. jik876. "HiFi-GAN" (official implementation). [github.com/jik876/hifi-gan](https://github.com/jik876/hifi-gan)
