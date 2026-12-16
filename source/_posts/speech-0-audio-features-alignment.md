---
title: "Speech Models, Part 0: Audio, Features, and the Alignment Problem"
date: 2025-11-08 10:00:00
mathjax: true
toc: true
tags:
  - machine-learning
  - speech
  - asr
  - pytorch
categories:
  - Machine Learning
---

This is the start of a series that goes from the speech recognizers of the mid-2010s to today's speech LLMs. Everything is built in plain PyTorch and runs on one laptop GPU, and each post adds its results to a single table that keeps growing.

Before any model, three things need to be clear: what audio looks like to a computer, what features we feed a model, and why speech recognition has a problem that most text tasks don't, namely **alignment**.

<!-- more -->

## The plan

| Part | Topic |
|---|---|
| **0** | Audio, features, and the alignment problem (this post) |
| 1 | [Keyword spotting from scratch](/2025/11/20/speech-1-keyword-spotting/) |
| 2 | [CTC from first principles](/2025/12/09/speech-2-ctc-from-first-principles/) |
| 3 | [A DeepSpeech2-style recognizer on LibriSpeech](/2025/12/28/speech-3-deepspeech2-librispeech/) |
| 4 | [Decoding with beam search and a language model](/2026/01/11/speech-4-beam-search-language-model/) |
| 5 | [Listen, Attend and Spell](/2026/02/01/speech-5-listen-attend-spell/) |
| 6 | [RNN-Transducer](/2026/02/28/speech-6-rnn-transducer/) |
| 7 | Conformer |
| 8–10 | Self-supervised models (wav2vec 2.0, HuBERT), Whisper, and a benchmark of current models |
| 11–14 | Audio codecs, a mini speech LLM, post-training it, and full-duplex speech |

## Audio is a long list of numbers

A microphone measures air pressure. Speech recognition usually works at 16,000 samples per second, which captures frequencies up to 8 kHz (half the sampling rate). That covers what matters for understanding speech. A 4-second utterance is therefore 64,000 numbers:

```python
import soundfile as sf
wav, sr = sf.read("2428-83699-0028.flac", dtype="float32")  # (64000,), 16000
```

A quick note on tooling: torchaudio is in maintenance mode, and `torchaudio.load` now needs FFmpeg through TorchCodec. For plain WAV and FLAC files, `soundfile` is the simplest option.

![Waveform, spectrogram, and log-mel features for one LibriSpeech utterance](/images/speech-basics/pipeline.png)

This is the recording in the figure (4.0 s), saved as 64 kbps MP3 at its original 16 kHz with no level normalization:

<table>
<thead><tr><th>Transcript</th><th>Audio</th></tr></thead>
<tbody>
<tr><td>there's a knocker if none of em haven't twisted it off</td><td><audio controls preload="none" src="/audio/speech0/2428-83699-0028.mp3"></audio></td></tr>
</tbody>
</table>

Audio: LibriSpeech (CC BY 4.0), utterance 2428-83699-0028.

The waveform (top) shows *when* there's sound, but hardly *what* sound it is. Two people saying the same word produce completely different waveforms. Speech information lives in **which frequencies are active over time**.

## From waveform to spectrogram

The short-time Fourier transform (STFT) slices the audio into overlapping windows and measures the frequency content of each:

- **Window:** 25 ms (400 samples), short enough that the vocal tract is roughly stationary inside it.
- **Hop:** 10 ms (160 samples), so we get 100 frames per second.
- **FFT size:** 512, giving 257 frequency bins from 0 to 8 kHz.

```python
spec = torch.stft(wav, n_fft=512, hop_length=160, win_length=400,
                  window=torch.hann_window(400), return_complex=True)
power = spec.abs() ** 2      # (257, frames)
```

The middle panel shows the log of this power. You can now see structure: horizontal stripes (harmonics of the voice's pitch), dark bands between them, and broad bright regions (formants, the resonances of the mouth that distinguish vowels). The noisy, high-frequency bursts are fricatives like "s" and "f".

## From spectrogram to log-mel features

Two more steps match the features to how we hear:

1. **Mel scale.** We hear pitch roughly logarithmically: 100 Hz vs 200 Hz sounds like a big difference, 7,100 vs 7,200 Hz doesn't. The mel scale, $m = 2595 \log_{10}(1 + f/700)$, captures this. We pool the 257 linear bins into 80 triangular filters spaced evenly on the mel scale.
2. **Log.** Loudness perception is also roughly logarithmic, and the log turns a huge dynamic range into numbers a network can handle.

![80 triangular mel filters](/images/speech-basics/mel-filterbank.png)

The filterbank is about 15 lines:

```python
def mel_filterbank(n_mels=80, n_fft=512, sr=16000):
    mels = torch.linspace(hz_to_mel(0), hz_to_mel(sr / 2), n_mels + 2)
    hz = torch.tensor([mel_to_hz(m.item()) for m in mels])
    bins = torch.linspace(0, sr / 2, n_fft // 2 + 1)
    lo, ctr, hi = hz[:-2, None], hz[1:-1, None], hz[2:, None]
    up = (bins - lo) / (ctr - lo)          # rising edge of each triangle
    down = (hi - bins) / (hi - ctr)        # falling edge
    return torch.clamp(torch.minimum(up, down), min=0.0)   # (80, 257)

log_mel = torch.log(mel_filterbank() @ power + 1e-6)       # (80, frames)
```

I checked this against torchaudio's `MelSpectrogram` with the same settings. The filterbanks agree to within 4×10⁻⁶ and the final log-mel features to within 3×10⁻⁵, which is float32 rounding. Every model in this series uses this front end, computed on the GPU inside the model.

That's the bottom panel, and it's what the models see: an 80 × 401 image for 4 seconds of audio. That's only half as many numbers as the waveform (8,000 per second instead of 16,000), but the information is now organized by frequency and time, so the patterns that distinguish sounds are local and easy for a network to pick up. The phase is gone, which is fine for recognition (and a problem for speech synthesis).

## The alignment problem

Here's what makes speech recognition different from, say, translation. The input is a sequence of **frames**, 100 per second. The output is a sequence of **characters** or words. The two have different lengths, and we don't know which frames belong to which character.

I measured the gap on the 1,089 utterances of Mini LibriSpeech dev-clean (2.0 hours of read English):

| Statistic | Value |
|---|---|
| Frames per character, median | 7.0 |
| Frames per character, 5th–95th percentile | 5.5 – 10.6 |
| Characters per second | 14.2 |
| Words per second | 2.7 |

![Distribution of feature frames per transcript character](/images/speech-basics/frames-per-char.png)

So each character covers about 7 frames on average, but:

- **The ratio varies.** Some speakers talk twice as fast as others, and the ratio varies inside every sentence too. A long "sss" covers many frames, a "t" only a few, and pauses cover dozens of frames with no character at all.
- **No one labels the timing.** LibriSpeech gives the transcript for each utterance, not where each letter starts and ends. Labeling that by hand is slow and ambiguous: where exactly does an "r" end and a vowel begin?

Early systems handled this with hidden Markov models and a separately trained alignment. Modern end-to-end models handle it inside the loss function. That's what Part 2, on CTC, is about. Attention and transducers (Parts 5–6) are the other two answers.

## Measuring success: word error rate

ASR is scored with **word error rate**: the minimum number of word substitutions ($S$), deletions ($D$), and insertions ($I$) to turn the hypothesis into the reference, divided by the number of reference words $N$:

$$\text{WER} = \frac{S + D + I}{N}$$

WER can exceed 100%, since insertions are unbounded. And it depends heavily on **text normalization**. Here's a constructed example: a perfect transcription, formatted the way a modern model would write it, against a LibriSpeech-style reference.

| | Text | WER |
|---|---|---|
| Reference | `MISTER QUILTER IS THE APOSTLE OF THE MIDDLE CLASSES AND WE ARE GLAD TO WELCOME HIS GOSPEL` | |
| Hypothesis | `Mr. Quilter is the apostle of the middle classes, and we're glad to welcome his gospel.` | **100%** (raw) |
| Both normalized | lowercase, expand "we're", strip punctuation, expand "mr" | **0%** |
| Hypothesis with one real error ("a possible" for "apostle") | | **11.8%** (1 substitution + 1 insertion) |

The raw score is 100% because every word differs in case or punctuation, and "we're" vs "we are" counts as a substitution plus a deletion.

Order matters in normalization too. If you strip punctuation first, "we're" becomes "were", a different word. And "mr." won't match a word-boundary rule while the period is attached. I hit both bugs writing this post.

Whisper-era papers made this a standard concern: Whisper ships its own English normalizer, and comparing WERs across papers with different normalizers is meaningless. This series uses `jiwer` with one fixed normalization, written down in each post.

## Takeaways

- A second of 16 kHz audio is 16,000 samples. Log-mel features turn it into 100 frames × 80 numbers, organized by time and frequency, with the phase dropped.
- The front end is about 30 lines of PyTorch: STFT, a triangular mel filterbank, and a log. It matches torchaudio to rounding error.
- Speech has about 7 frames per character, and the ratio varies widely with no timing labels. Every ASR architecture is, at heart, a different answer to this alignment problem.
- WER needs a fixed normalization. Without one, a perfect transcript can score 100%.

**Next:** [Part 1](/2025/11/20/speech-1-keyword-spotting/) trains a first model, a keyword spotter. It skips the alignment problem entirely by classifying a fixed 1-second window.

## References

1. Panayotov, V., et al. "LibriSpeech: An ASR corpus based on public domain audio books." ICASSP 2015. (Mini LibriSpeech is the small subset at [OpenSLR 31](https://www.openslr.org/31/).)
2. Stevens, S. S., Volkmann, J., and Newman, E. B. "A Scale for the Measurement of the Psychological Magnitude Pitch." JASA 1937. (The mel scale.)
3. Radford, A., et al. "Robust Speech Recognition via Large-Scale Weak Supervision." 2022. [arXiv:2212.04356](https://arxiv.org/abs/2212.04356) (Whisper, and its text normalizer.)
4. [jiwer](https://github.com/jitsi/jiwer): WER computation and text transforms.
