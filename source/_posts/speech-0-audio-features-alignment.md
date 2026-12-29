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

Listen to the four-second recording below. The transcript contains the word "knocker", but which of the 401 feature frames belong to it? LibriSpeech gives us the sentence and leaves us to figure out the timing.

<table>
<thead><tr><th>Transcript</th><th>Audio</th></tr></thead>
<tbody>
<tr><td>there's a knocker if none of em haven't twisted it off</td><td><audio controls preload="none" src="/audio/speech0/2428-83699-0028.mp3"></audio></td></tr>
</tbody>
</table>

Audio: LibriSpeech (CC BY 4.0), utterance 2428-83699-0028, 64 kbps MP3 at the original 16 kHz, no level normalization.

This post starts a series that goes from the speech recognizers of the mid-2010s to today's speech LLMs, all in plain PyTorch on one laptop GPU. Before any model, I want to turn this recording into features and show why the missing timing is the central problem of speech recognition.

<!-- more -->

## What four seconds of speech looks like

A microphone measures air pressure. Speech recognition usually works at 16,000 samples per second, which captures frequencies up to 8 kHz (half the sampling rate). That covers what matters for understanding speech, so the 4-second recording is 64,000 numbers. I read it with `soundfile`:

```python
import soundfile as sf
import torch

wav, sr = sf.read("2428-83699-0028.flac", dtype="float32")
assert sr == 16000
wav = torch.from_numpy(wav)          # (64000,)
```

![Waveform, spectrogram, and log-mel features for one LibriSpeech utterance](/images/speech-basics/pipeline.png)

The top panel is the waveform. It tells you *when* there is sound and very little about *what* sound it is. Look at the flat stretch from about 1.1 to 1.7 seconds: the speaker pauses, and the signal drops by about 35 dB. Keep that gap in mind. It comes back when we try to line the transcript up with the audio.

## From 64,000 samples to 401 frames

The short-time Fourier transform (STFT) slices the audio into overlapping windows and measures the frequency content of each one:

- **Window:** 25 ms (400 samples), short enough that the vocal tract is roughly stationary inside it.
- **Hop:** 10 ms (160 samples), so we get 100 frames per second.
- **FFT size:** 512, giving 257 frequency bins from 0 to 8 kHz.

```python
spec = torch.stft(wav, n_fft=512, hop_length=160, win_length=400,
                  window=torch.hann_window(400), center=True,
                  return_complex=True)
power = spec.abs() ** 2      # (257, 401)
```

Why 401 frames and not 400? With `center=True`, PyTorch pads the signal so the first window is centered on sample 0, which gives `1 + 64000 // 160 = 401` frames.

The middle panel shows the log of this power. Now there is structure: horizontal stripes (harmonics of the voice's pitch), dark bands between them, and broad bright regions (formants, the resonances of the mouth that distinguish vowels). The noisy high-frequency bursts are fricatives like "s" and "f". The pause at 1.1 s is a dark column. Taking the magnitude throws away the phase, which recognition doesn't need.

## Building the log-mel features

I make two more changes. First, I pool neighboring frequency bins. We hear pitch roughly logarithmically: 100 Hz vs 200 Hz sounds like a big difference, 7,100 vs 7,200 Hz doesn't. So I replace the 257 linear bins with 80 triangular filters spaced evenly on the mel scale. Second, I take the log of each filter's energy, which squeezes a huge dynamic range into numbers a network can handle.

![80 triangular mel filters](/images/speech-basics/mel-filterbank.png)

The filters are narrow at low frequencies, where small pitch differences matter, and wide at high frequencies, where they don't:

```python
import math

def hz_to_mel(f):
    return 2595.0 * math.log10(1.0 + f / 700.0)    # HTK mel formula

def mel_to_hz(m):
    return 700.0 * (10 ** (m / 2595.0) - 1.0)

def mel_filterbank(n_mels=80, n_fft=512, sr=16000):
    mels = torch.linspace(hz_to_mel(0), hz_to_mel(sr / 2), n_mels + 2)
    hz = torch.tensor([mel_to_hz(m.item()) for m in mels])
    bins = torch.linspace(0, sr / 2, n_fft // 2 + 1)
    lo, ctr, hi = hz[:-2, None], hz[1:-1, None], hz[2:, None]
    up = (bins - lo) / (ctr - lo)          # rising edge of each triangle
    down = (hi - bins) / (hi - ctr)        # falling edge
    return torch.clamp(torch.minimum(up, down), min=0.0)   # (80, 257)

log_mel = torch.log(mel_filterbank() @ power + 1e-6)       # (80, 401)
```

I checked this against torchaudio's `MelSpectrogram` with matched settings (HTK mel scale, no filter normalization, power 2, same log and epsilon). The maximum absolute difference is 4×10⁻⁶ for the filterbank and 3×10⁻⁵ for the log-mel features, which is float32 rounding. In the lab code the window and filterbank are registered as module buffers, so the features are computed on the GPU inside the model. Later posts reuse this front end, sometimes with different settings (Part 1 uses 40 mel bins).

The bottom panel is the result: an 80 × 401 tensor. That's half as many numbers as the waveform, but organized by frequency and time, so the patterns that distinguish sounds are local and easy for a network to pick up.

## How many frames does a character get?

Now the problem. The input is 100 frames per second. The output is a sequence of characters. The two have different lengths, the relationship is monotonic (speech and text move forward together), and the dataset gives no timestamps.

To see how big the gap is, I computed one ratio per utterance over the 1,089 utterances of Mini LibriSpeech dev-clean (2.0 hours of read English): feature frames divided by transcript characters, where characters include spaces and apostrophes and frames include any silence.

```python
ratios = []
for path, text in transcripts().values():        # raw LibriSpeech transcript
    n_samples = sf.info(path).frames
    frames = 1 + n_samples // 160                # 10 ms hop, center=True
    ratios.append(frames / len(text))
np.median(ratios), np.percentile(ratios, [5, 95])
```

![Distribution of feature frames per transcript character](/images/speech-basics/frames-per-char.png)

The median ratio is 7.0 frames per character, and 90% of utterances fall between 5.5 and 10.6, with a long tail above that. Two caveats. This is an utterance-level ratio that includes pauses, so it says nothing about where any individual character begins or ends. And it comes from a small corpus of read English, so conversational speech or another language would look different.

## Why seven frames per character doesn't work

The obvious shortcut is to cut the audio into equal chunks and give one to each character. Try it on the opening recording. The transcript has 54 characters and the features have 401 frames, so each character gets about 7.4 frames.

It fails right away. The first 0.3 seconds are silence, but the uniform split has already handed them to "T-H-E-R". Then the pause from 1.1 to 1.7 seconds, about 60 frames of near-silence, gets assigned to the letters "ER IF NO". Meanwhile a long "sss" needs many frames and a "t" only a few. Any fixed ratio is wrong almost everywhere, and hand-labeling the boundaries is slow and ambiguous: where exactly does an "r" end and a vowel begin?

Older systems used hidden Markov models and a separately trained alignment. CTC, the subject of Part 2, takes a different route: it sums over every possible alignment inside the loss, so the model can be trained from transcripts alone. Attention and transducers (Parts 5 and 6) are two other answers.

## How we'll score a recognizer

ASR is scored with **word error rate**: align the reference with the hypothesis, count the word substitutions ($S$), deletions ($D$), and insertions ($I$) needed to turn the reference into the hypothesis, and divide by the number of reference words $N$:

<div>
$$\text{WER} = \frac{S + D + I}{N}$$
</div>

WER can exceed 100%, since insertions are unbounded. It also depends heavily on **text normalization**. Here is a constructed example: a perfect transcription, formatted the way a modern model would write it, against a LibriSpeech-style reference.

| | Text | WER |
|---|---|---|
| Reference | `MISTER QUILTER IS THE APOSTLE OF THE MIDDLE CLASSES AND WE ARE GLAD TO WELCOME HIS GOSPEL` | |
| Hypothesis | `Mr. Quilter is the apostle of the middle classes, and we're glad to welcome his gospel.` | **100%** (raw) |
| Both normalized | lowercase, expand "we're", strip punctuation, expand "mr" | **0%** |
| One real error ("a possible" for "apostle") | | **11.8%** (1 substitution + 1 insertion) |

The raw score is 100% because every word differs in case or punctuation, and "we're" against "we are" costs a substitution plus a deletion. After normalization the transcript is perfect. With one real recognition error, "apostle" becomes "a possible": one substitution and one inserted word, 2 edits out of 17 reference words.

Order matters too. If you strip punctuation before expanding contractions, "we're" becomes "were", which is a different word. Whisper ships its own English normalizer for exactly this reason. This series uses `jiwer` with one fixed normalization, written down in each post, and applies it to every model.

## Next up: recognizing one word

We can turn a recording into features in a few lines of PyTorch. We still don't know what label to give any individual frame.

In [Part 1](/2025/11/20/speech-1-keyword-spotting/), I sidestep that problem by training a small CNN to recognize one word in a fixed 1-second window. It works well on isolated clips. Then I leave it listening to a continuous stream and count how often it fires by mistake.

## The series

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

## References

1. Panayotov, V., et al. "LibriSpeech: An ASR corpus based on public domain audio books." ICASSP 2015. (Mini LibriSpeech is the small subset at [OpenSLR 31](https://www.openslr.org/31/).)
2. Stevens, S. S., Volkmann, J., and Newman, E. B. "A Scale for the Measurement of the Psychological Magnitude Pitch." JASA 1937. (The mel scale.)
3. Radford, A., et al. "Robust Speech Recognition via Large-Scale Weak Supervision." 2022. [arXiv:2212.04356](https://arxiv.org/abs/2212.04356) (Whisper, and its text normalizer.)
4. [jiwer](https://github.com/jitsi/jiwer): WER computation and text transforms.
