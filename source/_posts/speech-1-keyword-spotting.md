---
title: "Speech Models, Part 1: Keyword Spotting from Scratch"
date: 2025-11-20 10:00:00
mathjax: true
toc: true
tags:
  - machine-learning
  - speech
  - keyword-spotting
  - pytorch
categories:
  - Machine Learning
---

My bigger keyword spotter got 95.5% accuracy on the Speech Commands test set. When I played it half an hour of words over running water and pink noise, it fired by mistake about 8 times an hour at a threshold where it still missed one word in seven. This post builds a small keyword spotter from scratch and then asks what it takes to get from a good classifier to a detector you would leave running.

Keyword spotting is a good first model for this series because it skips the alignment problem from [Part 0](/2025/11/08/speech-0-audio-features-alignment/): every input is a fixed 1-second window and the output is one label.

<!-- more -->

## What counts as silence?

Google's Speech Commands v2 (Warden, 2018) has 105,829 one-second clips of 35 words spoken by 2,618 people: ten commands ("yes", "no", "up", "stop", ...), the digits "zero" to "nine", and fillers like "bed", "marvin" and "tree". It comes with fixed validation and test lists split by speaker, so no voice appears in both training and test.

An always-on model must be able to say "nothing here", so I added a 36th class, **silence**, built from the dataset's background-noise recordings. I split the noise by *type*. Training silence and training augmentation use dishes, a cat, an exercise bike and white noise. A running tap and pink noise are held out completely: they appear only in the test silence clips and in the streaming test later. The test set ends up with 11,005 word clips and 400 silence clips.

## A keyword spotter in 25,000 parameters

The model treats log-mel features (40 bins × 101 frames for one second, from the Part 0 front end with fewer mel bins) as a small image. To keep it small I used a **depthwise-separable CNN**, the design from "Hello Edge" (Zhang et al., 2017). Each 3×3 convolution is split into a per-channel spatial filter (depthwise) and a 1×1 channel mixer (pointwise). For 64 channels that replaces $9 \times 64$ multiplications per output with $9 + 64$, about 8× fewer for those layers.

```python
class DSCNN(nn.Module):
    def __init__(self, n_classes, width=64, n_blocks=4, n_mels=40):
        super().__init__()
        self.front = LogMel(n_mels=n_mels)  # STFT + mel filterbank + log, as module buffers
        self.stem = nn.Sequential(nn.Conv2d(1, width, (10, 4), stride=2, padding=(5, 1), bias=False),
                                  nn.BatchNorm2d(width), nn.ReLU())
        blocks = []
        for _ in range(n_blocks):
            blocks += [nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False),  # depthwise
                       nn.BatchNorm2d(width), nn.ReLU(),
                       nn.Conv2d(width, width, 1, bias=False),                          # pointwise
                       nn.BatchNorm2d(width), nn.ReLU()]
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Linear(width, n_classes)

    def forward(self, wav):
        x = self.front(wav)                                # (B, 40, 101)
        x = (x - x.mean((1, 2), keepdim=True)) / (x.std((1, 2), keepdim=True) + 1e-5)
        x = self.blocks(self.stem(x.unsqueeze(1)))
        return self.head(x.mean(dim=(2, 3)))               # global average pool
```

`LogMel` wraps the Part 0 code: the Hann window and filterbank are registered buffers, so the model takes raw audio and computes features on the GPU. That lets augmentation happen on the waveform.

I trained two sizes: **small** (64 channels, 4 blocks, 24,740 parameters) and **medium** (172 channels, 5 blocks, 172,552 parameters). Both get 40 epochs of AdamW with a one-cycle schedule and label smoothing 0.1. Augmentation is a random time shift of up to ±100 ms, training background noise mixed in 80% of the time at up to 10% volume, and SpecAugment-style masking (two frequency bands and two time spans zeroed per example).

## The bigger model gets silence wrong

| Model | Parameters | Test accuracy | Silence accuracy | CPU latency (1 thread) | Training time (RTX 3080) |
|---|---|---|---|---|---|
| Small | 25k | 94.2% | **84.2%** | **1.6 ms** | 13 min |
| Medium | 173k | **95.5%** | 55.0% | 6.8 ms | 43 min |

Latency is one 1-second window at batch size 1 on a single thread of the laptop's Core i7-11800H, feature extraction included. The small model is 7× smaller and 4× faster, for 1.3 points less overall accuracy. On the 11,005 word clips alone the gap is wider: 94.5% against 96.9%.

The medium model is much worse on silence: 55% against 84%. Its most common error is calling the unseen noise "eight" (84 of the 400 silence clips). Both models were tested on noise types they never heard in training, and the bigger one handles them worse. One possible explanation is that it fit the four training noises more closely, though I didn't test that directly. The overall accuracy hides all of this, because 400 silence clips out of 11,405 barely move the average.

The small model's word errors are easier to hear than to read. It confused "tree" with "three" 25 times and "forward" with "four" 17 times. Its single most common mistake was silence → "two" (30 clips). Here is one test-set speaker saying all four words:

<table>
<thead><tr><th>Word</th><th>Audio</th><th>Word</th><th>Audio</th></tr></thead>
<tbody>
<tr><td>tree</td><td><audio controls preload="none" src="/audio/speech1/tree-1acc97de_nohash_0.mp3"></audio></td><td>three</td><td><audio controls preload="none" src="/audio/speech1/three-1acc97de_nohash_0.mp3"></audio></td></tr>
<tr><td>forward</td><td><audio controls preload="none" src="/audio/speech1/forward-1acc97de_nohash_0.mp3"></audio></td><td>four</td><td><audio controls preload="none" src="/audio/speech1/four-1acc97de_nohash_0.mp3"></audio></td></tr>
</tbody>
</table>

Audio: Speech Commands v2 (CC BY 4.0, Warden, 2018), speaker 1acc97de, clips tree/, three/, forward/ and four/1acc97de_nohash_0.wav.

## Turning predictions into detections

Pre-cut 1-second clips are not how a keyword spotter is used. A real one sees a continuous stream and has to decide, many times a second, whether a keyword just happened.

So I built a test stream of 29.7 minutes: 600 test words at random gaps of 1 to 3 seconds, with the held-out tap and pink noise mixed underneath the whole thing. The detector slides a 1-second window every 100 ms, averages the probabilities over 3 consecutive windows, and fires when any keyword (silence excluded) crosses a threshold. After firing it ignores the next second, so one word can't fire twice:

```python
probs = softmax(model(windows))                    # one row per 100 ms hop
smooth = avg_pool1d(probs.T, 3, stride=1, padding=1).T
last = -inf
for k, start in enumerate(window_starts):
    p, word = smooth[k, 1:].max(0)                 # column 0 is silence
    if p < threshold or start - last < 1.0:        # seconds
        continue
    last = start
    centre = start + 0.5
    if any(w == word and a - 0.5 <= centre <= b + 0.5 for a, b, w in spoken):
        hits.add(...)                              # first matching word counts once
    else:
        false_alarms += 1
```

A detection is a **hit** if the window's center falls within half a second of a word being played and the label matches. Everything else is a **false alarm**.

## How many false alarms can you live with?

![Recall vs false alarms per hour for both models](/images/kws/stream-tradeoff.png)

| Threshold | Small: recall | Small: false alarms/hour | Medium: recall | Medium: false alarms/hour |
|---|---|---|---|---|
| 0.5 | 86.3% | 46.5 | 92.0% | 54.6 |
| 0.6 | 79.7% | 28.3 | 91.0% | 26.3 |
| 0.7 | 75.0% | 14.2 | 86.2% | 8.1 |
| 0.8 | 63.8% | 6.1 | 76.3% | 4.0 |
| 0.9 | 48.7% | 2.0 | 53.5% | 2.0 |
| 0.95 | 30.5% | 0 observed | 27.2% | 0 observed |

The stream changes which model looks better. At threshold 0.8 the medium model catches 12.5 points more keywords (76.3% against 63.8%) with fewer false alarms (2 events against 3 in the half hour). At 0.9 both produce one false alarm and the medium model still has the higher recall. Only at 0.95 does the small model come out slightly ahead. If you pick a false-alarm budget and compare recall, the medium model wins over most of the curve.

So how can the model that is worse at classifying silence be better on the stream? The two tests ask different questions. The silence clips play the held-out noise at a random volume up to full scale, and the model has to pick silence over 35 words. In the stream the noise sits at a fixed, much lower level (0.05 of full scale) under the words, the silence class is excluded, and a false alarm needs one keyword's probability, averaged over three overlapping windows, to cross the threshold. A wrong top-1 label on a loud noise clip doesn't have to turn into a detection.

The raw counts are small, which matters most at the strict end. Zero observed false alarms in 0.49 hours does not mean a zero rate: the one-sided 95% Poisson upper bound is still about 6 per hour.

## What this test can't tell us

The stream is synthetic. It has no conversation, TV or music, and only two held-out noise recordings, so it says little about a real kitchen. And a 35-word classifier solves a harder task than a product wake-word detector, which only has to separate one long, distinctive word from everything else and is trained on far more negative audio. Even so, at 8 false alarms an hour neither model is close to something I'd leave running at home.

## From recognizing words to spelling them

So far the model has had an easy way out: every window comes with a fixed list of 35 possible answers. What happens if I ask it to spell what it heard instead, without telling it when each letter starts or ends?

In [Part 2: CTC from First Principles](/2025/12/09/speech-2-ctc-from-first-principles/), I implement the loss that makes that possible, and the alignment problem from Part 0 comes back.

## References

1. Warden, P. "Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition." 2018. [arXiv:1804.03209](https://arxiv.org/abs/1804.03209)
2. Zhang, Y., et al. "Hello Edge: Keyword Spotting on Microcontrollers." 2017. [arXiv:1711.07128](https://arxiv.org/abs/1711.07128)
3. Kim, B., et al. "Broadcasted Residual Learning for Efficient Keyword Spotting." Interspeech 2021. [arXiv:2106.04140](https://arxiv.org/abs/2106.04140)
4. Park, D. S., et al. "SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition." Interspeech 2019. [arXiv:1904.08779](https://arxiv.org/abs/1904.08779)
5. Howard, A. G., et al. "MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications." 2017. [arXiv:1704.04861](https://arxiv.org/abs/1704.04861) (Depthwise-separable convolutions.)
