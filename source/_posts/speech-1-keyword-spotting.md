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

"Hey Siri", "Alexa", "OK Google": before any assistant recognizes a sentence, a tiny model has to notice that someone said the wake word. It runs on every second of audio, all day, often on a low-power chip. That makes keyword spotting the best first speech model to build. The task is a fixed-size classification problem, so there's no alignment to solve yet, but it forces you to care about what real deployments care about: model size, latency, noise, and false alarms.

This post trains a keyword spotter on Speech Commands with a 25k-parameter CNN. Then it tests the model the way it would be used, on a continuous stream of audio, and that's where most of the lessons are.

<!-- more -->

This is Part 1 of the speech series. [Part 0](/2025/11/08/speech-0-audio-features-alignment/) built the log-mel front end used here.

## The data: Speech Commands v2

Google's Speech Commands v2 (Warden, 2018) has 105,829 one-second clips of 35 words spoken by 2,618 people:
- Command words: "yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go".
- Digits: "zero" to "nine".
- Fillers: "bed", "bird", "cat", "dog", "happy", "house", "marvin", "sheila", "tree", "wow", "backward", "forward", "follow", "learn", "visual".

It comes with fixed validation and test lists split by speaker, so no voice appears in both training and test.

I added a 36th class, **silence**, built from the dataset's background-noise recordings. An always-on model must be able to say "nothing here". I also split the noise by *type*:
- **Training silence:** dishes, a cat, an exercise bike, and white noise.
- **Test silence:** a running tap and pink noise, never seen in training.

That split turned out to matter.

| Split | Clips |
|---|---|
| Train | 84,843 words + 4,000 silence |
| Validation | 9,981 + 400 |
| Test | 11,005 + 400 |

## The model: a depthwise-separable CNN

Keyword-spotting models treat the log-mel features (40 bins × 101 frames per second) as a small image. The workhorse design for tiny devices is the **depthwise-separable CNN** from "Hello Edge" (Zhang et al., 2017). It splits each 3×3 convolution into:
- a per-channel spatial filter (depthwise), and
- a 1×1 channel mixer (pointwise).

That costs about 9× fewer multiplications than a regular convolution.

```python
class DSCNN(nn.Module):
    def __init__(self, n_classes, width=64, n_blocks=4, n_mels=40):
        super().__init__()
        self.front = LogMel(n_mels=n_mels)               # from Part 0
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

The model takes raw audio and computes features on the GPU itself, so augmentation can happen on the waveform.

I trained two sizes:
- **Small:** 64 channels, 4 blocks, 24,740 parameters.
- **Medium:** 172 channels, 5 blocks, 172,552 parameters.

**Training recipe:** 40 epochs, AdamW with a one-cycle schedule, label smoothing 0.1, and three augmentations:
- a random time shift of up to ±100 ms;
- background noise mixed in 80% of the time, at up to 10% volume;
- SpecAugment-style masking (two frequency bands and two time spans zeroed per example).

The noise augmentation matters most: the clean recordings are nothing like a kitchen.

## Results on the test set

| Model | Parameters | Test accuracy | Silence accuracy | CPU latency (1 thread) | Training time (RTX 3080) |
|---|---|---|---|---|---|
| Small | 25k | 94.2% | **84.2%** | **1.6 ms** | 13 min |
| Medium | 173k | **95.5%** | 55.0% | 6.8 ms | 43 min |

Latency is for one 1-second window at batch size 1 on a single CPU thread, which is roughly what an embedded deployment would see.

![Validation accuracy per epoch](/images/kws/training.png)

Both reach good accuracy quickly. Published small models report around 96–98% on the 35-word task (for example BC-ResNet, Kim et al., 2021), with their own setups and no silence class, so these numbers are in the expected range. The small model is 7× smaller and 4× faster, for 1.3 points less accuracy.

The errors are what you'd expect from a model that hears, rather than reads:

| Most common mistakes (small model) | Count |
|---|---|
| silence → "two" | 30 |
| "tree" → "three" | 25 |
| "forward" → "four" | 17 |
| "go" → "no" | 15 |
| "forward" → "follow" | 12 |

"Tree" vs "three" and "forward" vs "four" are near-homophones. Many people pronounce "three" with almost no "h". These pairs are why real wake words are chosen to be long and phonetically distinctive. "Alexa" has three syllables and unusual sounds. "Go" would be a terrible wake word.

Here is one test-set speaker saying all four words. Each clip is the original 1-second, 16 kHz recording, saved as 64 kbps MP3 with no level normalization.

<table>
<thead><tr><th>Word</th><th>Audio</th><th>Word</th><th>Audio</th></tr></thead>
<tbody>
<tr><td>tree</td><td><audio controls preload="none" src="/audio/speech1/tree-1acc97de_nohash_0.mp3"></audio></td><td>three</td><td><audio controls preload="none" src="/audio/speech1/three-1acc97de_nohash_0.mp3"></audio></td></tr>
<tr><td>forward</td><td><audio controls preload="none" src="/audio/speech1/forward-1acc97de_nohash_0.mp3"></audio></td><td>four</td><td><audio controls preload="none" src="/audio/speech1/four-1acc97de_nohash_0.mp3"></audio></td></tr>
</tbody>
</table>

Audio: Speech Commands v2 (CC BY 4.0, Warden, 2018), speaker 1acc97de, clips tree/, three/, forward/ and four/1acc97de_nohash_0.wav.

![Per-word test accuracy for the medium model](/images/kws/per-class.png)

## The surprise: the bigger model is worse at silence

The medium model is more accurate on words but **much worse on silence**: 55% vs 84%. Its most common error is labeling the unseen noise as "eight" (84 of the 400 silence clips).

This is the held-out noise split at work. The test silence uses noise types the model never heard during training. The bigger model fit the four training noises more closely and generalized worse to new ones. The aggregate accuracy hides this completely: 400 silence clips out of 11,405 barely move the average.

In a product this would be a serious bug. A tap or a fan running continuously in someone's kitchen would trigger the device again and again. The fix is more varied noise data, not a bigger model, and it's a good reminder to evaluate on conditions your training data doesn't cover.

## Testing it like a real device: an always-on stream

Classification accuracy on pre-cut 1-second clips is not how a keyword spotter is used. A real one sees a continuous stream and has to decide, every few milliseconds, whether a keyword just happened.

So I built a 30-minute test stream:
- 600 test words, placed at random gaps of 1–3 seconds;
- the held-out background noise (running tap and pink noise) underneath the whole stream.

The detector:
1. slides a 1-second window every 100 ms;
2. averages the model's probabilities over 3 consecutive windows;
3. fires when a keyword's averaged probability crosses a threshold;
4. then ignores the next second, so it doesn't fire twice on one word.

A detection is a **hit** if it names the right word while that word is playing. Anything else is a **false alarm**.

![Recall vs false alarms per hour for both models](/images/kws/stream-tradeoff.png)

| Threshold | Small: recall | Small: false alarms/hour | Medium: recall | Medium: false alarms/hour |
|---|---|---|---|---|
| 0.5 | 86.3% | 46.5 | 92.0% | 54.6 |
| 0.6 | 79.7% | 28.3 | 91.0% | 26.3 |
| 0.7 | 75.0% | 14.2 | 86.2% | 8.1 |
| 0.8 | 63.8% | 6.1 | 76.3% | 4.0 |
| 0.9 | 48.7% | 2.0 | 53.5% | 2.0 |
| 0.95 | 30.5% | 0.0 | 27.2% | 0.0 |

Even the better model would be unusable as a wake-word detector at these settings. Consumer devices target well under one false alarm per *day* (or per several days) while catching around 95% of real wake words. Here, 8 false alarms per hour still misses one keyword in seven.

Several things separate this toy from a product:

- **One target word, not 35.** A wake-word model only has to separate one word from everything else, which is a much easier boundary than 35 similar words.
- **Far more negative data.** Products train on thousands of hours of non-wake-word speech, TV, music and household noise, because false alarms come from the long tail.
- **Calibrated thresholds.** Thresholds are tuned on hours of realistic negative audio, not on clean test clips.
- **A second stage.** Many systems confirm a detection with a bigger model, on the device or in the cloud, before waking up.

The stream test also changes which model looks better. On clean clips the medium model was ahead by 1.3 points. On the stream, at the same false-alarm rate of about 4–6 per hour, it catches 76% of keywords vs 64%. At very strict thresholds (0.9 and above) the two are equal. The right comparison is the whole curve at the false-alarm rate you can tolerate, not one accuracy number.

## Takeaways

- A 25k-parameter depthwise-separable CNN reaches 94% on 35 words plus silence in 13 minutes of training, and runs in 1.6 ms on one CPU thread.
- Near-homophones ("tree"/"three", "forward"/"four") dominate the errors. Wake words are long and distinctive for a reason.
- Hold out noise *types*, not just noise clips. The bigger model looked better on average and was much worse on unseen noise.
- Evaluate on a stream and report recall at a fixed false-alarm rate. Clip accuracy doesn't tell you whether a device will wake up at the wrong moment.

**Next:** [Part 2](/2025/12/09/speech-2-ctc-from-first-principles/) moves from fixed windows to sequences. The model has to output a *spelling*, and the alignment problem from Part 0 comes back.

## References

1. Warden, P. "Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition." 2018. [arXiv:1804.03209](https://arxiv.org/abs/1804.03209)
2. Zhang, Y., et al. "Hello Edge: Keyword Spotting on Microcontrollers." 2017. [arXiv:1711.07128](https://arxiv.org/abs/1711.07128)
3. Kim, B., et al. "Broadcasted Residual Learning for Efficient Keyword Spotting." Interspeech 2021. [arXiv:2106.04140](https://arxiv.org/abs/2106.04140)
4. Park, D. S., et al. "SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition." Interspeech 2019. [arXiv:1904.08779](https://arxiv.org/abs/1904.08779)
5. Howard, A. G., et al. "MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications." 2017. [arXiv:1704.04861](https://arxiv.org/abs/1704.04861) (Depthwise-separable convolutions.)
