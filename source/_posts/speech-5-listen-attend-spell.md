---
title: "Speech Models, Part 5: Listen, Attend and Spell"
date: 2026-02-01 10:00:00
mathjax: true
toc: true
tags:
  - machine-learning
  - speech
  - asr
  - ctc
  - language-model
categories:
  - Machine Learning
---

I gave my new speech recognizer a recording of someone saying "hello bertie any good in your mind". It wrote "and the stranger was a man of the stranger and the stranger was a man…" and kept going until it hit the length limit. Every one of the 100 test recordings I checked got the same opening phrase.

<audio controls preload="none" src="/audio/speech5/1089-134686-0003-hello-bertie.mp3"></audio>

Audio: LibriSpeech (CC BY 4.0), utterance 1089-134686-0003.

During training, this model was getting up to two thirds of its next-character predictions right. This post is about how that's possible, and what fixed it.

<!-- more -->

## How LAS learns to listen

In [Part 4](/2026/01/11/speech-4-beam-search-language-model/), adding a 4-gram language model barely changed my CTC model's results until I added a lexicon. Part of the reason is built into CTC: given the audio, each 20 ms output frame is predicted independently of the letters already written.

Listen, Attend and Spell (LAS; Chan et al., 2016) drops that assumption and factors the transcript $y$ one character at a time:

<div>
$$P(y \mid x) = \prod_{i=1}^{L} P(y_i \mid y_{<i}, x)$$
</div>

The **listener** encodes the audio $x$ into vectors $h_1, \dots, h_T$. The **speller** is a recurrent decoder that reads the previous character and its own state. **Attention** tells the speller which frames to read: at each step it scores every encoder frame, takes a softmax to get weights $\alpha_{i,t}$, and reads the weighted average $c_i = \sum_t \alpha_{i,t} h_t$.

Nothing in this setup says the attention must move forward through the audio, or move at all. The model has to discover alignment from the next-character loss alone. I used **location-aware attention** (Chorowski et al., 2015), which also sees where it looked on the previous step through a small convolution over the previous weights. That lets it learn "move a little to the right of where I was", which is most of what speech alignment needs.

Training is teacher-forced: at step $i$ the speller is fed the *true* previous character, not its own guess.

## Two runs, one change

I reused Part 3's data pipeline (the same 100.3 hours, SpecAugment, SortaGrad, length-bucketed batches). The listener is the [Part 3](/2025/12/28/speech-3-deepspeech2-librispeech/) encoder (two convolutions, 5 × BiLSTM-512) with one extra stride in time, so it outputs one frame per 40 ms. The speller is a 1-layer LSTM-512 with 256-dimensional location-aware attention. It predicts 31 classes: Part 3's 29 symbols plus &lt;sos&gt; and &lt;eos&gt;, with the blank (used as padding) and &lt;sos&gt; masked out at decoding time. In total that's **34.2 million parameters**, against 30.2 million for Part 3's model.

An LAS epoch took about 11 minutes, against about 6 for Part 3. To keep the training time close to Part 3's 2.9 hours, I trained for 16 epochs instead of 30. The LAS + CTC run described below took 3.0 hours. The plain LAS run's log says 9.75 hours, but that includes a stall of about 6.7 hours when I paused the process to free the GPU for another job. Leaving out that stall, it trained for about 3.05 hours, a figure that comes from the step times in the log.

The two runs are identical except for the loss. The second adds a CTC loss on the listener output (Kim et al., 2017):

<div>
$$\mathcal{L} = \lambda \mathcal{L}_{\text{CTC}} + (1 - \lambda) \mathcal{L}_{\text{attention}}, \qquad \lambda = 0.3$$
</div>

The CTC head is only used for training and is thrown away at inference. All results below decode with the speller alone. Beam search keeps 8 hypotheses and ranks finished ones by log-probability divided by length. &lt;eos&gt; may end a beam only if $\log p(\text{eos}) \ge 1.5 \max_{c \neq \text{eos}} \log p(c)$, which means &lt;eos&gt; has to be nearly as likely as the best character. Both greedy and beam decoding stop at about one character per encoder frame (25 characters per second of audio) if no &lt;eos&gt; comes first. Each configuration was trained once, with one seed.

## 180% word error rate

![Left: teacher-forced next-character accuracy on training batches. Both runs rise together to about 0.6 by step 2,000. Plain LAS then stays between 0.60 and 0.67 for the rest of training. LAS + CTC jumps after step 6,500 and ends near 0.95. Right: greedy dev-clean WER per epoch. Plain LAS stays between 131% and 196%. LAS + CTC is above 100% for six epochs, then falls to 19.4%. Part 3's model is shown for its first 16 epochs, ending at 16.2%](/images/las/training.png)

For the first 6,500 steps the two runs look the same: about 0.6 teacher-forced accuracy and dev WER above 100%. Then the CTC run's accuracy climbs, and its dev WER drops below 100% at epoch 7 (81.4%) and keeps falling to 19.4%. Plain LAS stays between 0.60 and 0.67 accuracy, and its dev WER never goes below 130%.

On test-clean, plain LAS gets **180.7% WER** with greedy decoding. WER can go above 100% because insertions count as errors: the test-clean references have 52,576 words, and the greedy output inserts 50,696 more. Beam search changes the loop to "there was nothing that there was nothing that…" and gets 162.5%, but no beam on any test utterance ever finished with &lt;eos&gt;. Here is a full output, which stops only at the length limit:

```
REF  a cold lucid indifference reigned in his soul
HYP  and the stranger was a man of the stranger and the stranger was a man of the stranger and the stranger was
```

## Where was the model looking?

I plotted the attention weights for a 10-second recording:

![Attention weights for a 10.0 s test-clean utterance, re-decoded on the CPU. Left, plain LAS: every one of 251 output steps attends to the first few encoder frames, a vertical stripe at the left edge. Right, LAS + CTC: a clean diagonal from the bottom left to the top right](/images/las/attention.png)

Plain LAS (left) looks at the same few frames at the start of the audio for every character it writes. LAS + CTC (right) moves through the audio from left to right.

To check that this isn't one bad utterance, I re-decoded the first 100 test-clean utterances with both checkpoints on the CPU (fp32, so a few outputs differ slightly from the GPU evaluation) and took, for each output character, the encoder frame with the highest attention weight:

| First 100 test-clean utterances | LAS | LAS + CTC |
|---|---|---|
| Output steps whose peak attention is in the first 10 frames (0.4 s) | **100%** | 1.3% |
| Furthest peak, as a share of the utterance (median) | **1.0%** | 95.9% |
| Outputs starting "and the stranger was a man of the stranger" | **100** | 0 |

The peak attention of plain LAS never moved past 4.3% of any of the 100 utterances. Its behavior looks like a character language model running on its own output, with the audio having no visible effect on the opening text.

## Why CTC helped

My best guess is that teacher forcing gave the decoder a shortcut. English text is quite predictable from its own past: "the strang" is almost always followed by "e". So the speller can lower the loss a long way without the audio. A next-character accuracy around 0.6 is plausible for a model that has learned only that, although I didn't train a text-only model to check.

Learning to use the audio is harder, because the encoder and the attention have to improve together. Attention can only find the right frame if the frames carry useful, distinct features, and the listener's gradient arrives mostly through what the attention reads. If the speller has already settled into predicting from text, both signals are weak, and the model can stay there. Plain LAS stayed there for all 16 epochs; one seed can't tell us whether it would have escaped later.

CTC gives the encoder a training signal even when attention is stuck. To minimize it, the listener's outputs have to spell the transcript in order across the frames, which pushes every frame to carry information about the characters near it. Those are the features a content-based attention needs. Kim et al. proposed joint CTC-attention training for this reason.

One detail in my logs doesn't fit a simple "CTC first, attention second" story. The CTC loss also stalled, between 1.1 and 2.3 from step 1,000 to 7,000, and then fell to about 0.5 over the same steps where the teacher-forced accuracy rose. The two improved together, and I can't tell from these logs which one led.

## What the working model sounds like

The same three test-clean utterances, with the outputs of both runs (plain LAS cut after a few words):

<table>
<thead><tr><th>Reference</th><th>LAS, greedy</th><th>LAS + CTC, greedy</th><th>LAS + CTC, beam 8</th><th>Audio</th></tr></thead>
<tbody>
<tr><td>stuff it into you his belly counselled him</td><td>and the stranger was a man of the stranger …</td><td>stuff it into you his belly counts old him</td><td>stuff it into you his belly counselled him</td><td><audio controls preload="none" src="/audio/speech5/1089-134686-0001-counselled.mp3"></audio></td></tr>
<tr><td>hello bertie any good in your mind</td><td>and the stranger was a man of the stranger …</td><td>hello barty and he good in your mind</td><td>hellow barty and he good in your mind</td><td><audio controls preload="none" src="/audio/speech5/1089-134686-0003-hello-bertie.mp3"></audio></td></tr>
<tr><td>a cold lucid indifference reigned in his soul</td><td>and the stranger was a man of the stranger …</td><td>a cold lucid indifference arranged in his soul</td><td>a cold lucid indifference arranged in his soul</td><td><audio controls preload="none" src="/audio/speech5/1089-134686-0007-reigned.mp3"></audio></td></tr>
</tbody>
</table>

Audio: LibriSpeech (CC BY 4.0), utterances 1089-134686-0001, 1089-134686-0003 and 1089-134686-0007.

Where Part 3's CTC model wrote the non-word "areigned", LAS + CTC writes "arranged", a real word that's still wrong. Beam search gets "counselled" exactly right, where Part 3's model wrote "counseled", and makes "hello" worse. Three examples can't show whether LAS writes fewer non-words overall, and I didn't count them.

The loops are gone: only 6 of 2,620 test-clean outputs are more than 1.5× too long with greedy decoding, and 1 with beam search. Beam search helps a lot more here than it did for CTC. On test-clean, 8 beams take 2.9 points off (19.76% → 16.87%), and 4.3 points off test-other. For comparison, Part 4's beam was worth about 0.2 points for the CTC model on dev-clean. The usual explanation is that an attention decoder conditions on its own output, so one early mistake changes everything after it, and a beam gives it a chance to recover. I didn't trace which errors it recovered.

| Model | Training | test-clean WER | test-other WER |
|---|---|---|---|
| DS2 + CTC, greedy (Part 3) | 30 epochs, 2.9 h | **13.77%** | **37.59%** |
| DS2 + CTC, 4-gram + lexicon (Part 4) | same model | 11.67% | 35.08% |
| LAS + CTC 0.3, greedy | 16 epochs, 3.0 h | 19.76% | 45.17% |
| LAS + CTC 0.3, beam 8 | same model | 16.87% | 40.86% |
| LAS, beam 8 | 16 epochs, about 3.05 h of training | 162.54% | 161.75% |

With about the same training time, LAS + CTC is worse than the CTC model on both test sets. Even with an 8-wide beam it is 3.1 points behind the CTC model's *greedy* result on test-clean, and after the same 16 epochs it was at 19.4% dev WER against Part 3's 16.2%. The runs differ in encoder stride and schedule, LAS + CTC was still improving at the end, and I tuned nothing for LAS, so I can't isolate the cause of the gap.

## Can we build alignment into the model?

The next time I train an attention-based recognizer, I'll plot its attention weights before I spend another evening on the decoder. A model getting 60 to 67% of its next characters right can still be staring at the first 400 milliseconds of every recording.

Adding CTC got the attention moving, but my old CTC model still transcribed speech more accurately. That leaves a question for [Part 6: RNN-Transducer](/2026/02/28/speech-6-rnn-transducer/). Can we keep a decoder that remembers what it has written, and build forward-only alignment into the model itself?

## References

1. Chan, W., Jaitly, N., Le, Q., and Vinyals, O. "Listen, Attend and Spell: A Neural Network for Large Vocabulary Conversational Speech Recognition." ICASSP 2016. [arXiv:1508.01211](https://arxiv.org/abs/1508.01211)
2. Chorowski, J., Bahdanau, D., Serdyuk, D., Cho, K., and Bengio, Y. "Attention-Based Models for Speech Recognition." NeurIPS 2015. [arXiv:1506.07503](https://arxiv.org/abs/1506.07503)
3. Kim, S., Hori, T., and Watanabe, S. "Joint CTC-Attention Based End-to-End Speech Recognition Using Multi-Task Learning." ICASSP 2017. [arXiv:1609.06773](https://arxiv.org/abs/1609.06773)
4. Bahdanau, D., Cho, K., and Bengio, Y. "Neural Machine Translation by Jointly Learning to Align and Translate." ICLR 2015. [arXiv:1409.0473](https://arxiv.org/abs/1409.0473)
5. Panayotov, V., Chen, G., Povey, D., and Khudanpur, S. "LibriSpeech: An ASR corpus based on public domain audio books." ICASSP 2015. [OpenSLR 12](https://www.openslr.org/12)
6. Graves, A., Fernández, S., Gomez, F., and Schmidhuber, J. "Connectionist Temporal Classification." ICML 2006.
