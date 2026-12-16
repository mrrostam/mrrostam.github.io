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

[Part 4](/2026/01/11/speech-4-beam-search-language-model/) found that a language model can't fix a CTC model's spelling unless a lexicon forces it to. The reason is built into CTC: each 20 ms output frame is predicted independently of the letters already written, so the model has no idea which words it is spelling.

This post replaces CTC with an attention-based encoder-decoder, Listen, Attend and Spell (LAS; Chan et al., 2016). The decoder writes one character at a time and sees every character it has written so far, so it can learn spelling from the transcripts. I trained it twice on the same 100 hours as Part 3:

1. **Plain LAS** never learned to line up text with audio. In every utterance I checked, its attention stayed on the first 0.4 seconds, and its decoder wrote the same made-up opening phrase on a loop whatever the input: **180.7% WER** on test-clean.
2. **LAS with an auxiliary CTC loss** (weight 0.3) trained fine: **19.8% WER** greedy and **16.9%** with beam search on test-clean.

Neither beats the Part 3 CTC model, which got 13.8% with greedy decoding in about the same training time.

<!-- more -->

## From CTC to attention

CTC (Part 2) outputs one symbol per frame and sums over every way of placing the characters on the frames. The alignment is part of the loss: the characters have to come out in order, one frame at a time. The price is an independence assumption. Given the audio, each frame's symbol is predicted without looking at the others.

LAS drops that assumption and factors the transcript $y$ one character at a time:

<div>
$$P(y \mid x) = \prod_{i=1}^{L} P(y_i \mid y_{<i}, x)$$
</div>

Three parts compute this:

- The **listener** encodes the audio $x$ into a sequence of vectors $h_1, \dots, h_T$.
- The **speller** is a recurrent decoder. At step $i$ it reads the previous character $y_{i-1}$ and its own state $s_i$.
- **Attention** connects the two. At each step the speller scores every encoder frame, takes a softmax over the scores to get weights $\alpha_{i,t}$, and reads the weighted average of the frames as a context vector $c_i = \sum_t \alpha_{i,t} h_t$.

Nothing in this setup says the attention must move forward through the audio, or move at all. The model has to discover alignment by itself, from the cross-entropy on the next character. That's the bet LAS makes, and the first run below shows it can be lost.

I used **location-aware attention** (Chorowski et al., 2015), which also sees where it looked on the previous step:

<div>
$$e_{i,t} = w^\top \tanh\left(W h_t + V s_i + U f_{i,t}\right), \qquad f_i = F * \alpha_{i-1}, \qquad \alpha_i = \operatorname{softmax}(e_i)$$
</div>

$F$ is a bank of 10 one-dimensional convolution filters, 101 frames wide, run over the previous attention weights. It lets the model learn "move a little to the right of where I was", which is most of what speech alignment needs.

## The model

Everything except the decoder and the loss is copied from Part 3: the same data (train-clean-100 without utterances over 17 s, 28,488 utterances, 100.3 h), 80 log-mel features, SpecAugment, SortaGrad, length-bucketed batches of 320 s of audio, and the same 29-symbol character set.

| Part | What it is | Parameters |
|---|---|---|
| Listener | DS2 convolutions, but with stride 2 in time in both, so 4× time reduction to one frame per 40 ms; then 5 × BiLSTM-512 and LayerNorm | 30,178,528 |
| Projection | 1,024 → 512 (attention keys and values) | 524,800 |
| Speller | 1-layer LSTM-512 with input feeding, location-aware attention (256-dim), character embedding 256, output MLP to 31 classes (the 29-symbol set plus &lt;sos&gt; and &lt;eos&gt;) | 3,440,402 |
| CTC head | linear layer on the listener output, trained only when the CTC weight is above 0 | 29,725 |

Total: **34.2 million parameters**, against 30.2 million for Part 3's model. The listener is the Part 3 encoder with one extra stride. At 40 ms per frame there are about 25 encoder frames per second, against about 14 characters per second of speech (Part 0). That leaves about 1.8 encoder frames per character on average.

Training is teacher-forced: at step $i$ the speller is fed the *true* previous character, not its own guess. The loss is cross-entropy with label smoothing 0.1. The optimizer is AdamW at a peak learning rate of 1e-3, with 2,000 warmup steps and then a cosine decay, gradient clipping at 5 and bf16 autocast.

**Budget.** An LAS epoch took about 11 minutes, against about 6 for the Part 3 model. The speller runs as a Python loop with one LSTM step and one attention step per output character, a few hundred per batch. A pre-run timing test pointed to that loop as the main cost, but I didn't profile the final runs. To keep the training time close to Part 3's 2.9 hours, I trained for 16 epochs instead of 30 (18,480 steps). The CTC run took 3.0 hours. The plain LAS run's log says 9.75 hours, but that includes a stall of about 6.7 hours, between steps 1,700 and 1,800, when I paused the process to free the GPU for another job. Leaving out that stall, it trained for about 3.05 hours. That figure comes from the step times in the log, not from a separate measurement.

**Decoding.** Greedy decoding takes the most likely character at each step. Beam search keeps 8 hypotheses, ranks finished ones by log-probability divided by length, and only lets &lt;eos&gt; end a hypothesis when its log-probability is within a factor of 1.5 of the best character's. Both are capped at about one character per encoder frame (25 characters per second of audio) if no &lt;eos&gt; comes first.

## Two runs

The two runs are identical except for the loss. The second adds a CTC loss on the listener output (Kim et al., 2017):

<div>
$$\mathcal{L} = \lambda \mathcal{L}_{\text{CTC}} + (1 - \lambda) \mathcal{L}_{\text{attention}}, \qquad \lambda = 0.3$$
</div>

The CTC head is only used for training. All results below decode with the speller alone. Each configuration was trained once, with one seed.

![Left: teacher-forced next-character accuracy on training batches. Both runs rise together to about 0.6 by step 2,000. Plain LAS then stays between 0.60 and 0.67 for the rest of training. LAS + CTC jumps after step 6,500 and ends near 0.95. Right: greedy dev-clean WER per epoch. Plain LAS stays between 131% and 196%. LAS + CTC is above 100% for six epochs, then falls to 19.4%. Part 3's model is shown for its first 16 epochs, ending at 16.2%](/images/las/training.png)

For the first 6,500 steps the two runs look the same. Both reach about 0.6 teacher-forced accuracy, and both have dev WER above 100%. Then the CTC run's accuracy climbs, its dev WER drops below 100% at epoch 7 (81.4%) and keeps falling to 19.4%. Plain LAS never moves.

## Run 1: LAS alone never learned to listen

Plain LAS reached 0.67 teacher-forced accuracy at best. From step 4,000 on it stayed between 0.60 and 0.67. Its greedy dev WER was above 130% after every epoch.

| test-clean | WER | CER | Substitutions | Deletions | Insertions | Outputs over 1.5× the reference length |
|---|---|---|---|---|---|---|
| Greedy | 180.7% | 123.4% | 44,222 | 80 | 50,696 | 2,153 of 2,620 |
| Beam 8 | 162.5% | 123.1% | 50,792 | 118 | 34,547 | 2,145 of 2,620 |

WER can go above 100% because insertions count as errors. There are 52,576 words in the test-clean references, and the greedy output inserts 50,696 more: the outputs are far too long. Test-other is the same (181.2% greedy, 161.8% beam).

The outputs show where they come from:

```
REF  stuff it into you his belly counselled him
HYP  and the stranger was a man of the stranger and the stranger was a man of the stran

REF  hello bertie any good in your mind
HYP  and the stranger was a man of the stranger and the stranger was a ma

REF  a cold lucid indifference reigned in his soul
HYP  and the stranger was a man of the stranger and the stranger was a man of the stranger and the stranger was
```

All 8 test-clean examples saved by the evaluation start with "and the stranger was a man of the stranger". So do the first 8 from test-other. The model writes the same opening and the same loop whatever the input (the saved outputs drift apart only later, into variations like "the strange contrary in the same manner"). It stops only when it runs into the length limit. In all 8 test-clean examples, the output has as many characters as the utterance has encoder frames (within one), which is the limit. With beam search the text changes to "there was nothing that there was nothing that…", but no beam on any test utterance ever finished with &lt;eos&gt;.

The attention shows why:

![Attention weights for a 10.0 s test-clean utterance, re-decoded on the CPU. Left, plain LAS: every one of 251 output steps attends to the first few encoder frames, a vertical stripe at the left edge. Right, LAS + CTC: a clean diagonal from the bottom left to the top right](/images/las/attention.png)

Plain LAS (left) looks at the same few frames at the start of the audio for every character it writes. LAS + CTC (right) moves through the audio from left to right, as it should.

To check that this isn't one bad utterance, I re-decoded the first 100 test-clean utterances with both checkpoints on the CPU (fp32, so a few outputs differ from the GPU evaluation: 6 of the 8 saved plain-LAS examples match exactly, and 5 of 8 for LAS + CTC). For each output character I took the encoder frame with the highest attention weight:

| First 100 test-clean utterances | LAS | LAS + CTC |
|---|---|---|
| Output steps that attend most to the first 10 frames (0.4 s) | **100%** | 1.3% |
| Furthest frame attended, as a share of the utterance (median) | **1.0%** | 95.9% |
| Steps where the attended frame doesn't move backward | 95.4% | 99.0% |
| Outputs starting "and the stranger was a man of the stranger" | **100** | 0 |
| Distinct first five words | **1** | 99 |
| WER | 186.3% | 22.6% |

Plain LAS never attended past 4.3% of any of the 100 utterances. Its decoder turned into a character language model of the training transcripts. It writes a likely continuation of its own output, and the audio has no visible effect on the opening text.

## Why the alignment didn't form

What follows is the standard explanation for this failure. My runs show the symptoms, but I didn't run an experiment that isolates the cause.

Teacher forcing gives the speller the true previous characters, and English text is quite predictable from its own past. "the strang" is almost always followed by "e". So the speller can lower the loss a long way without the audio, using the previous characters alone. A next-character accuracy around 0.6 is plausible for a model that has learned only that, although I didn't train a text-only model to check the number.

To get the rest of the way it needs the audio, and that needs two things at once: listener frames that say which sound is at which time, and attention that finds the right frame. Each depends on the other. The listener only gets a gradient through the context vector, so it only learns useful features where the attention looks. The attention only learns where to look if the frames it compares differ in a useful way. If the speller has already settled into predicting from text, both gradients are small, and the model can stay in that state. Plain LAS stayed there for all 16 epochs. One seed and 16 epochs can't tell us whether it would ever have escaped.

The CTC loss breaks the cycle from the listener's side. To minimize it, the listener must output each character at the frames where it is spoken, in order. That gives every listener frame a direct training signal, whatever the attention is doing, and those frames are exactly what a content-based attention needs to find its place. Kim et al. proposed joint CTC-attention training for this reason: faster and more reliable alignment.

One detail in my logs doesn't fit a simple "CTC first, attention second" story. The CTC loss in the second run fell quickly over the first 1,000 steps and then stalled too: it was between 1.1 and 2.3 at every logged step from 1,000 to 7,000. It fell to about 0.5 by the end, over the same steps where the teacher-forced accuracy rose. The two improved together. I can't tell from these logs which one led.

## Run 2: LAS + CTC

| | test-clean greedy | test-clean beam 8 | test-other greedy | test-other beam 8 |
|---|---|---|---|---|
| WER | 19.76% | **16.87%** | 45.17% | **40.86%** |
| CER | 8.54% | 6.92% | 23.67% | 21.09% |
| Substitutions / deletions / insertions | 7,987 / 757 / 1,645 | 7,016 / 559 / 1,294 | 18,566 / 1,880 / 3,199 | 16,973 / 1,491 / 2,923 |
| Outputs over 1.5× the reference length | 6 | 1 | 5 | 1 |
| No &lt;eos&gt; before the length limit | 0 | 0 | 0 | 0 |

The loops are gone: 6 test-clean outputs out of 2,620 are too long with greedy decoding, and 1 with beam search. Substitutions are 77% of the greedy errors on test-clean.

Beam search helps a lot more here than it did for CTC. Part 4 found a beam worth 0.2 points on dev-clean for the CTC model, because its frame outputs were very confident. Here, 8 beams take 2.9 points off test-clean (19.76% → 16.87%) and 4.3 points off test-other. An attention decoder conditions on its own output, so an early mistake changes everything after it. The beam gets a chance to recover from such mistakes. That's the usual reason; I didn't measure where in the outputs the beam's gains came from.

| Utterance length | test-clean greedy | test-clean beam 8 | test-other greedy | test-other beam 8 |
|---|---|---|---|---|
| under 5 s | 22.4% | 19.7% | 49.3% | 44.3% |
| 5–10 s | 18.8% | 16.6% | 43.8% | 40.3% |
| 10–15 s | 18.5% | 16.0% | 43.1% | 39.5% |
| over 15 s | 20.2% | 15.9% | 44.9% | 38.9% |

As in Part 3, short utterances are the hardest. Attention models have been reported to lose track on utterances much longer than they were trained on (Chorowski et al., 2015). That doesn't show up here: training went up to 17 s, and the over-15 s bucket is no worse than the middle ones with beam search.

Here are the same three test-clean utterances as above, with the outputs of both runs. All outputs are copied from the saved evaluation results. The plain LAS outputs are cut after a few words; in full, they run to the length limit. The recordings are the original 16 kHz audio saved as 64 kbps MP3, with no level normalization.

<table>
<thead><tr><th>Reference</th><th>LAS, greedy</th><th>LAS + CTC, greedy</th><th>LAS + CTC, beam 8</th><th>Audio</th></tr></thead>
<tbody>
<tr><td>stuff it into you his belly counselled him</td><td>and the stranger was a man of the stranger …</td><td>stuff it into you his belly counts old him</td><td>stuff it into you his belly counselled him</td><td><audio controls preload="none" src="/audio/speech5/1089-134686-0001-counselled.mp3"></audio></td></tr>
<tr><td>hello bertie any good in your mind</td><td>and the stranger was a man of the stranger …</td><td>hello barty and he good in your mind</td><td>hellow barty and he good in your mind</td><td><audio controls preload="none" src="/audio/speech5/1089-134686-0003-hello-bertie.mp3"></audio></td></tr>
<tr><td>a cold lucid indifference reigned in his soul</td><td>and the stranger was a man of the stranger …</td><td>a cold lucid indifference arranged in his soul</td><td>a cold lucid indifference arranged in his soul</td><td><audio controls preload="none" src="/audio/speech5/1089-134686-0007-reigned.mp3"></audio></td></tr>
</tbody>
</table>

Audio: LibriSpeech (CC BY 4.0), utterances 1089-134686-0001, 1089-134686-0003 and 1089-134686-0007 (3.3 s, 2.7 s and 4.3 s).

Some of these errors look different from Part 3's. The CTC model wrote "areigned" (Part 4), a non-word. LAS + CTC writes "arranged", a real word. Beam search gets "counselled" exactly right, where Part 3's model wrote "counseled". Other errors are new: "any" became "and he". These are three examples. I didn't count non-words over the full test sets for LAS, so I can't say whether it writes fewer of them than the CTC model.

## Against the CTC model

![Test WER for the Part 3 CTC model (greedy, and with the Part 4 4-gram and lexicon), LAS + CTC (greedy and beam 8) and plain LAS (off the scale at 162% to 181%)](/images/las/test-wer.png)

| Model | Training | test-clean WER | test-other WER |
|---|---|---|---|
| DS2 + CTC, greedy (Part 3) | 30 epochs, 2.9 h | **13.77%** | **37.59%** |
| DS2 + CTC, 4-gram + lexicon (Part 4) | same model | 11.67% | 35.08% |
| LAS + CTC 0.3, greedy | 16 epochs, 3.0 h | 19.76% | 45.17% |
| LAS + CTC 0.3, beam 8 | same model | 16.87% | 40.86% |
| LAS, beam 8 | 16 epochs, about 3.05 h of training | 162.54% | 161.75% |

With about the same training time, LAS + CTC is worse than the CTC model on both test sets. Even with an 8-wide beam it is 3.1 points behind the CTC model's *greedy* result on test-clean and 3.3 points behind on test-other. It is also behind when both are compared after the same number of epochs: after epoch 16, Part 3's model was at 16.2% dev WER and LAS + CTC at 19.4%.

I don't know which of the differences causes the gap, and I didn't test any of them. Candidates:

- LAS + CTC spent its first six epochs above 100% dev WER, before the attention locked on. Its curve was still falling at epoch 16.
- The listener runs at 40 ms per frame, against 20 ms for the CTC model.
- I didn't tune the CTC weight, the learning rate, the label smoothing or the number of epochs for LAS. Part 3's settings came from a model that trains easily.
- Each configuration ran once. I don't know how much the result varies between seeds.

The original LAS paper trained on far more data than 100 hours. This post shows that LAS can work at this scale, with help, but not that it beats CTC there.

## Takeaways

- Plain LAS on 100 hours never learned to align. On the 100 test-clean utterances I probed, its attention stayed on the first 0.4 s of the audio for every output step, and its decoder wrote the same looping phrase for every input. That gave 180.7% WER on test-clean with greedy decoding, with more insertions than substitutions.
- Teacher-forced accuracy and greedy dev WER showed the failure during training: accuracy stalled between 0.60 and 0.67 and dev WER never went below 130%, while the working run reached about 0.95 accuracy and 19.4% dev WER.
- Adding a CTC loss with weight 0.3 on the listener fixed it. The attention locked on after about six epochs. The final model reached 19.76% WER greedy and 16.87% with beam 8 on test-clean, and 45.17% and 40.86% on test-other, with almost no looping.
- Beam search is worth 2.9 to 4.3 points for the attention decoder, against 0.2 points for the CTC model in Part 4.
- On the same data and about the same training time, LAS + CTC is worse than the Part 3 CTC model (13.77% greedy). One seed, untuned settings and 16 epochs, so this is one data point, not a verdict on LAS.

**Next:** [Part 6](/2026/02/28/speech-6-rnn-transducer/) is the RNN-Transducer. It keeps a decoder that conditions on its previous output, like LAS, but aligns monotonically, like CTC.

## References

1. Chan, W., Jaitly, N., Le, Q., and Vinyals, O. "Listen, Attend and Spell: A Neural Network for Large Vocabulary Conversational Speech Recognition." ICASSP 2016. [arXiv:1508.01211](https://arxiv.org/abs/1508.01211)
2. Chorowski, J., Bahdanau, D., Serdyuk, D., Cho, K., and Bengio, Y. "Attention-Based Models for Speech Recognition." NeurIPS 2015. [arXiv:1506.07503](https://arxiv.org/abs/1506.07503)
3. Kim, S., Hori, T., and Watanabe, S. "Joint CTC-Attention Based End-to-End Speech Recognition Using Multi-Task Learning." ICASSP 2017. [arXiv:1609.06773](https://arxiv.org/abs/1609.06773)
4. Bahdanau, D., Cho, K., and Bengio, Y. "Neural Machine Translation by Jointly Learning to Align and Translate." ICLR 2015. [arXiv:1409.0473](https://arxiv.org/abs/1409.0473)
5. Panayotov, V., Chen, G., Povey, D., and Khudanpur, S. "LibriSpeech: An ASR corpus based on public domain audio books." ICASSP 2015. [OpenSLR 12](https://www.openslr.org/12)
6. Graves, A., Fernández, S., Gomez, F., and Schmidhuber, J. "Connectionist Temporal Classification." ICML 2006.
