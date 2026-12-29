---
title: "Speech Models, Part 3: A DeepSpeech2-Style Recognizer on 100 Hours of LibriSpeech"
date: 2025-12-28 10:00:00
mathjax: true
toc: true
tags:
  - machine-learning
  - speech
  - asr
  - ctc
  - pytorch
categories:
  - Machine Learning
---

A reader says "hello bertie any good in your mind". My speech recognizer writes `hellowberty any good in your mind`.

<audio controls preload="none" src="/audio/speech4/1089-134686-0003-hello-bertie.mp3"></audio>

Audio: LibriSpeech (CC BY 4.0), utterance 1089-134686-0003.

This is the first model in the series that transcribes real sentences: a DeepSpeech2-style network (Amodei et al., 2016) of convolutions and bidirectional LSTMs, trained with CTC on characters. After 100 hours of audiobooks and 2.9 hours on a laptop GPU, it gets 13.8% word error rate (WER) on LibriSpeech test-clean and 37.6% on test-other, with greedy decoding and no language model. I wanted to know where that missing space went.

<!-- more -->

## From 30 words to 100 hours

The CTC speller in [Part 2](/2025/12/09/speech-2-ctc-from-first-principles/) trained on 30 words and couldn't spell a single new one. This time I trained on train-clean-100 from LibriSpeech (Panayotov et al., 2015): read English audiobooks at 16 kHz. I dropped the 51 utterances longer than 17 seconds, which leaves 28,488 utterances and 100.3 hours. Transcripts are lowercased, and the output alphabet is 26 letters, space, apostrophe and the CTC blank, 29 symbols in all. I validate on dev-clean every epoch and report on test-clean and test-other.

"Clean" and "other" are not noise levels. The LibriSpeech authors ran an existing recognizer over every speaker and split the speakers by its error rate, so "other" means *harder for a 2015 system*.

## A character prediction every 20 milliseconds

The network is two convolutions followed by five bidirectional LSTMs. It's smaller than the paper's model but has the same shape:

| Stage | What it does | Output per 1 s of audio | Parameters |
|---|---|---|---|
| Log-mel front end | 25 ms windows, 10 ms hop, 80 mel bins ([Part 0](/2025/11/08/speech-0-audio-features-alignment/)); normalized per utterance | 100 frames × 80 | 0 |
| Conv 1 | 32 filters, 11 × 41 (time × frequency), stride 2 × 2 | 50 × 40 × 32 | |
| Conv 2 | 32 filters, 11 × 21, stride 1 × 2 | 50 × 20 × 32 | 251 K (both) |
| 5 × BiLSTM | 512 units per direction | 50 × 1,024 | 29.9 M |
| LayerNorm + linear | to 29 symbols | 50 × 29 | 32 K |

That's **30.2 million parameters**, 99% of them in the LSTMs. The first convolution halves the frame rate to one output every 20 ms. Part 0 measured about 7 frames per character at 10 ms, so that leaves about 3.5 output frames per character, enough room for CTC's blanks and repeated letters.

Decoding is greedy: take the most likely symbol at each 20 ms frame, merge repeats, drop blanks.

## Training on a laptop GPU

Utterances range from 1 to 17 seconds, and padding a 2-second clip to 17 wastes most of a batch. So I sort utterances by length, cut the sorted list into batches capped at 320 seconds of audio each, and shuffle the order of the batches. In the first epoch I present the batches from shortest to longest instead, the SortaGrad curriculum from DeepSpeech2, which aims to keep early CTC training stable while the model is random and long utterances give huge losses. I didn't ablate either of these.

I did ablate SpecAugment (Park et al., 2019). During training, each utterance gets two frequency masks (up to 27 mel bins each) and two time masks (up to 40 frames, 0.4 s, each). Masked values are set to zero, which after per-utterance normalization is the average level.

The rest: AdamW with weight decay 0.01, a one-cycle schedule peaking at 1e-3, gradient clipping at 5, bf16 autocast, 30 epochs. The core of the training loop:

```python
for ep in range(30):
    for idx in batches(train, max_samples=16000 * 320, shuffle=True, rng=rng, sort_first=(ep == 0)):
        wav, lens, texts = collate(train, idx)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            log_probs, out_lens = model(wav.cuda(), lens.cuda(), specaug=True)
        targets = [encode(t) for t in texts]
        # zero_infinity: an utterance with too few output frames for its target
        # (length + adjacent repeats) gets loss 0 instead of inf, silently.
        loss = F.ctc_loss(log_probs.transpose(0, 1), torch.tensor(sum(targets, [])), out_lens,
                          torch.tensor([len(t) for t in targets]), blank=0, zero_infinity=True)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); sched.step()
```

An epoch took about 6 minutes on an RTX 3080 Laptop GPU.

## Why the worse training curve won

To see what SpecAugment buys, I trained the same model again with it switched off: same data, seed, schedule and 30 epochs.

![dev-clean WER per epoch, with and without SpecAugment. With it: 81% after epoch 1, 20.5% after epoch 10, 13.1% after epoch 30. Without it: ahead until epoch 7, then levels off at 15.8%](/images/ds2/training.png)

Without SpecAugment the model is *ahead* for the first 7 epochs. At epoch 1 its dev WER is 73% against 81%, because masked inputs make the training task harder. The curves cross at epoch 8. After that the unaugmented model improves more and more slowly and stops improving at epoch 27, while the augmented one is still getting better at epoch 30.

| Split | Without SpecAugment | With SpecAugment | Absolute WER reduction |
|---|---|---|---|
| dev-clean | 15.8% | 13.1% | 2.7 points |
| test-clean | 16.2% | **13.8%** | 2.4 points |
| test-other | 45.6% | **37.6%** | 8.0 points |

Character error rates move the same way (test-clean 5.4% → 4.4%, test-other 20.1% → 15.7%). In relative terms SpecAugment cut test WER by about 15 to 18%. By epoch 30 the unaugmented run's training loss prints as 0.000 while its dev WER has flattened, which is consistent with overfitting the 100 hours. With masks that change every epoch the augmented run's loss stays around 0.1.

For scale, the DeepSpeech2 paper reports 5.3% on test-clean and 13.3% on test-other, from about 12,000 hours of English (120 times more data), decoded with beam search and an n-gram language model.

## What 13.8% word error sounds like

Two more test-clean examples (reference above, model output below):

```
REF  he hoped there would be stew for dinner turnips and carrots and bruised potatoes and fat mutton pieces
     to be ladled out in thick peppered flour fattened sauce
HYP  he hoped there would be stew for dinner turnips and carots and bruised potatoes and fat mutton pieces
     to be ladled out and thick peppered flower faten sauce
```

<audio controls preload="none" src="/audio/speech4/1089-134686-0000-carrots.mp3"></audio>

```
REF  stuff it into you his belly counselled him
HYP  stuff at into you his belly counseled him
```

<audio controls preload="none" src="/audio/speech3/1089-134686-0001-counselled.mp3"></audio>

Audio: LibriSpeech (CC BY 4.0), utterances 1089-134686-0000 and 1089-134686-0001.

The model spells by ear. "carots", "faten", and elsewhere "brofels" for "brothels": the sounds are right and the spelling is wrong. "flour" becomes "flower", which sounds identical. "counselled" becomes "counseled", the American spelling of the same word, and it still counts as a full word error. The network can pick up spelling patterns from the data, but nothing in it forces the output to be a dictionary word.

Test-other looks much worse:

```
REF  there's iron they say in all our blood and a grain or two perhaps is good
HYP  theesezan they say in all aublood and a grain or twohaps is good
```

I counted errors over the full test sets:

| | test-clean | test-other |
|---|---|---|
| Word errors (substitutions + deletions + insertions) | 7,241 | 19,675 |
| Share that are substitutions | 83% | 82% |
| Substitutions within 2 character edits of the right word | **66%** | 50% |
| Output words that never occur in the training transcripts | **7.0%** | 18.5% |
| Reference words that never occur in the training transcripts | 2.4% | 2.8% |

Two thirds of the substitutions on test-clean are within two character edits of the correct word. And 7% of the words the model writes don't occur anywhere in the 33,798-word training vocabulary, almost three times the rate for the reference text. Some of those are legitimate words or names that just never came up in training, and others are spellings like "carots". Among the most frequent substitutions are short function words like "and" ↔ "in" (115 times), which are spoken quickly and unstressed.

## Where the space went

![The input spectrogram, the per-frame probabilities of blank, space and letters, and the greedy output. A space spike reaches only 0.15 between "hellow" and "berty", so blank wins and the words merge](/images/ds2/utterance.png)

As in Part 2, the output is peaky: mostly blank, with narrow spikes for letters. Spaces are spikes too (orange), and the model has to decide where words begin and end on its own. Between "hello" and "bertie" the space probability peaked at 0.15. Greedy decoding took the blank and moved on, so the two words merged. The merged `hellowberty` scores as two word errors, one substitution and one deletion, and even with the space restored, "hellow berty" would still be misspelled twice.

## Can a better decoder fix it?

Near-miss spellings and a lost space look like exactly what a language model is for: a model of which words exist and which follow which should prefer "carrots" to "carots", reject "brofels", and pick "ladled out in thick" over "ladled out and thick". That's my hypothesis going into the next post.

In [Part 4](/2026/01/11/speech-4-beam-search-language-model/), I freeze this network and change only the decoder: beam search, a 4-gram language model and a dictionary. The results are not what I expected, and the prediction above doesn't fully survive.

## References

1. Amodei, D., et al. "Deep Speech 2: End-to-End Speech Recognition in English and Mandarin." ICML 2016. [arXiv:1512.02595](https://arxiv.org/abs/1512.02595)
2. Panayotov, V., Chen, G., Povey, D., and Khudanpur, S. "LibriSpeech: An ASR corpus based on public domain audio books." ICASSP 2015. [OpenSLR 12](https://www.openslr.org/12)
3. Park, D. S., et al. "SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition." Interspeech 2019. [arXiv:1904.08779](https://arxiv.org/abs/1904.08779)
4. Hannun, A., et al. "Deep Speech: Scaling up end-to-end speech recognition." 2014. [arXiv:1412.5567](https://arxiv.org/abs/1412.5567)
5. Graves, A., Fernández, S., Gomez, F., and Schmidhuber, J. "Connectionist Temporal Classification." ICML 2006.
