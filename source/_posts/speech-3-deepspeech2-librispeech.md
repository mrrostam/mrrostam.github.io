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

[Part 2](/2025/12/09/speech-2-ctc-from-first-principles/) trained a CTC speller on 35 words and found that it memorized words instead of learning letters. With a tiny vocabulary, that is the easy solution. The fix is more varied speech: enough different sentences, speakers and words that memorizing stops working.

This post trains a DeepSpeech2-style model (Amodei et al., 2016) on the 100-hour clean training set of LibriSpeech. It's a stack of convolutions and bidirectional LSTMs, trained with CTC on characters. It's the first model in the series that transcribes real sentences. With greedy decoding and no language model it reaches **13.8% word error rate (WER) on test-clean** and 37.6% on test-other. It trained in 2.9 hours on one laptop GPU.

<!-- more -->

## The data

LibriSpeech (Panayotov et al., 2015) is read English audiobooks from LibriVox, at 16 kHz, with book text aligned to the audio. The standard splits:

| Split | Hours | Utterances | What it is |
|---|---|---|---|
| train-clean-100 | 100.6 | 28,539 | the training set used here |
| dev-clean | 5.4 | 2,703 | validation, scored every epoch |
| test-clean | 5.4 | 2,620 | speakers with lower WER in the dataset authors' baseline |
| test-other | 5.3 | 2,939 | speakers with higher WER: accents, noise, harder recordings |

"Clean" and "other" are not noise levels. Panayotov et al. ran an existing recognizer over every speaker and split them by its error rate. "Other" means *harder for a 2015 system*, which in practice means more accented, faster or lower-quality recordings.

I dropped the 51 training utterances longer than 17 seconds, which leaves 28,488 utterances and 100.3 hours. Transcripts are lowercased; the output alphabet is 26 letters, space, apostrophe and the CTC blank, 29 symbols in all.

## The model

DeepSpeech2 replaced the hand-built pipelines of its time (acoustic model, pronunciation dictionary, decoder) with a single network trained end to end with CTC. Its recipe is a few 2-D convolutions over the spectrogram, a deep stack of bidirectional recurrent layers, and a linear layer to characters. My version is smaller than the paper's, but has the same shape:

| Stage | What it does | Output per 1 s of audio | Parameters |
|---|---|---|---|
| Log-mel front end | 25 ms windows, 10 ms hop, 80 mel bins ([Part 0](/2025/11/08/speech-0-audio-features-alignment/)); normalized per utterance | 100 frames × 80 | 0 |
| Conv 1 | 32 filters, 11 × 41 (time × frequency), stride 2 × 2 | 50 × 40 × 32 | |
| Conv 2 | 32 filters, 11 × 21, stride 1 × 2 | 50 × 20 × 32 | 251 K (both) |
| 5 × BiLSTM | 512 units per direction | 50 × 1,024 | 29.9 M |
| LayerNorm + linear | to 29 symbols | 50 × 29 | 32 K |

Total: **30.2 million parameters**, 99% of them in the LSTMs. The convolutions halve the frame rate to one output every 20 ms. Part 0 measured about 7 frames per character at 10 ms, so that leaves about 3.5 output frames per character: enough room for CTC's blanks and repeated letters.

The convolutions use a clipped ReLU, $\min(\max(x, 0), 20)$, as in DeepSpeech2, with batch norm after each one. The LSTMs read packed sequences, so padding never leaks into the recurrence.

## Three training tricks

**Length-bucketed batches.** Utterances range from 1 to 17 seconds. Padding a 2-second clip to 17 seconds wastes most of the batch. I sort utterances by length, cut the sorted list into batches capped at 320 seconds of audio each, and shuffle the order of the batches. A batch is roughly 20 long utterances or 150 short ones, and padding stays small.

**SortaGrad.** DeepSpeech2 found that CTC training is unstable early on, when the model is random and long utterances produce huge losses. Their fix is a curriculum: in the first epoch, present batches from shortest to longest. After that, shuffle as usual. It's a free trick and it also means that if the longest batch is going to run out of GPU memory, you find out at the end of epoch 1 instead of hours in.

**SpecAugment.** Park et al. (2019) showed that a very simple augmentation, applied directly to the log-mel spectrogram, works better than many audio-level ones. During training, each utterance gets two frequency masks (up to 27 mel bins each) and two time masks (up to 40 frames, 0.4 s, each). Masked values are set to zero, which after per-utterance normalization is the average level. The model has to recognize speech with parts of the spectrum and short stretches of time missing. The ablation below measures how much this matters.

The rest is standard: AdamW with weight decay 0.01, a one-cycle learning-rate schedule peaking at 1e-3, gradient clipping at 5, bf16 autocast, 30 epochs.

```python
for ep in range(30):
    for idx in batches(train, max_samples=16000 * 320, shuffle=True, rng=rng, sort_first=(ep == 0)):
        wav, lens, texts = collate(train, idx)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            log_probs, out_lens = model(wav.cuda(), lens.cuda(), specaug=True)
        targets = [encode(t) for t in texts]
        loss = F.ctc_loss(log_probs.transpose(0, 1), torch.tensor(sum(targets, [])), out_lens,
                          torch.tensor([len(t) for t in targets]), blank=0, zero_infinity=True)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); sched.step()
```

`zero_infinity=True` matters here. If a target is longer than the number of output frames allows, the CTC loss is infinite and one such example would wipe out the whole batch. With this flag, PyTorch zeroes those losses instead.

## Results

![dev-clean WER per epoch, with and without SpecAugment. With it: 81% after epoch 1, 20.5% after epoch 10, 13.1% after epoch 30. Without it: ahead until epoch 7, then levels off at 15.8%](/images/ds2/training.png)

An epoch took about 6 minutes on an RTX 3080 Laptop GPU, so the full run took 2.9 hours. The model reads words after one epoch (dev WER 81%, character error rate 36%), passes 20% WER at epoch 11, and is still improving slowly at epoch 30.

| Test set | WER | CER |
|---|---|---|
| dev-clean | 13.1% | 4.2% |
| test-clean | **13.8%** | 4.4% |
| test-other | **37.6%** | 15.7% |

All greedy decoding: take the most likely symbol at each 20 ms frame, merge repeats, drop blanks. No beam search, no language model.

For scale, the DeepSpeech2 paper reports 5.3% on test-clean and 13.3% on test-other. That model trained on about 12,000 hours of English (120 times more data), and decoded with beam search and an n-gram language model. On 100 hours with greedy decoding, 13.8% is a reasonable result for this architecture. The gap to test-other is the bigger story, and I come back to it below.

**Speed.** Inference is fast. On the GPU the model transcribes all of test-clean at about **3,000× real time** (RTFx: seconds of audio per second of compute). On the CPU, one utterance at a time in fp32, it runs at 12× real time on 1 thread and 74× on 8 threads. The CPU numbers were measured while the GPU was training the ablation run, so treat them as lower bounds.

## What the model gets wrong

Some test-clean examples (reference above, model output below):

```
REF  he hoped there would be stew for dinner turnips and carrots and bruised potatoes and fat mutton pieces
     to be ladled out in thick peppered flour fattened sauce
HYP  he hoped there would be stew for dinner turnips and carots and bruised potatoes and fat mutton pieces
     to be ladled out and thick peppered flower faten sauce

REF  stuff it into you his belly counselled him
HYP  stuff at into you his belly counseled him

REF  hello bertie any good in your mind
HYP  hellowberty any good in your mind
```

You can play the three test-clean recordings. The files are the original 16 kHz audio saved as 64 kbps MP3, with no level normalization.

<table>
<thead><tr><th>Reference (start)</th><th>Duration</th><th>Audio</th></tr></thead>
<tbody>
<tr><td>he hoped there would be stew for dinner …</td><td>10.4 s</td><td><audio controls preload="none" src="/audio/speech4/1089-134686-0000-carrots.mp3"></audio></td></tr>
<tr><td>stuff it into you his belly counselled him</td><td>3.3 s</td><td><audio controls preload="none" src="/audio/speech3/1089-134686-0001-counselled.mp3"></audio></td></tr>
<tr><td>hello bertie any good in your mind</td><td>2.7 s</td><td><audio controls preload="none" src="/audio/speech4/1089-134686-0003-hello-bertie.mp3"></audio></td></tr>
</tbody>
</table>

Audio: LibriSpeech (CC BY 4.0), utterances 1089-134686-0000, 1089-134686-0001 and 1089-134686-0003.

And from test-other:

```
REF  there's iron they say in all our blood and a grain or two perhaps is good
HYP  theesezan they say in all aublood and a grain or twohaps is good

REF  margaret said mister hale as he returned from showing his guest downstairs i could not help watching your face
HYP  mygaret said mister hill as he returned from showing his gisfounce dis i could ot help what an your face
```

The model spells by ear. "carots", "faten", "brofels" for "brothels": the sounds are right and the spelling is wrong. "flour" becomes "flower", which sounds identical. "counselled" becomes "counseled", the American spelling of the same word, and it still counts as a full word error. Nothing in a character-level CTC model knows which strings are English words.

I counted this over the full test sets:

| | test-clean | test-other |
|---|---|---|
| Word errors (substitutions + deletions + insertions) | 7,241 | 19,675 |
| Share that are substitutions | 83% | 82% |
| Substitutions within 2 letters of the right word | **66%** | 50% |
| Output words that never occur in the training transcripts | **7.0%** | 18.5% |
| Reference words that never occur in the training transcripts | 2.4% | 2.8% |

Two thirds of the substitutions on test-clean are near misses, within two character edits of the correct word. And 7% of the words the model writes don't occur anywhere in the 33,798-word training vocabulary, almost three times the rate at which the *reference* text contains such words. Most of those are invented spellings.

The most common substitutions are short function words: "and" ↔ "in" (115 times), "and" → "an" (36), "the" → "a" (25), "is" → "as" (20). These are spoken quickly and unstressed, and acoustically almost identical; only the surrounding words tell them apart.

Both kinds of error are what a **language model** fixes. A model of which words exist, and which words follow which, would reject "brofels" and pick "ladled out in thick" over "ladled out and thick" from context alone. That is Part 4.

### Short utterances are harder

| Utterance length | test-clean WER | test-other WER |
|---|---|---|
| under 5 s | 16.0% | 41.3% |
| 5–10 s | 13.8% | 37.1% |
| 10–15 s | 12.8% | 35.8% |
| over 15 s | 13.0% | 35.4% |

A bidirectional LSTM uses context from the whole utterance, so a 3-second clip gives it less to work with. Short clips also have proportionally more words at the edges, where the context is one-sided.

### Spaces are characters too

The figure shows the model's output on "hello bertie any good in your mind", the example where it wrote "hellowberty".

![The input spectrogram, the per-frame probabilities of blank, space and letters, and the greedy output. A space spike reaches only 0.15 between "hellow" and "berty", so blank wins and the words merge](/images/ds2/utterance.png)

As in Part 2, the output is peaky: mostly blank, with one-frame spikes for letters. Spaces are spikes too (orange), and the model has to decide where words begin and end without a dictionary. Between "hello" and "bertie" the space probability only reached 0.15, so blank won and the two words merged into one. That single missed space costs two word errors, one substitution and one deletion. A word-level language model would see that "hellowberty" isn't a word.

## The ablation: without SpecAugment

To see what SpecAugment buys, I trained the same model again with it switched off: same data, seed, schedule and 30 epochs.

| | With SpecAugment | Without | Relative change |
|---|---|---|---|
| dev-clean WER | 13.1% | 15.8% | +21% |
| test-clean WER | **13.8%** | 16.2% | +18% |
| test-other WER | **37.6%** | 45.6% | +21% |
| test-clean CER | 4.4% | 5.4% | |
| test-other CER | 15.7% | 20.1% | |
| Training loss, last batches | 0.08–0.15 | 0.000 | |

Without SpecAugment the model is *ahead* for the first 7 epochs. At epoch 1 its dev WER is 73% against 81%, because masked inputs make the training task harder. The curves cross at epoch 8. After that the unaugmented model improves more and more slowly and stops at epoch 27, while the augmented one keeps improving to the end.

The training loss shows why. By epoch 30 the unaugmented model's CTC loss on training batches is below 0.001, as the log prints it: it has memorized the 100 hours, transcript for transcript. With masks that change every epoch it can't, and the training loss stays around 0.1.

The biggest absolute gain is on test-other, 8 points. Masks that hide frequency bands and short stretches of time look a lot like what makes real recordings hard: a muffled microphone, a dropped syllable, a speaker who swallows a word. With only clean read speech to train on, that's the closest thing to harder data the model ever sees.

## Takeaways

- A 30-million-parameter conv + BiLSTM CTC model, trained for 2.9 hours on 100 hours of read speech, reaches 13.8% WER on test-clean and 37.6% on test-other with greedy decoding.
- SortaGrad and length-bucketed batches are free and make long training runs stable and efficient.
- SpecAugment is worth about 18–21% relative WER on 100 hours. Without it the model memorizes the training set (loss below 0.001) and stops improving after epoch 27.
- The model hears well and spells badly. Two thirds of its substitutions on test-clean are within two letters of the right word, and 7% of its output words aren't in the training vocabulary.
- The remaining errors are mostly short function words, which only context can disambiguate.
- Test-other is much harder (37.6%). That's a gap in the training data, which only has clean read speech, not something decoding will close.

**Next:** [Part 4](/2026/01/11/speech-4-beam-search-language-model/) keeps this exact model and changes only the decoder: from greedy, to a hand-written CTC prefix beam search, to beam search with a 4-gram language model. The analysis above predicts a large drop in WER on test-clean.

## References

1. Amodei, D., et al. "Deep Speech 2: End-to-End Speech Recognition in English and Mandarin." ICML 2016. [arXiv:1512.02595](https://arxiv.org/abs/1512.02595)
2. Panayotov, V., Chen, G., Povey, D., and Khudanpur, S. "LibriSpeech: An ASR corpus based on public domain audio books." ICASSP 2015. [OpenSLR 12](https://www.openslr.org/12)
3. Park, D. S., et al. "SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition." Interspeech 2019. [arXiv:1904.08779](https://arxiv.org/abs/1904.08779)
4. Hannun, A., et al. "Deep Speech: Scaling up end-to-end speech recognition." 2014. [arXiv:1412.5567](https://arxiv.org/abs/1412.5567)
5. Graves, A., Fernández, S., Gomez, F., and Schmidhuber, J. "Connectionist Temporal Classification." ICML 2006.
