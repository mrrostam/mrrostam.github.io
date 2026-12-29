---
title: "Speech Models, Part 4: Beam Search and a Language Model"
date: 2026-01-11 10:00:00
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

In [Part 3](/2025/12/28/speech-3-deepspeech2-librispeech/), my speech recognizer wrote "brofels" instead of "brothels". I predicted that a language model trained on 800 million words of book text would sort that out. When I added a word-level n-gram to my own beam search, WER barely moved. When I also restricted the search to dictionary words, test-clean WER dropped from 13.77% to 11.67%.

I reused the Part 3 checkpoint for every run and changed only the decoder. This post walks through CTC beam search, what happened when I added the language model, and why "brofels" disappeared while "flower" survived.

<!-- more -->

## Why greedy decoding can miss the best transcript

As in [Part 2](/2025/12/09/speech-2-ctc-from-first-principles/), the model outputs a probability over 29 symbols (26 letters, space, apostrophe and blank) for each 20 ms frame. Greedy decoding takes the most likely symbol at each frame, merges repeats and removes blanks.

That finds the most likely *path*, not the most likely *text*. Many paths collapse to the same text, and the text's probability is the sum over all of them. A two-frame example:

| Frame | a | b | blank |
|---|---|---|---|
| 1 | 1.00 | 0 | 0 |
| 2 | 0.35 | 0.40 | 0.25 |

Greedy picks `a` then `b` and outputs "ab", with probability 0.40. But "a" can be reached two ways at frame 2, by repeating `a` (0.35) or by emitting a blank (0.25), so the text "a" has probability 0.60 and wins.

**Prefix beam search** keeps the best $B$ text prefixes and adds up path probabilities for each. It stores two scores per prefix, ending in a blank or ending in a letter, because "l" followed by "l" is one letter but "l", blank, "l" is two. Because of the summing, even a beam of 1 isn't exactly greedy. With a word language model, each prefix gets a combined score when it completes a word:

<div>
$$\text{score}(y) = \log P_{\text{CTC}}(y \mid x) + \alpha \log P_{\text{LM}}(y) + \beta \lvert y \rvert$$
</div>

where $\lvert y \rvert$ is the number of words. $\alpha$ sets how much to trust the LM. $\beta$ is a bonus per word that offsets the LM's bias toward short outputs, since each extra word lowers $\log P_{\text{LM}}$. A finite beam only approximates the sum, since it throws paths away.

## What I changed in the decoder

I wrote prefix beam search by hand in Python. It applies the word LM at every space, so the LM sees real words with their history. For the larger grid searches I used flashlight's C++ decoder through torchaudio, which also supports a **lexicon**: a list of allowed words that the search has to spell its way through, letter by letter.

The language models are the standard LibriSpeech ones, trained on about 800 million words of book text: a 3-gram pruned at $10^{-7}$ and the full 4-gram. The lexicon is the LibriSpeech LM vocabulary of 200,000 words. I tuned on two dev-clean subsets: every fourth utterance (676) for the flashlight grids, and the first 300 for my own decoder.

## Beam search buys 0.19 points

| Decoder (dev-clean, no LM) | WER |
|---|---|
| Greedy | 13.11% |
| Beam 1 | 13.10% |
| Beam 4 | 12.96% |
| Beam 16 | 12.92% |
| Beam 64 | 12.94% |

The beam helps by about 0.2 points and stops helping at 16. The model's outputs are very confident: on test-clean, 59% of frames are blank, and **76% of all frames put more than 0.99 probability on a single symbol.** With outputs that sharp, there's probably little probability mass on alternative spellings for the beam to collect, though I didn't measure how often beam and greedy transcripts differ.

## What happened when I added the language model

On 300 dev utterances, my decoder with the pruned 3-gram:

| My decoder, 300 dev utterances | WER |
|---|---|
| Greedy | 14.83% |
| Beam 32, no LM | 14.43% |
| Best of 6 LM settings ($\alpha$ 0.3–1.0, $\beta$ 0–3) | 14.41% |

The beam is worth 0.4 points and the word LM adds 0.02.

I also ran flashlight's lexicon-free mode with the same word-level LM, and it got slightly *worse* as $\alpha$ grew, while $\beta$ had no effect at all. I think this run doesn't test what I meant it to. I checked torchaudio's source: in lexicon-free mode it builds the LM dictionary from the tokens, so flashlight passes individual tokens, here single characters, to the LM, and torchaudio doesn't hand the word bonus to that decoder. So a word-level LM is scoring characters as if they were words. That explains the flat $\beta$ axis, and it probably also explains why my decoder and flashlight agreed on only 78% of transcripts at the same settings. I keep the flashlight lexicon-free row below for completeness, but the 300-utterance table above is the real word-LM result.

![Dev WER over the alpha/beta grid, with and without a lexicon](/images/decode/grid.png)

The heatmaps are the flashlight grid with the pruned 3-gram, on the 676-utterance dev subset.

**With a lexicon (right), WER drops a lot.** At $\beta \le 0$ the lexicon run is 2 to 3 points better than the lexicon-free run at every $\alpha$ in the grid. At large $\beta$ the advantage disappears: at $\alpha = 0.3$, $\beta = 3$ it's 13.6% against 13.4%. The best points are at the edge of the grid (high $\alpha$, negative $\beta$), but the surface is flat there: the 4-gram grid ranged from 11.06% to 11.39%.

Even at the smallest LM weight I tried ($\alpha = 0.3$), the lexicon run reaches 11.3%. That suggests the lexicon does most of the work, but I never ran the clean control, a lexicon with $\alpha = 0$, so I can't split the gain between the dictionary and the LM.

## From 13.77% to 11.67% WER

All final runs use flashlight with a beam of 100. The lexicon-free $\alpha = 0.225$ came from the small 4-gram grid around the best 3-gram point.

| Decoder | test-clean WER | test-other WER | Output words outside training vocabulary (test-clean) | Speed (× real time, 1 CPU core) |
|---|---|---|---|---|
| Greedy (Part 3) | 13.77% | 37.59% | 7.0% | — |
| 4-gram, lexicon-free ($\alpha$ 0.225) | 13.77% | 37.62% | 7.0% | 56 |
| 3-gram pruned + lexicon ($\alpha$ 1.6, $\beta$ −1) | 11.74% | 35.17% | 4.4% | 194 |
| 4-gram + lexicon ($\alpha$ 2.0, $\beta$ −2) | **11.67%** | **35.08%** | 4.4% | 184 |

The lexicon decoder cuts test-clean WER by 2.10 points (15% relative) and test-other by 2.51 points (7% relative). The share of output words not seen in the 33,798-word training transcripts falls from 7.0% to 4.4%. That's a vocabulary-coverage number, not a spelling-error count: the words that remain are real lexicon words that just didn't appear in training.

The full 4-gram is 0.07 points better than the pruned 3-gram on test-clean, with an ARPA file 45 times larger (4.4 GB against 98 MB). And lexicon search is *faster* than lexicon-free search, because the dictionary removes most candidate prefixes early.

## Why "brofels" disappeared and "flower" survived

Play the full utterances to hear each example in context.

| Reference | Greedy | 4-gram + lexicon | Audio |
|---|---|---|---|
| the squalid quarter of the **brothels** | brofels | brothels | <audio controls preload="none" src="/audio/speech4/1089-134686-0002-brothels.mp3"></audio> |
| **hello bertie** any good | hellowberty | hello berty | <audio controls preload="none" src="/audio/speech4/1089-134686-0003-hello-bertie.mp3"></audio> |
| **carrots** … ladled out **in** thick peppered **flour fattened** sauce | carots … out and … flower faten | carrots … out and … flower fatten | <audio controls preload="none" src="/audio/speech4/1089-134686-0000-carrots.mp3"></audio> |

Audio: LibriSpeech (CC BY 4.0), utterances 1089-134686-0002, -0003 and -0000 (top to bottom).

The lexicon is applied at every letter, not at the end of a word. No word in the 200,000-word list starts with "brofe", so that prefix is dropped the moment it appears, and a prefix like "brothe" can survive even if the acoustic model scored it lower (as long as it stays inside the beam). The dictionary can reject a spelling before the decoder finishes the word.

A word LM without a lexicon has no such lever. It only scores completed words, and it can only choose among candidates the beam still holds. If the frames were confident in "f", a correctly spelled alternative probably never made it into the beam, and the LM has nothing better to pick. I didn't measure how often the correct word was in the beam, so this is the most likely explanation, not a proven one.

The lexicon has limits too. "Berty" is in the 200,000-word list, so "hello berty" is allowed. And it doesn't fix the errors Part 3 hoped context would fix. "Out and thick" stays "out and thick", and "flower" stays "flower": both are real words the acoustic model is confident in.

## Can the model learn to spell?

The decoder finally spells "carrots" correctly. It still thickens the sauce with "flower". A dictionary can rule out a spelling, but both *flour* and *flower* belong in it. I wanted to see what happens when the recognizer itself can look back at the letters it has already written.

In [Part 5](/2026/02/01/speech-5-listen-attend-spell/), I train an attention-based encoder-decoder, Listen, Attend and Spell, on the same 100 hours of speech. Its first attempt scored 180.7% WER.

## References

1. Graves, A., et al. "Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks." ICML 2006.
2. Hannun, A. Y., et al. "First-Pass Large Vocabulary Continuous Speech Recognition using Bi-Directional Recurrent DNNs." 2014. [arXiv:1408.2873](https://arxiv.org/abs/1408.2873)
3. Amodei, D., et al. "Deep Speech 2: End-to-End Speech Recognition in English and Mandarin." ICML 2016. [arXiv:1512.02595](https://arxiv.org/abs/1512.02595)
4. Heafield, K. "KenLM: Faster and Smaller Language Model Queries." WMT 2011.
5. Panayotov, V., et al. "LibriSpeech: An ASR Corpus Based on Public Domain Audio Books." ICASSP 2015.
6. Kahn, J., et al. "Flashlight: Enabling Innovation in Tools for Machine Learning." ICML 2022. [arXiv:2201.12465](https://arxiv.org/abs/2201.12465)
7. Hannun, A. "Sequence Modeling with CTC." Distill, 2017. [distill.pub/2017/ctc](https://distill.pub/2017/ctc/)
