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

[Part 3](/2025/12/28/speech-3-deepspeech2-librispeech/) trained a 30M-parameter CTC recognizer on 100 hours of LibriSpeech and decoded it greedily: 13.8% WER on test-clean. 83% of its errors were substitutions, and two-thirds of those were within two letters of the right word ("brofels" for "brothels"). Part 3 predicted that a language model would fix these.

This post keeps the model fixed and changes only the decoder:

1. Greedy decoding (Part 3).
2. CTC prefix beam search, written by hand, with no language model.
3. Beam search with a KenLM n-gram language model, **without** a lexicon: any letter sequence is allowed.
4. Beam search with the same language model **and** a lexicon: only dictionary words are allowed.

The result wasn't what I expected. The language model alone does nothing. The lexicon does most of the work.

<!-- more -->

## Beam search over CTC

Part 2 covered CTC. The model outputs, for each 20 ms frame, a probability over 29 symbols: 26 letters, space, apostrophe and a blank. Greedy decoding takes the most likely symbol at each frame, merges repeats and removes blanks.

Greedy decoding isn't exact. Many frame sequences collapse to the same text ("h_e_ll_l_o" and "hh_e_l_lo" are both "hello"), and the most probable *text* is the one whose paths add up to the largest total. That isn't always the text of the single most likely path. **Prefix beam search** tracks the best $B$ text prefixes, and adds up path probabilities for each prefix. It keeps two scores for each prefix (ending in a blank, or ending in a letter), because "l" followed by "l" is one letter, but "l", blank, "l" is two.

With a language model, each prefix gets a combined score when it completes a word:

<div>
$$\text{score}(y) = \log P_{\text{CTC}}(y \mid x) + \alpha \log P_{\text{LM}}(y) + \beta \lvert y \rvert$$
</div>

where $\lvert y \rvert$ is the number of words. $\alpha$ sets how much to trust the LM. $\beta$ is a bonus per word that offsets the LM's bias toward short outputs, since each extra word lowers $\log P_{\text{LM}}$.

I wrote prefix beam search in about 75 lines of Python. To check it, beam size 1 must give the same output as greedy decoding, and it does. For the grid searches I used flashlight's C++ decoder (through torchaudio), which also supports a lexicon. On 300 dev utterances with the same LM settings, my decoder and flashlight give the same transcript for 78% of utterances, with WER 14.3% vs 14.8%. Flashlight on one CPU core took 26 seconds; mine took 50 seconds on 14 processes.

The language models are the standard LibriSpeech ones: a 3-gram pruned at $10^{-7}$ and the full 4-gram (4.4 GB as ARPA text), both trained on about 800 million words of book text. The lexicon is the LibriSpeech LM vocabulary: 200,000 words.

## Beam search without a language model

| Beam size | dev-clean WER |
|---|---|
| 1 (greedy) | 13.10% |
| 4 | 12.96% |
| 16 | 12.92% |
| 64 | 12.94% |

A beam helps by 0.2 points and stops helping at 16. The model's outputs are very confident: on test-clean, 59% of frames are blank, and **76% of all frames put more than 0.99 probability on a single symbol.** With outputs that sharp, the most likely path and the most likely text are nearly always the same. There are few alternatives for the beam to find.

## Adding the language model

I tuned $\alpha$ and $\beta$ on 676 dev-clean utterances with the 3-gram (a 5×5 grid), then ran a small grid with the 4-gram around the best point.

![Dev WER over the alpha/beta grid, with and without a lexicon](/images/decode/grid.png)

**Without a lexicon (left), the language model doesn't help.** WER is best at the smallest $\alpha$ and gets worse as the LM weight grows. Flashlight's $\beta$ has no effect in this mode, which I didn't expect. To check that this wasn't a flashlight setting, I ran my own decoder on 300 dev utterances. It applies the word LM at every space:

| My decoder, 300 dev utterances | WER |
|---|---|
| Greedy | 14.83% |
| Beam 32, no LM | 14.43% |
| Best of 6 LM settings ($\alpha$ 0.3–1.0, $\beta$ 0–3) | 14.41% |

The same result from a separate implementation: the beam is worth 0.4 points and the LM adds nothing.

**With a lexicon (right), WER falls by about 2 points at any $\alpha$.** Even at $\alpha = 0.3$ it's 11.3%. The constraint does most of the work, and the LM weight adds a little more. The best points are at the edge of the grid (high $\alpha$, negative $\beta$), but the surface is flat there: the 4-gram grid ranged from 11.06% to 11.39%.

## Test results

![Test WER by decoder](/images/decode/test-wer.png)

| Decoder | test-clean WER | test-other WER | Non-words in output (test-clean) | Speed (× real time, 1 CPU core) |
|---|---|---|---|---|
| Greedy (Part 3) | 13.77% | 37.59% | 7.0% | — |
| 4-gram, lexicon-free ($\alpha$ 0.225) | 13.77% | 37.62% | 7.0% | 56 |
| 3-gram pruned + lexicon ($\alpha$ 1.6, $\beta$ −1) | 11.74% | 35.17% | 4.4% | 194 |
| 4-gram + lexicon ($\alpha$ 2.0, $\beta$ −2) | **11.67%** | **35.08%** | 4.4% | 184 |

"Non-words" are output words that aren't in the training transcripts (33,798 words). The lexicon cuts them from 7.0% to 4.4%. Those that remain are real words from the 200,000-word lexicon that just didn't appear in training.

- The lexicon cuts test-clean WER by 15% (13.77% → 11.67%) and test-other by 7% (37.59% → 35.08%).
- The full 4-gram is 0.07 points better than the pruned 3-gram on test-clean. Its ARPA file is 45 times larger (4.4 GB vs 98 MB).
- Lexicon search is *faster* than lexicon-free search: the dictionary removes most of the candidate prefixes early.

Here are some test-clean sentences where the output changed. Each player has the whole utterance, which is longer than the excerpt in the table (2.7 to 10.6 s). The files are the original 16 kHz recordings saved as 64 kbps MP3, with no level normalization.

| Reference | Greedy | 4-gram + lexicon | Audio |
|---|---|---|---|
| the squalid quarter of the **brothels** | brofels | brothels | <audio controls preload="none" src="/audio/speech4/1089-134686-0002-brothels.mp3"></audio> |
| a cold lucid indifference **reigned** in his soul | areigned | reigned | <audio controls preload="none" src="/audio/speech4/1089-134686-0007-reigned.mp3"></audio> |
| another **equation** began to unfold | requation | equation | <audio controls preload="none" src="/audio/speech4/1089-134686-0006-equation.mp3"></audio> |
| the words of **shelley's** fragment | shelli's | shelley's | <audio controls preload="none" src="/audio/speech4/1089-134686-0005-shelleys.mp3"></audio> |
| **number ten** fresh nelly | numebet den | number den | <audio controls preload="none" src="/audio/speech4/1089-134686-0004-number-ten.mp3"></audio> |
| **hello bertie** any good | hellowberty | hello berty | <audio controls preload="none" src="/audio/speech4/1089-134686-0003-hello-bertie.mp3"></audio> |
| **carrots** … ladled out **in** thick peppered **flour fattened** sauce | carots … out and … flower faten | carrots … out and … flower fatten | <audio controls preload="none" src="/audio/speech4/1089-134686-0000-carrots.mp3"></audio> |

Audio: LibriSpeech (CC BY 4.0), utterances 1089-134686-0002, -0007, -0006, -0005, -0004, -0003 and -0000 (top to bottom).

The lexicon fixes spelling: "brothels", "reigned", "equation". It doesn't fix the errors Part 3 said would need context. "Out and thick" stays "out and thick", and "flower" stays "flower", because both are real words and the acoustic model is confident in them. "Den" is a real word too.

## Why the LM alone does nothing

A language model can only choose among candidates the beam offers. A misspelling like "brofels" comes from frames where the model was confident in "f". With outputs this sharp, a correctly spelled alternative is unlikely to survive in the beam. If the LM sees only non-word candidates, it gives them all low scores and has nothing better to pick. I didn't measure how often the correct word was in the beam, so this is the most likely explanation, not a proven one. Raising $\alpha$ only lets the LM push around the few word boundaries it can affect, which made WER worse.

A lexicon works differently. It's applied at every letter, not at the end of a word. A prefix "brof" isn't the start of any dictionary word, so it's dropped immediately, and "brot" survives even if the acoustic model gave it a lower score. The constraint reaches into the spelling, where this model makes its errors.

Two other factors probably matter:

- **Peaky CTC.** Models trained with CTC are known to produce spiky, overconfident outputs. Training with label smoothing, or decoding with a temperature above 1, would flatten them and give the LM more to choose from. I didn't try either here.
- **Data size.** With 100 hours, the acoustic model is weak on rare words. A model trained on 960 hours makes fewer spelling errors, so the LM's role shifts to the context errors that a lexicon can't fix.

## Takeaways

- Prefix beam search sums over all CTC paths for a text. On this model it helps only 0.2 points, because 76% of frames put more than 0.99 on one symbol.
- A word-level n-gram LM **without a lexicon** gave no gain, in flashlight and in my own decoder. The LM can't fix misspellings the beam never contains.
- **With a lexicon**, test-clean WER falls from 13.77% to 11.67% and test-other from 37.59% to 35.08%. Most of the gain comes from the lexicon; the LM weight adds a little.
- The full 4-gram beats the pruned 3-gram by only 0.07 points and is 45 times larger.
- The context errors Part 3 hoped an LM would fix ("out and thick", "flower") mostly remain: they're real words the model is confident in.

**Next:** [Part 5](/2026/02/01/speech-5-listen-attend-spell/) drops CTC for an attention-based encoder-decoder (Listen, Attend and Spell), which learns its own internal language model from the transcripts.

## References

1. Graves, A., et al. "Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks." ICML 2006.
2. Hannun, A. Y., et al. "First-Pass Large Vocabulary Continuous Speech Recognition using Bi-Directional Recurrent DNNs." 2014. [arXiv:1408.2873](https://arxiv.org/abs/1408.2873)
3. Amodei, D., et al. "Deep Speech 2: End-to-End Speech Recognition in English and Mandarin." ICML 2016. [arXiv:1512.02595](https://arxiv.org/abs/1512.02595)
4. Heafield, K. "KenLM: Faster and Smaller Language Model Queries." WMT 2011.
5. Panayotov, V., et al. "LibriSpeech: An ASR Corpus Based on Public Domain Audio Books." ICASSP 2015.
6. Kahn, J., et al. "Flashlight: Enabling Innovation in Tools for Machine Learning." ICML 2022. [arXiv:2201.12465](https://arxiv.org/abs/2201.12465)
7. Hannun, A. "Sequence Modeling with CTC." Distill, 2017. [distill.pub/2017/ctc](https://distill.pub/2017/ctc/)
