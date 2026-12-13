---
title: "Text-to-Speech, Part 2: The Text Front End, from Numbers to Phonemes"
date: 2026-03-01 10:00:00
mathjax: false
toc: true
tags:
  - machine-learning
  - speech
  - tts
  - nlp
  - pytorch
categories:
  - Machine Learning
---

[Part 1](/2026/02/15/tts-1-griffin-lim/) worked on the audio end of a TTS system. This post covers the other end. Before any model sees a sentence, a **text front end** has to answer two questions:

- **What words does it say?** "£1400" is said as words, not digits. Which words is a decision.
- **How is each word pronounced?** English spelling is a poor guide, and a TTS model trained on 24 hours of one speaker has heard only a small part of the vocabulary.

I built both pieces by hand and checked them against the data:

- a rule-based **normalizer**, scored against LJSpeech's own normalized transcripts;
- a small transformer **grapheme-to-phoneme (G2P)** model, trained on the CMU Pronouncing Dictionary.

The rules got 87% of sentences right. Most of the rest fail because the right reading depends on context. The G2P model gets 92% of phonemes right but only 70% of whole words.

<!-- more -->

## Why bother with a front end

End-to-end TTS models like Tacotron 2 can read raw characters, so why not skip this? Because of what happens on input the model never saw in training.

- **Digits.** LJSpeech's training text is already normalized: its transcripts say "eighteen eleven", never "1811". A model trained on it has never seen a digit. Given "1811", it has no learned sound for any of those characters.
- **Rare words.** A character model has to learn English spelling from the training text alone. LJSpeech has 14,132 distinct words, so names and technical terms are mostly out of reach. A phoneme input removes that problem: the model only has to learn to say about 40 sounds.

That's why TTS systems usually keep a front end, even when the acoustic model is a large neural network.

## Normalization: rules vs. LJSpeech

LJSpeech's `metadata.csv` has two text columns: the raw text from the source books and a normalized version that was read aloud. In 1,505 of the 13,100 clips they differ. Those pairs are a free test set for a normalizer.

My rules, in about 40 lines of Python:

- **Money:** "$12.50" → "twelve dollars and fifty cents", "£10,500" → "ten thousand five hundred pounds".
- **Ordinals:** "27th" → "twenty-seventh".
- **Four-digit numbers as years:** "1811" → "eighteen eleven", "1907" → "nineteen oh seven", "1800" → "eighteen hundred", and decades ("1840s" → "eighteen forties").
- **Other integers** as cardinals: "629" → "six hundred twenty-nine".
- **A dictionary of 18 abbreviations:** "Mr." → "mister", "Dr." → "doctor", "St." → "saint", and so on.

![Rule-based normalization against LJSpeech's normalized transcripts](/images/tts2/normalization.png)

On a strict string match the rules agree with LJSpeech on 1,219 of 1,505 sentences (81.0%). Ignoring case and punctuation, they agree on 1,313 (87.2%). I sorted the 192 that still differ:

| Cause | Sentences | Example (raw → LJSpeech) |
|---|---|---|
| LJSpeech leaves the abbreviation as written; my rules expand it | 42 | "Dr. Clark" stays "Dr. Clark" |
| The reading depends on context | 80 | "In 605" → "in six oh five" |
| A decimal point | 46 | "11.2 miles per hour" → "eleven point two miles per hour" |
| A regnal numeral | 24 | "George III." → "George the third" |

The first row is a difference in convention, not an error. LJSpeech's normalized column expands numbers but never abbreviations: "Mr." appears 224 times, "Dr." 54 and "St." 16, always as written, even though the reader said "mister", "doctor" and "saint". (I counted "Mr." and "mister" as equal in the loose match, so it isn't in the table.) A model trained on LJSpeech has to learn that "Dr." sounds like "doctor". A front end that expands it gives the model a spelling it has seen far less often, so for this voice the better rule is to leave abbreviations alone. Not counting this row, 150 sentences (10.0%) are real errors in my rules.

**Decimals and regnal numerals** are simple to add. A decimal point needs one more rule. "George III" needs a rule that says a Roman numeral after a king's name reads as "the third". But "I" after "Charles" is the same letter as the pronoun "I", so even this rule needs a list of names.

**Context is the real problem.** The same digits are read differently depending on what they mean:

| Raw text | LJSpeech reads it as | My rules read it as |
|---|---|---|
| In 605, Nabopolassar died | six oh five | six hundred five |
| for £1400 | fourteen hundred pounds | one thousand four hundred pounds |
| Post Office Box 2915 | two nine one five | two thousand nine hundred fifteen |
| contained 1308 prisoners | one thousand three hundred eight | thirteen oh eight |
| rifle serial number C2766 | C two seven six six | C2766 (left as is) |

Three-digit numbers in a passage about Babylon are years. A four-digit box number is read digit by digit. A four-digit prisoner count isn't a year, even though my rule assumes it is. The reference isn't even consistent with itself: in one sentence the same rifle's serial number is "C two seven six six", in another "C twenty-seven sixty-six".

No regular expression knows that "605" in a history of Babylon is a year. A rule system grows a long list of special cases, each one for a context. That's why newer systems treat normalization as a sequence-to-sequence problem, or let a language model do it. For a TTS front end the lesson is narrower: **the normalizer has to match the style the voice was trained on.** LJSpeech's reader said "eighteen eleven". If my front end feeds the model "one thousand eight hundred eleven", the model gets a phrase it has never heard spoken, even though the words are all correct.

## Pronunciation: the dictionary first

After normalization every token is a word. The next step is phonemes. The simplest method is a lookup in the CMU Pronouncing Dictionary (CMUdict): 135,166 lines, 124,926 distinct words, each spelled in ARPAbet phonemes with stress markers (0 unstressed, 1 primary, 2 secondary). For example, "speech" is `S P IY1 CH`.

How far does the dictionary get on LJSpeech's normalized text?

- 224,751 word tokens and 14,132 distinct words.
- **1,305 distinct words (9.2%) aren't in CMUdict**, but they're rare: 2,605 tokens, 1.2% of the text. Most are names from the source books ("Hosty", "Hidell", "Calcraft", "Mohrenschildt"), compounds ("roominghouse", "palmprint") and old words ("turnkeys", "misdemeanants").
- **41% of tokens have more than one pronunciation in CMUdict.** Most of these are function words with a full and a reduced form ("the" as `DH AH0` or `DH IY0`, "to" as `T UW1` or `T AH0`). The choice is about rhythm, not meaning.

A smaller set are true **homographs**: the spelling is the same but the word is different. LJSpeech has "present" 94 times, "close" 60, "wound" 34, "read" 29, "live" 27, "conduct" 27, "lead" 25 and "record" 25. "The wound was" and "wound the clock" need different pronunciations, and the dictionary can't tell which. A dictionary-based front end needs part-of-speech tagging or context rules for these. A character-input model has to learn them from the training audio.

## G2P: a model for words the dictionary doesn't have

For the 1.2% of tokens that aren't in the dictionary, and for any new word at run time, the front end needs a model that guesses pronunciation from spelling.

I trained a small encoder-decoder transformer, characters in and phonemes out:

- 256 dimensions, 3 encoder and 3 decoder layers, 4 attention heads: 5.6M parameters.
- Training set: 90% of CMUdict's words (112,434). Dev and test sets: 5% each (6,246 words), split by word so that test words were never seen.
- 30 epochs, AdamW with a one-cycle learning rate, label smoothing 0.1. Training took 22 minutes on the laptop GPU.
- Greedy decoding. A word with several pronunciations is scored against the closest one.

![G2P training curve](/images/tts2/g2p-training.png)

On the 6,246 test words:

| Metric | With stress | Stress ignored |
|---|---|---|
| Phoneme error rate | 7.9% | 6.0% |
| Words with at least one error | 30.0% | 24.8% |

A 92% phoneme accuracy sounds good, but **three words in ten come out with at least one error.** 17% of the wrong words are wrong only in their stress marks: "newfangled" with primary stress on "new" instead of "fan". Those errors still change how the word sounds.

Most of the remaining errors are names. CMUdict is full of surnames from many languages, and English spelling rules don't apply to them:

| Word | Model | CMUdict |
|---|---|---|
| croce | `K R OW1 S` | `K R OW1 CH IY0` |
| calabrese | `K AE2 L AH0 B R IY1 Z` | `K AA0 L AA0 B R EY1 Z IY0` |
| mazzei | `M AE1 Z IY0` | `M AA0 T S EY1 IY0` |
| jacque | `JH AE1 K` | `ZH EY1 K` |
| caste | `K EY1 S T` | `K AE1 S T` |

The model reads "calabrese" and "mazzei" as English words; the dictionary gives the Italian readings. Without knowing a name's origin, the model can't know which spelling rules apply. "Caste" shows that the model learned the general pattern well: "-aste" is usually `EY S T` (paste, taste, waste), but this word is an exception.

Longer words are harder, because each extra letter is another chance to be wrong:

![G2P word error by spelling length](/images/tts2/g2p-length.png)

### On LJSpeech's missing words

Here is what the model predicts for some of the most frequent LJSpeech words not in CMUdict:

| Word | Count | Prediction | Verdict |
|---|---|---|---|
| hosty | 45 | `HH OW1 S T IY0` | plausible |
| calcraft | 29 | `K AE1 L K R AE2 F T` | plausible |
| palmprint | 23 | `P AA1 M P R IH0 N T` | plausible |
| turnkeys | 20 | `T ER1 N K IY2 Z` | plausible |
| nebuchadnezzar | 28 | `N EH2 B AH0 SH AE1 D N EH0 Z ER0 Z` | wrong: "sh" for "k", and an extra Z at the end |
| courvoisier | 18 | `K UH0 R V W AA1` | wrong: stops after "courvwa" |
| fpcc | 10 | `EH2 F S IY2 S IY1` | wrong: spells F, C, C and drops the P |

The compounds come out well, because each half is a common English word. The long name, the French name and the acronym don't. In a real system each of these would get its own fix: a pronunciation added to a custom lexicon, or a rule that spells all-capital acronyms letter by letter. A G2P model reduces how many words need hand fixes. It doesn't make the list empty.

## What this means for the TTS model

Normalization isn't optional. A model trained on normalized text and fed raw text will meet characters it has never seen.

Phoneme input is a trade-off:

- **With phonemes:** the acoustic model doesn't have to learn spelling, and pronunciation can be fixed in a lexicon without retraining. The cost is G2P errors (30% of unseen words wrong) and homographs.
- **With characters:** the model learns spelling and homographs from the audio itself, but only for spellings it has seen. LJSpeech covers 14,132 words.

The Tacotron 2 model in Part 3 reads characters, as in the original paper. For the LJSpeech test sentences that's fine: they're normalized and the vocabulary is the same. The front end matters when the text comes from somewhere else.

## Takeaways

- LJSpeech's two transcript columns are a free test set for a normalizer. Simple rules (money, ordinals, years, cardinals, 18 abbreviations) match 87.2% of 1,505 sentences, ignoring case and punctuation.
- 42 of the 192 mismatches are abbreviations that LJSpeech leaves as written. Of the real errors, decimals (46) and regnal numerals (24) are easy to fix. The hard ones (80) depend on context: "605" as a year, a box number read digit by digit, "£1400" as "fourteen hundred pounds".
- The normalizer has to match the training data's reading style, not just produce correct words.
- CMUdict covers all but 1.2% of LJSpeech's word tokens. But 41% of tokens have more than one pronunciation, mostly reduced function words plus some true homographs ("wound", "lead", "read").
- A 5.6M-parameter transformer G2P gets 7.9% phoneme error rate but 30% word error rate on unseen words. 17% of its wrong words are stress errors; most of the rest are names whose spelling rules come from other languages.

**Next:** [Part 3](/2026/03/22/tts-3-tacotron-2/) trains Tacotron 2 on LJSpeech: attention-based alignment between characters and mel frames, and what happens when that alignment fails.

## References

1. Ito, K., and Johnson, L. "The LJ Speech Dataset." 2017. [keithito.com/LJ-Speech-Dataset](https://keithito.com/LJ-Speech-Dataset/)
2. Carnegie Mellon University. "The CMU Pronouncing Dictionary." [github.com/cmusphinx/cmudict](https://github.com/cmusphinx/cmudict)
3. Sproat, R., et al. "Normalization of Non-Standard Words." Computer Speech & Language, 2001.
4. Ebden, P., and Sproat, R. "The Kestrel TTS Text Normalization System." Natural Language Engineering, 2015.
5. Yolchuyeva, S., Németh, G., and Gyires-Tóth, B. "Transformer Based Grapheme-to-Phoneme Conversion." Interspeech 2019. [arXiv:2004.06338](https://arxiv.org/abs/2004.06338)
6. Shen, J., et al. "Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram Predictions" (Tacotron 2). ICASSP 2018. [arXiv:1712.05884](https://arxiv.org/abs/1712.05884)
