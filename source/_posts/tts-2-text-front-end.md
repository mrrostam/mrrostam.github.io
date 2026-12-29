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

My text normalizer turned "contained 1308 prisoners" into "contained thirteen oh eight prisoners". I'd taught it to read four-digit numbers as years, which works well on dates and badly on prison populations.

[Part 1](/2026/02/15/tts-1-griffin-lim/) dealt with the audio end of a TTS system. This post is about the other end, the **text front end**, which has to decide what words a sentence actually says ("£1400" is fourteen hundred pounds or one thousand four hundred pounds) and how each word is pronounced. I built a rule-based normalizer and scored it against LJSpeech's own transcripts, then trained a small transformer to guess pronunciations for words that aren't in the dictionary.

<!-- more -->

## Why Tacotron needs help with numbers

End-to-end models like Tacotron 2 can read raw characters, so why have a front end at all? Because LJSpeech's training text is already normalized. Its transcripts say "eighteen eleven", never "1811". A model trained on it has never seen a digit, so given "1811" it has no learned sound for any of those characters.

Spelling is the second problem. A character model has to learn English spelling from the training text alone, and LJSpeech has 14,132 distinct words. Names and technical terms it never saw are unreliable. Feeding the model phonemes instead (about 40 sounds) hands that problem to the front end, which then has to get pronunciation right.

## Testing 40 lines of Python against LJSpeech

LJSpeech's `metadata.csv` has two text columns: the raw text from the source books, and a normalized version matching what was read aloud. In 1,505 of the 13,100 clips they differ. Those pairs are a free test set for a normalizer.

My rules cover money ("$12.50" → "twelve dollars and fifty cents"), ordinals ("27th" → "twenty-seventh"), decades ("1840s" → "eighteen forties"), years, other integers as cardinals ("629" → "six hundred twenty-nine"), and a dictionary of 18 abbreviations ("Mr." → "mister", "Dr." → "doctor"). The year rule is the interesting one:

```python
def year(n):
    if 2000 <= n <= 2009:
        return cardinal(n)                       # "two thousand five"
    hi, lo = divmod(n, 100)
    if lo == 0:
        return cardinal(hi) + " hundred"         # 1800 -> "eighteen hundred"
    return cardinal(hi) + " " + (("oh " + ONES[lo]) if lo < 10 else cardinal(lo))

# every four-digit number from 1000 to 2099 is treated as a year
t = re.sub(r"\b(1[0-9]{3}|20[0-9]{2})\b", lambda m: year(int(m[1])), t)
```

It gets "1811" → "eighteen eleven" and "1907" → "nineteen oh seven" right. It also produces "thirteen oh eight prisoners". A box number like 2915 falls outside the range and becomes "two thousand nine hundred fifteen".

I scored two ways. A strict string match agrees with LJSpeech on 1,219 of the 1,505 clips (81.0%). A loose match, which ignores case, punctuation and hyphens and treats "Mr."/"mister" and "Mrs."/"misess" as equal, agrees on 1,313 (87.2%). Both numbers only cover the clips whose two columns differ. They don't say how often the rules wrongly change the other 11,595 clips.

![Rule-based normalization against LJSpeech's normalized transcripts. The top bar is the loose match described above](/images/tts2/normalization.png)

## Where the rules break

I sorted the 192 loose mismatches into four groups.

42 involve abbreviations or "&". Many are a difference in convention: LJSpeech's normalized column expands numbers but leaves abbreviations as written. "Dr." appears 54 times and "St." 16 times, unexpanded, even though the reader said "doctor" and "saint". A model trained on LJSpeech learns that "Dr." sounds like "doctor", so for this voice the better rule is to leave abbreviations alone. The "&" cases are different: LJSpeech writes "and", and my rules don't expand "&" at all, so those are my rules' fault. (The figure's label lumps them in with the abbreviations.) The other 150 clips (10.0%) differ for reasons that have nothing to do with abbreviations.

46 involve a decimal point ("11.2 miles per hour" → "eleven point two") and 24 a regnal numeral ("George III." → "George the third"). Both need one more rule each, though the regnal rule needs a list of names, since "I" after "Charles" is the same letter as the pronoun.

The largest group, 80, depends on context:

| Raw text | LJSpeech reads it as | My rules read it as |
|---|---|---|
| In 605, Nabopolassar died | six oh five | six hundred five |
| for £1400 | fourteen hundred pounds | one thousand four hundred pounds |
| Post Office Box 2915 | two nine one five | two thousand nine hundred fifteen |
| contained 1308 prisoners | one thousand three hundred eight | thirteen oh eight |
| rifle serial number C2766 | C two seven six six | C2766 (left as is) |

My rules treat every three-digit number as a quantity, so the Babylonian dates come out wrong. Some of these aren't errors in any absolute sense: "one thousand four hundred pounds" is a correct reading, just not the one in the recording. The reference isn't even consistent with itself. In one sentence the rifle's serial number is "C two seven six six", in another "C twenty-seven sixty-six".

What matters for TTS is narrower than correctness. The normalizer has to match the style the voice was trained on. LJSpeech's reader said "eighteen eleven". If my front end feeds the model "one thousand eight hundred eleven", the model gets a phrase it has never heard spoken, even though every word is right.

## How far does a pronunciation dictionary get?

For the pronunciation experiment I used LJSpeech's normalized transcripts. The simplest way to get phonemes is a lookup in the CMU Pronouncing Dictionary (CMUdict), which has 124,926 distinct words spelled in ARPAbet with stress markers. "speech" is `S P IY1 CH`, where the 1 marks primary stress.

Splitting LJSpeech's text into lowercase words (letters and apostrophes), I get 224,751 tokens and 14,132 distinct words. 1,305 of those distinct words (9.2%) aren't in CMUdict, but they're rare: 2,605 tokens, 1.2% of the text. Most are names from the source books ("Hosty", "Hidell", "Calcraft"), compounds ("roominghouse", "palmprint") and old words ("turnkeys", "misdemeanants"). So the dictionary covers almost everything by frequency.

The harder issue is that 41% of tokens have more than one pronunciation in CMUdict. Most are function words with a full and a reduced form ("the" as `DH AH0` or `DH IY0`), where the choice is about rhythm. A smaller set are true homographs. "The wound was deep" and "he wound the clock" need different pronunciations, and the dictionary can't tell which. A dictionary-based front end needs part-of-speech tagging or context rules for these. A character-input model has to learn them from the audio.

## Guessing the missing pronunciations

For the 1.2% of tokens outside the dictionary, and for any new word at run time, the front end needs a grapheme-to-phoneme (G2P) model. I trained a small encoder-decoder transformer, characters in and phonemes out: 256 dimensions, 3 encoder and 3 decoder layers, 5.6M parameters. It trained for 30 epochs on 90% of CMUdict's words (112,434), which took 22 minutes on the laptop GPU. The dev and test sets are 5% each (6,246 words), split by word so test words were never seen. Decoding is greedy, and a word with several pronunciations is scored against the closest one.

On the 6,246 test words:

| Metric | With stress | Stress ignored |
|---|---|---|
| Phoneme error rate | 7.9% | 6.0% |
| Words with at least one error | 30.0% | 24.8% |

A 7.9% phoneme error rate sounds fine until you look per word: 30% of test words have at least one wrong phoneme or stress mark. 17% of the wrong words are wrong only in stress, like "newfangled" with primary stress on "new" instead of "fan". That still changes how the word sounds.

Names were a recurring failure in the errors I looked at. CMUdict is full of surnames from many languages, and English spelling rules don't apply to them:

| Word | Model | CMUdict |
|---|---|---|
| calabrese | `K AE2 L AH0 B R IY1 Z` | `K AA0 L AA0 B R EY1 Z IY0` |
| caste | `K EY1 S T` | `K AE1 S T` |

The model reads "calabrese" as an English word, and the dictionary gives the Italian reading. "Caste" shows the model learned the general pattern well: "-aste" is usually `EY S T` (paste, taste, waste), and this word is an exception.

Here's what it predicts for some of the most frequent LJSpeech words missing from CMUdict. These are my judgments, not a scored evaluation:

| Word | Count | Prediction | Verdict |
|---|---|---|---|
| palmprint | 23 | `P AA1 M P R IH0 N T` | plausible |
| nebuchadnezzar | 28 | `N EH2 B AH0 SH AE1 D N EH0 Z ER0 Z` | wrong: "sh" for "k", and an extra Z at the end |
| courvoisier | 18 | `K UH0 R V W AA1` | wrong: stops after "courvwa" |
| fpcc | 10 | `EH2 F S IY2 S IY1` | wrong: spells F, C, C and drops the P |

The compound works because both halves are common English words. For the rest I'd add Nebuchadnezzar and Courvoisier to a custom lexicon and spell out initialisms like FPCC (a blanket all-caps rule would mangle NASA, so it needs care too). Also note the 30% figure was measured on held-out CMUdict entries. LJSpeech's real missing words are mostly unusual names, and the model probably does worse on those.

## Why I'm using characters in Part 3

Phonemes take spelling off the acoustic model's plate and let you fix a pronunciation in a lexicon without retraining. The cost is G2P errors and homographs. Characters let the model learn spelling and homographs from the audio, but unfamiliar spellings are less reliable.

The Tacotron 2 model in Part 3 reads LJSpeech's normalized characters, as in the original paper. That keeps my G2P errors out of the experiment, and since the test sentences come from the same corpus with the same normalization, digits never show up. The front end starts to matter when the text comes from somewhere else.

That leaves a different problem. *"The various wards were all about eleven feet in height,"* is 55 characters, and its recording is 294 mel frames. Nothing in the dataset says which frames belong to which character. In [Part 3](/2026/03/22/tts-3-tacotron-2/) I train Tacotron 2 and watch it learn that alignment, and look at what happens when the alignment fails.

## References

1. Ito, K., and Johnson, L. "The LJ Speech Dataset." 2017. [keithito.com/LJ-Speech-Dataset](https://keithito.com/LJ-Speech-Dataset/)
2. Carnegie Mellon University. "The CMU Pronouncing Dictionary." [github.com/cmusphinx/cmudict](https://github.com/cmusphinx/cmudict)
3. Sproat, R., et al. "Normalization of Non-Standard Words." Computer Speech & Language, 2001.
4. Ebden, P., and Sproat, R. "The Kestrel TTS Text Normalization System." Natural Language Engineering, 2015.
5. Yolchuyeva, S., Németh, G., and Gyires-Tóth, B. "Transformer Based Grapheme-to-Phoneme Conversion." Interspeech 2019. [arXiv:2004.06338](https://arxiv.org/abs/2004.06338)
6. Shen, J., et al. "Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram Predictions" (Tacotron 2). ICASSP 2018. [arXiv:1712.05884](https://arxiv.org/abs/1712.05884)
