# Model

The package model is built into the extension module: no weights file is needed, and `Parser()` loads it in 7 ms. Quality and speed compared with other parsers are on the [Comparison](performance.md) page.

## Architecture { #architecture }

- **Word input** - the form (the 20 thousand most frequent forms of the training data; in plain writing, as ruMorph reads it - without stress marks and invisible characters; lowercase, «ё» as «е»; other forms are unknown), the lemma (the 10 thousand most frequent lemmas, written as the form), the endings of 1 to 4 letters with a word-start mark, and the UD part of speech and features from ruMorph.
- **Encoder** - a bidirectional LSTM, two layers of 128 per direction: every word sees the whole sentence.
- **Heads** - a biaffine score of every pair «word - head candidate» and the tree with the highest sum of scores and one root (the Chu - Liu - Edmonds algorithm), so non-projective trees are possible too.
- **Relations** - a linear score of the pair «dependent - head» over 53 UD relations with subtypes.
- **Weights** - 3.2 million parameters, matrices in int8 by rows with a scale per row; the file is 4.3 MB with the vocabularies of forms, lemmas and endings. Quantization does not change the quality: on dev the difference from float32 weights is at most 0.05 LAS.

![The architecture of the model: word input, BiLSTM, the head and relation layers, the tree](img/model.en.svg)

The lemma, part of speech and features come from the morphological analyzer, so the model is small and fast: with the ruMorph tags a two-layer LSTM of 128 parses almost as accurately as a three-layer LSTM of 400 without tags, with ten times less computation.

## Choosing the head { #heads }

For every word the model scores every word of the sentence and the root as a head candidate - the biaffine score `s(i, j)` - and turns the scores of the row into probabilities. In «Я видел девочку с биноклем» («I saw the girl with binoculars») the word «биноклем» has two plausible candidates: «видел» (the binoculars are the instrument, 0.62) and «девочку» (the girl has the binoculars, 0.38); for the other words the choice is clear. The tree is built from these choices: if the best heads already form a tree with one root, it is taken, otherwise the Chu - Liu - Edmonds algorithm finds the tree with the highest sum of log probabilities. The numbers in the picture come from the forward pass of the package model (`scripts/figures.py`).

![Head probabilities in «Я видел девочку с биноклем.»: a row is a word, a column is a candidate](img/heads.en.svg)

## Training { #training }

The model is trained on the training parts of the treebanks [UD_Russian-Taiga](https://github.com/UniversalDependencies/UD_Russian-Taiga), [UD_Russian-GSD](https://github.com/UniversalDependencies/UD_Russian-GSD) and [UD_Russian-Poetry](https://github.com/UniversalDependencies/UD_Russian-Poetry) of the UD 2.19 release - 1.85 million words of blogs, social media, reviews, Wikipedia, educational and popular science texts, children's literature, news and poetry. [UD_Russian-SynTagRus](https://github.com/UniversalDependencies/UD_Russian-SynTagRus) is distributed under the CC BY-NC-SA 4.0 license, which forbids commercial use, and is not part of the training: the model is only tested on it. The lemmas, parts of speech and features of the training words are given by ruMorph 0.8 in context - so the model learns on the tags of the same analyzer the user has, not on the gold ones. The training parts of Taiga, GSD and Poetry are part of the training of ruMorph too, and on Taiga and Poetry its tags there are notably more accurate than on new text: the part of speech and features together are right for 93.9 % of the words of Taiga train against 90.1 % of dev (for GSD the gap is small). So for an ambiguous word of Taiga and Poetry train the next ruMorph analysis with other tags is taken with probability 9 % and 4 %: the tags of train become as accurate as on dev. This raises LAS on dev by 0.09 on gold tokens and 0.14 on raw text on average over five runs - less than the spread between runs. Every feature of a word is dropped in training with probability 10 %, so that the model does not depend on complete features: with only the gender and the tense of verbs left, LAS on Taiga dev falls by 0.4 points, and by 1.9 to 3.8 without the dropping, depending on the seed. Like the form, the lemma is replaced by the unknown one in training with probability 25 %: the model learns to parse both a word without a lemma and a word whose lemma is not among the 10 thousand frequent ones. The training point is chosen by the mean LAS of the development parts of Taiga and GSD.

`make model` reproduces the training: `scripts/export_ud.py` downloads the treebanks and checks their SHA-256, `scripts/train.py` with pinned package versions (`scripts/train.py.lock`) trains the model - about 50 minutes on an Apple M3 Pro (MPS) - and writes the weights to `data/ru-syntax.bin`. On MPS and GPU training is non-deterministic: a rerun gives close but not the same weights. Together with the weights it writes `data/check.conllu` - the parse of 300 sentences by the same model in PyTorch: a test of the crate checks the Rust forward pass against it.

## Custom model { #custom }

`Parser(path)` loads a model from a file of the ruSyntax format - for example, one trained by `scripts/train.py` on other data. The file is checked on loading: the signature, the format version, the checksum and the sizes of all weights. Format 2 has the lemma table; a model of format 1 (ruSyntax 0.1-0.2) does not load: train it again with `scripts/train.py` of this version. How the model was trained is in `parser.sources`, its relations in `parser.relations`.

## License { #license }

The model is trained on data under the CC BY-SA 4.0 license and is distributed under it too ([LICENSE-MODEL.txt](https://github.com/SergeyShk/ruSyntax/blob/master/LICENSE-MODEL.txt)); the ruSyntax code is under the MIT license.
