# ruSyntax

![ruSyntax](img/rusyntax.svg)

**ruSyntax** is a dependency parser of Russian: a Rust core with a Python API. For every word of a sentence the parser finds its head and the relation between them in the [Universal Dependencies](https://universaldependencies.org/) annotation. The [anySeg](https://github.com/SergeyShk/anySeg) segmenter splits the text into sentences and words, the [ruMorph](https://github.com/SergeyShk/ruMorph) morphological analyzer gives the lemmas, parts of speech and features.

## Features

<div class="grid cards" markdown>

-   :material-file-tree:{ .lg .middle } __Parser__

    ---

    The head and the relation of every word of a text, of an anySeg document or of a sentence with its tags; many sentences at once, the probabilities of the heads and the relations, threads without the GIL

    [:octicons-arrow-right-24: Parser](parser.md)

-   :material-console:{ .lg .middle } __Command line__

    ---

    The `rusyntax` command: CoNLL-U from text or from CoNLL-U with lemmas, parts of speech and features, files and streams by paragraphs

    [:octicons-arrow-right-24: The rusyntax command](cli.md)

-   :material-graph-outline:{ .lg .middle } __Model__

    ---

    A BiLSTM over the words and their ruMorph lemmas and tags, biaffine heads and a tree with one root, trained on the UD treebanks Taiga, GSD and Poetry; 4.3 MB built into the package

    [:octicons-arrow-right-24: Model](model.md)

-   :material-speedometer:{ .lg .middle } __Comparison__

    ---

    Quality, speed and memory compared with spaCy, Stanza, Slovnet and UDPipe

    [:octicons-arrow-right-24: Comparison](comparison.md)

</div>

## How it works { #how }

A sentence goes through three steps: the anySeg segmenter splits the text into words, the ruMorph morphological analyzer gives every word its lemma, part of speech and features - case, number, gender - and ruSyntax uses the words and their analyses to find which word every word depends on and how: the subject depends on the predicate, a modifier on the word it modifies, a preposition on the word it belongs to.

![How ruSyntax parses a sentence: the text, the words, the parts of speech and cases, the dependency tree](img/pipeline.en.svg)

## Installation

Python 3.11 or newer is required.

``` bash
pip install rusyntax
```

Prebuilt wheels and building from source are described on the [Installation](installation.md) page.

## Quick start

=== "Code"

    ``` python
    from rusyntax import Parser

    parser = Parser()
    document = parser.parse_text("Мама мыла раму.")
    [(word.form, word.head, word.deprel) for word in document.words]
    ```

=== "Result"

    ```
    [('Мама', 2, 'nsubj'), ('мыла', 0, 'root'), ('раму', 2, 'obj'), ('.', 2, 'punct')]
    ```

The head is the number of a word in the sentence starting from 1, and the root has 0; the word with this number is `word.sentence.words[word.head - 1]`. The methods of the parser are on the [Parser](parser.md) page, and the [rusyntax command](cli.md) parses files and streams into CoNLL-U:

``` bash
rusyntax text.txt > parsed.conllu
```
