# ruSyntax

![ruSyntax](img/rusyntax.svg)

**ruSyntax** - синтаксический анализатор русского языка: ядро на Rust и API для Python. Для каждого слова предложения анализатор находит вершину и тип синтаксической связи в разметке [Universal Dependencies](https://universaldependencies.org/). Текст делит на предложения и слова сегментатор [anySeg](https://github.com/SergeyShk/anySeg), леммы, части речи и признаки ставит морфологический анализатор [ruMorph](https://github.com/SergeyShk/ruMorph).

## Возможности

<div class="grid cards" markdown>

-   :material-file-tree:{ .lg .middle } __Анализатор__

    ---

    Вершина и тип связи каждого слова текста, документа anySeg или предложения со своими тегами; много предложений сразу, вероятности вершин и связей, потоки без GIL

    [:octicons-arrow-right-24: Анализатор](parser.md)

-   :material-console:{ .lg .middle } __Командная строка__

    ---

    Команда `rusyntax`: CoNLL-U из текста или из CoNLL-U с леммами, частями речи и признаками, файлы и потоки по абзацам

    [:octicons-arrow-right-24: Команда rusyntax](cli.md)

-   :material-graph-outline:{ .lg .middle } __Модель__

    ---

    BiLSTM над словами, леммами и тегами ruMorph, биаффинная оценка вершин и дерево с одним корнем, обучена на трибанках UD Taiga, GSD и Poetry; 4,3 МБ внутри пакета

    [:octicons-arrow-right-24: Модель](model.md)

-   :material-speedometer:{ .lg .middle } __Сравнение__

    ---

    Качество, скорость и память в сравнении со spaCy, Stanza, Slovnet и UDPipe

    [:octicons-arrow-right-24: Сравнение](comparison.md)

</div>

## Как это работает { #how }

Предложение проходит три шага: сегментатор anySeg делит текст на слова, морфологический анализатор ruMorph ставит каждому слову лемму, часть речи и признаки - падеж, число, род, - а ruSyntax по словам и их разбору находит, от какого слова зависит каждое и как: подлежащее зависит от сказуемого, определение - от определяемого слова, предлог - от слова, к которому он относится.

![Как ruSyntax разбирает предложение: текст, слова, части речи и падежи, дерево зависимостей](img/pipeline.svg)

## Установка

Требуется Python 3.11 или новее.

``` bash
pip install rusyntax
```

Готовые колеса и сборка из исходников описаны на странице [Установка](installation.md).

## Быстрый старт

=== "Код"

    ``` python
    from rusyntax import Parser

    parser = Parser()
    document = parser.parse_text("Мама мыла раму.")
    [(word.form, word.head, word.deprel) for word in document.words]
    ```

=== "Результат"

    ```
    [('Мама', 2, 'nsubj'), ('мыла', 0, 'root'), ('раму', 2, 'obj'), ('.', 2, 'punct')]
    ```

Вершина - номер слова в предложении с 1, у корня - 0; слово с этим номером - `word.sentence.words[word.head - 1]`. Методы анализатора описаны на странице [Анализатор](parser.md), а файлы и потоки разбирает в CoNLL-U [команда rusyntax](cli.md):

``` bash
rusyntax text.txt > parsed.conllu
```
