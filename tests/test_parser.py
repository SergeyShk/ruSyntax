import copy
import os
import pickle
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import weakref
import zlib
from pathlib import Path

import pytest
from anyseg import Document, Segmenter, read_conllu
from rumorph import Analyzer

from rusyntax import Parser

ROOT = Path(__file__).parents[1]
MODEL = ROOT / "data" / "ru-syntax.bin"
WORDS = ["Мама", "мыла", "раму", "."]
UPOS = ["NOUN", "VERB", "NOUN", "PUNCT"]
# Признаки, как их ставит ruMorph: с урезанными модель разбирает хуже и неустойчиво
FEATS = [
    "Animacy=Anim|Case=Nom|Gender=Fem|Number=Sing",
    "Aspect=Imp|Gender=Fem|Mood=Ind|Number=Sing|Tense=Past|VerbForm=Fin|Voice=Act",
    "Animacy=Inan|Case=Acc|Gender=Fem|Number=Sing",
    None,
]
LEMMAS = ["мама", "мыть", "рама", "."]


@pytest.fixture(scope="module")
def parser():
    return Parser()


def is_tree(relations):
    heads = [head for head, _ in relations]
    if heads.count(0) != 1 or any(not 0 <= head <= len(heads) for head in heads):
        return False
    for start in range(1, len(heads) + 1):
        node, steps = start, 0
        while node and steps <= len(heads):
            node, steps = heads[node - 1], steps + 1
        if node:
            return False
    return True


def test_parse(parser):
    relations = parser.parse(WORDS, UPOS, FEATS)
    assert relations == [(2, "nsubj"), (0, "root"), (2, "obj"), (2, "punct")]
    assert all(deprel in parser.relations for _, deprel in relations)


def test_parse_empty_and_unknown_feats(parser):
    assert parser.parse([], [], []) == []
    relations = parser.parse(["Ёжик", "", "zzz"], ["NOUN", "X", "X"], ["Bar=Baz", "", "_"])
    assert is_tree(relations)


def test_parse_feats_mapping(parser):
    expected = parser.parse(WORDS, UPOS, FEATS)
    # Те же признаки словарем, ключи в обратном порядке: запись упорядочивается
    feats = [
        dict(reversed([pair.split("=") for pair in text.split("|")])) if text else {}
        for text in FEATS
    ]
    assert list(feats[0]) == ["Number", "Gender", "Case", "Animacy"]
    assert parser.parse(WORDS, UPOS, feats) == expected
    with pytest.raises(TypeError, match="у слова 0 признаки и их значения должны быть строками"):
        parser.parse(["Мама"], ["NOUN"], [{"Case": 1}])
    with pytest.raises(
        TypeError, match="элемент 0 должен быть строкой, словарем или None, а не int"
    ):
        parser.parse(["Мама"], ["NOUN"], [5])


def test_parse_rumorph_analyses(parser):
    # Готовые слова: леммы и теги ruMorph с контекстом, признаки - словарем
    words = ["Кошка", "спала", "на", "крыльце", "."]
    best = [analyses[0] for analyses in Analyzer().analyze_sentence(words)]
    relations = parser.parse(
        words, [a.pos for a in best], [a.feats for a in best], [a.lemma for a in best]
    )
    document = parser.parse_text("Кошка спала на крыльце.")
    assert relations == list(zip(document.column("head"), document.column("deprel"), strict=True))


def test_parse_lemmas(parser):
    with_lemmas = parser.parse(WORDS, UPOS, FEATS, LEMMAS, probs=True)
    without = parser.parse(WORDS, UPOS, FEATS, probs=True)
    # Лемма доходит до модели: вероятности другие
    assert with_lemmas != without
    assert parser.parse(WORDS, UPOS, FEATS, lemmas=LEMMAS, probs=True) == with_lemmas
    assert parser.parse(WORDS, UPOS, FEATS, (x for x in LEMMAS), probs=True) == with_lemmas
    # None - без леммы, как незнакомая модели лемма
    assert parser.parse(WORDS, UPOS, FEATS, None, probs=True) == without
    assert parser.parse(WORDS, UPOS, FEATS, [None] * 4, probs=True) == without
    assert parser.parse(WORDS, UPOS, FEATS, ["ъъъ"] * 4, probs=True) == without
    # Лемма читается, как форма: регистр, «ё» и знаки ударения не важны
    marked = ["Ма\N{COMBINING ACUTE ACCENT}ма", "МЫТЬ", "рама", "."]
    assert parser.parse(WORDS, UPOS, FEATS, marked, probs=True) == with_lemmas
    mixed = parser.parse(WORDS, UPOS, FEATS, ["мама", None, "рама", None], probs=True)
    assert mixed not in (with_lemmas, without)
    assert parser.parse([], [], [], []) == []


def test_mention_is_not_root(parser):
    # Упоминание в начале - обращение к сказуемому, даже если модель сделала его корнем: корень - другое
    # слово, знаки и символы упоминания - нового корня, кроме знака сразу после него (он - при обращении);
    # без других слов, с одним символом, упоминание - корень
    words = parser.parse_text("@ivan, да!").words
    assert [(w.head, w.deprel) for w in words] == [
        (3, "vocative"),
        (1, "punct"),
        (0, "root"),
        (3, "punct"),
    ]
    # Знак перед вторым упоминанием сочинения - при нем, а не при обращении
    words = parser.parse_text("@ivan, @petr, привет!").words
    assert [(w.head, w.deprel) for w in words][:3] == [(5, "vocative"), (3, "punct"), (1, "conj")]
    assert parser.parse_text("@ivan 😘").words[0].head == 0
    # Символ, который висел на упоминании-корне, тоже переходит к новому корню
    words = ["@screened-136", "ага", "😊👍"]
    assert parser.parse(words, ["X", "INTJ", "SYM"], ["_"] * 3) == [
        (2, "vocative"),
        (0, "root"),
        (2, "discourse"),
    ]


def test_root_relation_only_at_root(parser):
    for text in ["!!! ??? ... --- *** +++", "Мама мыла раму."]:
        document = parser.parse_text(text)
        heads, deprels = document.column("head"), document.column("deprel")
        assert all(
            (head == 0) == (deprel == "root") for head, deprel in zip(heads, deprels, strict=True)
        )


def test_long_sentence(parser):
    # Предложение длиннее 1024 слов: вершина ищется в окне, время растет линейно
    words = (["мама", "мыла", "раму", "а", "папа", "читал", "газету"] * 600)[:4000]
    upos = ["NOUN", "VERB", "NOUN", "CCONJ", "NOUN", "VERB", "NOUN"] * 600
    relations = parser.parse(words, upos[:4000], [None] * 4000)
    assert len(relations) == 4000
    assert is_tree(relations)


def test_parse_accepts_tuples_and_generators(parser):
    expected = parser.parse(WORDS, UPOS, FEATS)
    assert parser.parse(tuple(WORDS), (u for u in UPOS), FEATS) == expected


def test_parse_probs(parser):
    plain = parser.parse(WORDS, UPOS, FEATS)
    scored = parser.parse(WORDS, UPOS, FEATS, probs=True)
    assert [(head, deprel) for head, deprel, _, _ in scored] == plain
    for head, _, head_prob, deprel_prob in scored:
        assert isinstance(head_prob, float) and isinstance(deprel_prob, float)
        assert 0 < head_prob <= 1 and 0 < deprel_prob <= 1
        # У корня связь root - по правилу
        assert head != 0 or deprel_prob == 1
    assert parser.parse_many([(WORDS, UPOS, FEATS)] * 2, probs=True) == [scored, scored]
    assert parser.parse([], [], [], probs=True) == []
    # Сомнительная вершина: «с биноклем» - к «видел» или к «девочку»
    words = ["Я", "видел", "девочку", "с", "биноклем"]
    upos = ["PRON", "VERB", "NOUN", "ADP", "NOUN"]
    feats = ["Case=Nom", "Tense=Past", "Case=Acc", None, "Case=Ins"]
    assert parser.parse(words, upos, feats, probs=True)[4][2] < 0.9


def test_probs_type(parser):
    for value in (1, "yes"):
        name = type(value).__name__
        with pytest.raises(TypeError, match=f"Параметр probs должен быть bool, а не {name}"):
            parser.parse(WORDS, UPOS, FEATS, probs=value)
        with pytest.raises(TypeError, match="Параметр probs должен быть bool"):
            parser.parse_many([(WORDS, UPOS, FEATS)], probs=value)
    assert parser.parse(WORDS, UPOS, FEATS, probs=False) == parser.parse(WORDS, UPOS, FEATS)
    document = parser.parse_text("Мама мыла раму.")
    for value in (1, "yes"):
        with pytest.raises(TypeError, match="Параметр probs должен быть bool"):
            parser.annotate(document, probs=value)
        with pytest.raises(TypeError, match="Параметр probs должен быть bool"):
            parser.parse_text("Мама мыла раму.", probs=value)


def test_parse_many_matches_parse(parser):
    sentences = [
        (WORDS, UPOS, FEATS),
        ([], [], []),
        (["Спасибо", "!"], ["INTJ", "PUNCT"], ["_", "_"], ["спасибо", "!"]),
        (["дом"] * 40, ["NOUN"] * 40, ["Case=Nom"] * 40, None),
        (WORDS, UPOS, FEATS, LEMMAS),
    ]
    many = parser.parse_many(sentences, probs=True)
    assert many == [parser.parse(*sentence, probs=True) for sentence in sentences]
    assert many[0] != many[4]
    many = parser.parse_many(sentences)
    assert parser.parse_many([]) == []
    assert parser.parse_many(iter(sentences[:1])) == many[:1]


@pytest.mark.parametrize(
    ("args", "error", "message"),
    [
        (("Мама мыла", ["NOUN"], ["_"]), TypeError, "не строка"),
        ((["Мама"], ["NOUN", "VERB"], ["_"]), ValueError, "слов 1, частей речи 2"),
        (([1], ["NOUN"], ["_"]), TypeError, "элемент 0 должен быть строкой, а не int"),
        ((["Мама"], [None], ["_"]), TypeError, "должен быть строкой, а не NoneType"),
        ((5, [], []), TypeError, "ожидается набор строк, а не int"),
        ((["Мама"], ["noun"], ["_"]), ValueError, "неизвестная часть речи 'noun' у слова 0"),
        (
            (["Мама", "-"], ["NOUN", "PNCT"], ["_", "_"]),
            ValueError,
            "'PNCT' у слова 1: ожидается одна из 17",
        ),
        ((["Мама"], [""], ["_"]), ValueError, "неизвестная часть речи '' у слова 0"),
        ((["Мама"], ["NOUN"], ["_"], ["мама", "рама"]), ValueError, "слов 1, лемм 2"),
        ((["Мама"], ["NOUN"], ["_"], "мама"), TypeError, "lemmas: .*а не строка"),
        ((["Мама"], ["NOUN"], ["_"], 5), TypeError, "lemmas: ожидается набор строк, а не int"),
        (
            (["Мама"], ["NOUN"], ["_"], [5]),
            TypeError,
            "lemmas: элемент 0 должен быть строкой или None, а не int",
        ),
    ],
)
def test_parse_errors(parser, args, error, message):
    with pytest.raises(error, match=message):
        parser.parse(*args)


@pytest.mark.parametrize(
    ("sentences", "error", "message"),
    [
        (5, TypeError, "Ожидается набор предложений, а не int"),
        (["abc"], TypeError, "Предложение 0 должно быть тройкой или четверкой, а не str"),
        ([(WORDS, UPOS)], ValueError, "получено элементов: 2"),
        ([(WORDS, UPOS, FEATS, LEMMAS, None)], ValueError, "получено элементов: 5"),
        ([(WORDS, UPOS, FEATS, LEMMAS[:2])], ValueError, "предложения 0 .*слов 4, лемм 2"),
        ([(WORDS, UPOS, FEATS[:2])], ValueError, "У каждого слова предложения 0 .*признаков 2"),
        (
            [(WORDS, UPOS, FEATS), (["Мама", "мыла"], ["NOUN", "verb"], ["_", "_"])],
            ValueError,
            "'verb' у слова 1 предложения 1:",
        ),
        (
            [(WORDS, UPOS, FEATS), (WORDS[:2], ["NOUN", None], FEATS[:2])],
            TypeError,
            "upos: элемент 1 предложения 1 должен быть строкой, а не NoneType",
        ),
        (
            [(WORDS, UPOS, FEATS), (WORDS[:2], UPOS[:2], [None, 0.5])],
            TypeError,
            "feats: элемент 1 предложения 1 должен быть строкой, словарем или None, а не float",
        ),
        (
            [(WORDS[:1], UPOS[:1], [{"Number": 1}])],
            TypeError,
            "у слова 0 предложения 0 признаки и их значения",
        ),
        (
            [(WORDS[:2], UPOS[:2], FEATS[:2], ["мама", 5])],
            TypeError,
            "lemmas: элемент 1 предложения 0 должен быть строкой или None, а не int",
        ),
        ([("Мама", ["NOUN"], ["_"])], TypeError, "words предложения 0: .*а не строка"),
        ([(5, ["NOUN"], ["_"])], TypeError, "words предложения 0: .*а не int"),
    ],
)
def test_parse_many_errors(parser, sentences, error, message):
    with pytest.raises(error, match=message):
        parser.parse_many(sentences)


def test_annotate(parser):
    document = Segmenter("ru").segment("Мама мыла раму. Спасибо!")
    Analyzer().annotate(document)
    parser.annotate(document)
    assert document.column("head") == [2, 0, 2, 2, 0, 1]
    assert document.column("deprel") == ["nsubj", "root", "obj", "punct", "root", "punct"]
    # Повторный разбор заменяет столбцы теми же значениями
    parser.annotate(document)
    assert document.column("head") == [2, 0, 2, 2, 0, 1]


def test_annotate_empty_document(parser):
    document = Segmenter("ru").segment("")
    parser.annotate(document)
    assert document.column("head") == []


def test_annotate_needs_morphology(parser):
    document = Segmenter("ru").segment("Мама мыла раму.")
    with pytest.raises(ValueError, match=r"rumorph\.Analyzer\(\)\.annotate"):
        parser.annotate(document)


@pytest.mark.parametrize(
    ("document", "message"),
    [
        ("Мама мыла раму.", "а не строка: текст разбирает parse_text"),
        (5, "Ожидается документ anySeg или объект с column, sentences и set_columns, а не int"),
    ],
)
def test_annotate_not_document(parser, document, message):
    with pytest.raises(TypeError, match=message):
        parser.annotate(document)


class Word:
    def __init__(self, index):
        self.index = index


class Sentence:
    def __init__(self, indices):
        self.words = [Word(i) for i in indices]


class FakeDocument:
    """Документ по протоколу anySeg: столбцы и предложения задаются явно"""

    def __init__(self, sentences, upos=None, lemmas=None):
        self.forms = ["Мама", "мыла", "раму", "."]
        self.upos = upos or UPOS
        self.lemmas = lemmas or LEMMAS
        self.sentences = sentences
        self.columns = {}

    def column(self, name):
        return {"form": self.forms, "lemma": self.lemmas, "upos": self.upos, "feats": FEATS}[name]

    def set_columns(self, **columns):
        self.columns = columns


def test_annotate_protocol(parser):
    document = FakeDocument([Sentence([0, 1]), Sentence([2, 3])])
    parser.annotate(document)
    assert set(document.columns) == {"head", "deprel"}
    assert len(document.columns["head"]) == 4


def test_annotate_lemmas(parser):
    # Леммы - из столбца lemma; без леммы (None, как у anySeg) - как у parse
    document = FakeDocument([Sentence([0, 1, 2, 3])])
    assert parser.annotate(document, probs=True) == [
        (head, deprel)
        for _, _, head, deprel in parser.parse(WORDS, UPOS, FEATS, LEMMAS, probs=True)
    ]
    document = FakeDocument([Sentence([0, 1, 2, 3])], lemmas=[None] * 4)
    assert parser.annotate(document, probs=True) == [
        (head, deprel) for _, _, head, deprel in parser.parse(WORDS, UPOS, FEATS, probs=True)
    ]


@pytest.mark.parametrize(
    "sentences",
    [
        [Sentence([0, 1]), Sentence([3])],
        [Sentence([0, 1])],
        [Sentence([1, 2, 3])],
        [Sentence([0, 1, 2, 3]), Sentence([4])],
    ],
)
def test_annotate_unordered(parser, sentences):
    with pytest.raises(ValueError, match="не идут подряд"):
        parser.annotate(FakeDocument(sentences))


def test_annotate_word_underscore(parser):
    # CoNLL-U пишет лемму слова `_` как отсутствие леммы: разбор - как у текста
    document = parser.parse_text("Кто такие _они_?")
    assert document.column("lemma")[2] == "_"
    (read,) = read_conllu(document.to_conllu())
    assert read.column("lemma")[2] is None
    assert parser.annotate(read, probs=True) == parser.annotate(document, probs=True)


def test_annotate_bad_types(parser):
    document = FakeDocument([Sentence([0, 1, 2, 3])])
    document.sentences[0].words[0].index = "0"
    with pytest.raises(TypeError, match="Номер слова должен быть целым числом, а не str"):
        parser.annotate(document)
    document = FakeDocument([Sentence([0, 1, 2, 3])], upos=["NOUN", 5, "NOUN", "PUNCT"])
    with pytest.raises(TypeError, match="upos: элемент 1"):
        parser.annotate(document)
    document = FakeDocument(5)
    with pytest.raises(TypeError, match="Предложения документа должны быть набором, а не int"):
        parser.annotate(document)
    document = FakeDocument([Sentence([0, 1, 2, 3])], lemmas=["мама", 5, "рама", "."])
    with pytest.raises(TypeError, match="lemma: элемент 1 должен быть строкой или None, а не int"):
        parser.annotate(document)


def test_annotate_bad_columns(parser):
    document = FakeDocument([Sentence([0, 1, 2, 3])], upos=["NOUN", "verb", "NOUN", "PUNCT"])
    with pytest.raises(ValueError, match="неизвестная часть речи 'verb' у слова 1"):
        parser.annotate(document)
    document = FakeDocument([Sentence([0, 1, 2, 3])], upos=["NOUN", "_", "NOUN", "PUNCT"])
    with pytest.raises(ValueError, match="у слова 1 нет части речи, а у других слов"):
        parser.annotate(document)
    document = FakeDocument([Sentence([0, 1, 2])], upos=["NOUN", "VERB", "NOUN"])
    with pytest.raises(ValueError, match="разной длины: form 4, lemma 4, upos 3, feats 4"):
        parser.annotate(document)
    document = FakeDocument([Sentence([0, 1, 2, 3])], lemmas=["мама"])
    with pytest.raises(ValueError, match="разной длины: form 4, lemma 1, upos 4, feats 4"):
        parser.annotate(document)


def test_surrogates(parser):
    # Непарный суррогат пропускают anySeg и ruMorph - значит, и разбор
    document = parser.parse_text("Мама \ud800 мыла раму.")
    assert len(document.column("head")) == len(document.column("form"))
    assert is_tree(parser.parse(["Мама", "\ud800"], ["NOUN", "X"], ["_", "_"]))


def test_annotate_generator_columns(parser):
    document = FakeDocument([Sentence([0, 1, 2, 3])])
    columns = {"form": WORDS, "lemma": LEMMAS, "upos": UPOS, "feats": FEATS}
    document.column = lambda name: iter(columns[name])
    parser.annotate(document)
    assert len(document.columns["head"]) == 4


class Index:
    """Целое по протоколу __index__, как numpy.int64"""

    def __init__(self, value):
        self.value = value

    def __index__(self):
        return self.value


def test_annotate_index_kinds(parser):
    document = FakeDocument([Sentence([0, 1, 2, 3])])
    document.sentences[0].words[0].index = Index(0)
    parser.annotate(document)
    assert len(document.columns["head"]) == 4
    for huge in (2**64, -(2**64), -1):
        document.sentences[0].words[0].index = huge
        with pytest.raises(ValueError, match="не идут подряд"):
            parser.annotate(document)


def test_annotate_probs(parser):
    # Вероятности слов документа - те же, что у parse_many по его предложениям
    document = Segmenter("ru").segment("Мама мыла раму. Спасибо!")
    Analyzer().annotate(document)
    assert parser.annotate(document) is None
    probs = parser.annotate(document, probs=True)
    assert document.column("head") == [2, 0, 2, 2, 0, 1]
    sentences = [
        (
            [word.form for word in sentence.words],
            [word.upos for word in sentence.words],
            [word.feats for word in sentence.words],
            [word.lemma for word in sentence.words],
        )
        for sentence in document.sentences
    ]
    scored = parser.parse_many(sentences, probs=True)
    assert probs == [(head, deprel) for sentence in scored for _, _, head, deprel in sentence]
    assert all(isinstance(value, float) for pair in probs for value in pair)
    assert parser.annotate(Segmenter("ru").segment(""), probs=True) == []


def test_parse_text(parser):
    document = parser.parse_text("Мама мыла раму.")
    assert isinstance(document, Document)
    assert [(w.form, w.upos, w.head, w.deprel) for w in document.words] == [
        ("Мама", "NOUN", 2, "nsubj"),
        ("мыла", "VERB", 0, "root"),
        ("раму", "NOUN", 2, "obj"),
        (".", "PUNCT", 2, "punct"),
    ]
    with pytest.raises(TypeError, match="Текст должен быть строкой, а не bytes"):
        parser.parse_text(b"text")
    scored, probs = parser.parse_text("Мама мыла раму.", probs=True)
    assert scored.to_conllu() == document.to_conllu()
    assert probs == parser.annotate(document, probs=True)
    assert parser.parse_text("Мама мыла раму.", probs=False).to_conllu() == document.to_conllu()


def test_marked_text_parses_as_plain(parser):
    # Знаки ударения, разложенная «й» (NFD), мягкий перенос и латинская «c» - та же форма для модели
    plain = "Мой дядя самых честных правил, когда не в шутку занемог, он уважать себя заставил."
    marked = (
        "Мои\N{COMBINING BREVE} дя\N{COMBINING ACUTE ACCENT}дя самых че\N{SOFT HYPHEN}стных"
        " пра\N{COMBINING ACUTE ACCENT}вил, когда не в шутку занемог, он уважать cебя заставил."
    )
    parses = [
        [(w.head, w.deprel) for w in parser.parse_text(text).words] for text in (plain, marked)
    ]
    assert parses[0] == parses[1]


def test_parse_text_with_own_tools(parser):
    text = "Звонил прапорщ. Петров."
    assert len(parser.parse_text(text).sentences) == 2
    segmenter = Segmenter("ru", abbreviations=["прапорщ."])
    document = parser.parse_text(text, segmenter=segmenter)
    assert len(document.sentences) == 1
    assert [word.head for word in document.words].count(0) == 1

    class Recording:
        # Анализатор с тем же annotate: parse_text зовет именно его
        def __init__(self):
            self.calls, self.analyzer = 0, Analyzer()

        def annotate(self, document):
            self.calls += 1
            self.analyzer.annotate(document)

    class Copying:
        # annotate не меняет данный документ, а возвращает разобранный
        def annotate(self, document):
            annotated = Segmenter("ru").segment("Кот спит.")
            Analyzer().annotate(annotated)
            return annotated

    document = parser.parse_text("Папа спал.", analyzer=Copying())
    assert document.column("form")[0] == "Кот"
    analyzer = Recording()
    assert parser.parse_text(text, analyzer=analyzer).words[0].upos == "VERB"
    assert analyzer.calls == 1
    parser.parse_text(text, segmenter=segmenter, analyzer=analyzer)
    assert analyzer.calls == 2
    with pytest.raises(
        TypeError, match=r"segmenter: ожидается сегментатор anySeg .*, а не Analyzer"
    ):
        parser.parse_text(text, segmenter=Analyzer())
    with pytest.raises(
        TypeError, match=r"analyzer: ожидается анализатор ruMorph .*, а не Segmenter"
    ):
        parser.parse_text(text, analyzer=segmenter)

    class Wrong:
        def segment(self, text):
            return text

        def annotate(self, document):
            return "готово"

    with pytest.raises(TypeError, match="segment должен вернуть документ anySeg, а не str"):
        parser.parse_text(text, segmenter=Wrong())
    with pytest.raises(
        TypeError, match="annotate должен вернуть документ anySeg или None, а не str"
    ):
        parser.parse_text(text, analyzer=Wrong())


def test_parse_text_makes_default_tools_once():
    # В новом процессе: свой анализатор не дает создать анализатор по умолчанию, свой сегментатор -
    # сегментатор; инструмент по умолчанию создается один раз и служит и следующим Parser
    script = """
import anyseg, rumorph
from rusyntax import Parser
text = "Кот спит."
segmenter, analyzer = anyseg.Segmenter("ru"), rumorph.Analyzer()
made = []
Segmenter, Analyzer = anyseg.Segmenter, rumorph.Analyzer
anyseg.Segmenter = lambda *args: made.append("segmenter") or Segmenter(*args)
rumorph.Analyzer = lambda *args: made.append("analyzer") or Analyzer(*args)
expected = Parser().parse_text(text, segmenter=segmenter, analyzer=analyzer).to_conllu()
assert Parser().parse_text(text, analyzer=analyzer).to_conllu() == expected
assert made == ["segmenter"], made
assert Parser().parse_text(text, segmenter=segmenter).to_conllu() == expected
assert made == ["segmenter", "analyzer"], made
for _ in range(3):
    assert Parser().parse_text(text).to_conllu() == expected
assert made == ["segmenter", "analyzer"], made
"""
    run = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", script], capture_output=True, check=False
    )
    assert run.returncode == 0, run.stderr.decode()


def test_model_from_path(tmp_path, parser):
    custom = Parser(MODEL)
    assert custom.path == MODEL
    assert repr(custom) == f"Parser({str(MODEL)!r})"
    assert custom.parse(WORDS, UPOS, FEATS) == parser.parse(WORDS, UPOS, FEATS)
    assert repr(parser) == "Parser()"
    assert parser.path is None


def test_relative_model_path(tmp_path, monkeypatch):
    shutil.copyfile(MODEL, tmp_path / "model.bin")
    monkeypatch.chdir(tmp_path)
    custom = Parser("model.bin")
    assert custom.path == Path.cwd() / "model.bin"
    data = pickle.dumps(custom)
    monkeypatch.chdir(tmp_path.parent)
    assert pickle.loads(data).path == custom.path


def test_changed_model_file_is_reloaded(tmp_path):
    model = tmp_path / "model.bin"
    shutil.copyfile(MODEL, model)
    first = Parser(model)
    model.write_bytes(b"not a model")
    with pytest.raises(ValueError, match="нет сигнатуры"):
        Parser(model)
    assert first.parse(WORDS, UPOS, FEATS)


@pytest.mark.parametrize(
    ("path", "error", "message"),
    [
        (5, TypeError, "Путь к модели должен быть строкой или os.PathLike, а не int"),
        (b"model.bin", TypeError, "а не bytes"),
        ("model\0.bin", ValueError, "нулевой символ"),
    ],
)
def test_model_path_errors(path, error, message):
    with pytest.raises(error, match=message):
        Parser(path)


def test_model_errors(tmp_path):
    missing = tmp_path / "нет.bin"
    with pytest.raises(FileNotFoundError, match="Нет файла модели") as error:
        Parser(missing)
    assert error.value.errno == 2
    assert error.value.filename == str(missing)
    damaged = tmp_path / "damaged.bin"
    data = bytearray(MODEL.read_bytes())
    data[-1] ^= 1
    damaged.write_bytes(bytes(data))
    with pytest.raises(ValueError, match=f"{re.escape(str(damaged))}: .*контрольная сумма"):
        Parser(damaged)
    other = tmp_path / "other.bin"
    other.write_bytes(b"not a model")
    with pytest.raises(ValueError, match="нет сигнатуры"):
        Parser(other)
    # Модель формата 1 (ruSyntax 0.1-0.2, без лемм) не читается
    old = tmp_path / "old.bin"
    data = bytearray(MODEL.read_bytes())
    data[8:12] = (1).to_bytes(4, "little")
    old.write_bytes(bytes(data))
    with pytest.raises(
        ValueError, match="версия формата 1, поддерживается 2: модель прежней версии ruSyntax"
    ):
        Parser(old)


def test_sources(parser):
    sources = parser.sources
    assert sources["ud"] == "r2.19"
    assert set(sources["treebanks"]) == {"UD_Russian-Taiga", "UD_Russian-GSD", "UD_Russian-Poetry"}
    assert sources["tags"].startswith("rumorph ")
    # Шум тегов train - по трибанкам, как в scripts/train.py
    assert set(sources["noise"]) == {"taiga", "poetry"}
    # Контрольная сумма - CRC32 файла после заголовка из 16 байт
    assert sources["crc32"] == f"{zlib.crc32(MODEL.read_bytes()[16:]):08x}"


def test_equality_and_weakref(tmp_path, parser):
    assert Parser() == parser
    assert hash(Parser()) == hash(parser)
    model = tmp_path / "model.bin"
    shutil.copyfile(MODEL, model)
    assert Parser(model) == Parser(model)
    assert hash(Parser(model)) == hash(Parser(model))
    assert Parser(model) != parser
    assert parser != "Parser()"
    assert pickle.loads(pickle.dumps(parser)) == parser
    assert weakref.ref(parser)() is parser
    # Другой путь к тому же файлу и символьная ссылка - та же модель
    (tmp_path / "x").mkdir()
    other = Parser(tmp_path / "x" / ".." / "model.bin")
    assert other == Parser(model) and hash(other) == hash(Parser(model))
    if sys.platform != "win32":
        (tmp_path / "link.bin").symlink_to(model)
        assert Parser(tmp_path / "link.bin") == Parser(model)
        os.link(model, tmp_path / "hard.bin")
        assert Parser(tmp_path / "hard.bin") == Parser(model)
    # Измененный файл - другая модель
    before = Parser(model)
    os.utime(model, (1, 1))
    assert Parser(model) != before


def test_rumorph_tags_match_training():
    # Модель обучена на тегах ruMorph версии из sources: теги установленного ruMorph должны совпадать
    sentences, words = [], []
    for line in [*(ROOT / "data" / "check.conllu").read_text(encoding="utf-8").splitlines(), ""]:
        if line:
            words.append(line.split("\t"))
        elif words:
            sentences.append(words)
            words = []
    analyzer = Analyzer()
    total = lemmas = upos = feats = 0
    for sentence in sentences:
        best = [
            analyses[0] for analyses in analyzer.analyze_sentence([word[1] for word in sentence])
        ]
        for word, analysis in zip(sentence, best, strict=True):
            total += 1
            lemmas += word[2] != analysis.lemma
            upos += word[3] != analysis.pos
            pairs = sorted(analysis.feats.items(), key=lambda pair: pair[0].lower())
            feats += word[5] != ("|".join(f"{name}={value}" for name, value in pairs) or "_")
    assert total > 4000
    assert lemmas <= total * 0.005, f"леммы расходятся у {lemmas} из {total} слов"
    assert upos <= total * 0.005, f"части речи расходятся у {upos} из {total} слов"
    assert feats <= total * 0.005, f"признаки расходятся у {feats} из {total} слов"


def test_pickle_and_copy(tmp_path, parser):
    assert copy.copy(parser) is parser
    assert copy.deepcopy(parser) is parser
    restored = pickle.loads(pickle.dumps(parser))
    assert restored.path is None
    assert restored.parse(WORDS, UPOS, FEATS) == parser.parse(WORDS, UPOS, FEATS)
    model = tmp_path / "model.bin"
    shutil.copyfile(MODEL, model)
    custom = pickle.loads(pickle.dumps(Parser(model)))
    assert custom.path == model
    # Путь сохраняется строкой: Path из Python 3.13 другие версии не читают
    assert custom.__reduce__() == (Parser, (str(model),))


def test_model_file_is_read_once(tmp_path):
    # Анализаторы одного неизменного файла делят модель, а последняя держится и без анализаторов
    model = tmp_path / "model.bin"
    shutil.copyfile(MODEL, model)
    state = model.stat()
    expected = Parser(model).parse(WORDS, UPOS, FEATS)
    model.write_bytes(bytes(state.st_size))
    os.utime(model, ns=(state.st_atime_ns, state.st_mtime_ns))
    assert Parser(model).parse(WORDS, UPOS, FEATS) == expected


@pytest.mark.skipif(sys.platform == "win32", reason="os.kill завершает процесс")
def test_parse_many_is_interrupted(parser):
    # Ctrl+C останавливает разбор между кусками предложений, задолго до конца
    sentences = [(WORDS * 8, UPOS * 8, FEATS * 8)] * 20_000
    timer = threading.Timer(0.5, os.kill, (os.getpid(), signal.SIGINT))
    # Оболочка запускает фоновые процессы с игнорируемым SIGINT
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        start = time.monotonic()
        timer.start()
        with pytest.raises(KeyboardInterrupt):
            parser.parse_many(sentences)
        assert time.monotonic() - start < 5
    finally:
        signal.signal(signal.SIGINT, previous)


def test_threads(parser):
    expected = parser.parse(WORDS, UPOS, FEATS)
    results = []

    def work():
        results.extend(parser.parse(WORDS, UPOS, FEATS) == expected for _ in range(50))

    threads = [threading.Thread(target=work) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(results) == 400 and all(results)


FORK_AT_FIRST_USE = """
import os, pathlib, sys, threading, time  # pathlib: первый импорт сам держит замок
import anyseg, rumorph, rusyntax

parser = rusyntax.Parser()
documents = [anyseg.Segmenter("ru").segment("Мама мыла раму.") for _ in range(51)]
analyzer = rumorph.Analyzer()
for document in documents:
    analyzer.annotate(document)

def parse():
    parser.parse_many([(iter(["Спасибо", "!"]), ["INTJ", "PUNCT"], ["_", "_"])])

def annotate():
    parser.annotate(documents.pop())

work = globals()[sys.argv[1]]
sys.setswitchinterval(1e-6)
thread = threading.Thread(target=work)
thread.start()
children = []
while thread.is_alive() and len(children) < 50:
    pid = os.fork()
    if pid == 0:
        work()
        os._exit(0)
    children.append(pid)
failed = 0
deadline = time.monotonic() + 10
while children and time.monotonic() < deadline:
    for child in children[:]:
        pid, status = os.waitpid(child, os.WNOHANG)
        if pid:
            children.remove(child)
            failed += status != 0
    time.sleep(0.001)
for pid in children:
    os.kill(pid, 9)
sys.exit(f"зависло {len(children)}, упало {failed}" if children or failed else 0)
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="нет fork")
@pytest.mark.parametrize("work", ["parse", "annotate"])
def test_fork_while_a_thread_works_for_the_first_time(work):
    # Созданное один раз в процессе создается заново только в новом процессе
    command = [sys.executable, "-W", "ignore", "-c", FORK_AT_FIRST_USE, work]
    for _ in range(5):
        subprocess.run(command, check=True)
