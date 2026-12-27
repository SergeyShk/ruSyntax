# Синтаксический анализатор русского языка (ruSyntax)
#
# Copyright (C) 2026
# Автор: Шкарин Сергей <kouki.sergey@gmail.com>
# URL: <https://github.com/SergeyShk/ruSyntax>

"""
Команда rusyntax: синтаксический анализ текста из файлов и стандартного ввода

Пример использования:
    rusyntax text.txt
    rusyntax --input conllu tagged.conllu
    python -m rusyntax --help
"""

import codecs
import contextlib
import errno
import io
import os
import re
import signal
import stat
import sys
import threading
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import BinaryIO, NoReturn, Protocol, TextIO

import anyseg
import rumorph

from ._rusyntax import Parser, __version__

HELP = """\
rusyntax - синтаксический анализ русского текста: вершина и тип связи Universal Dependencies
для каждого слова

Использование: rusyntax [параметры] [файл ...]

Файлы читаются по очереди, без файлов и вместо «-» - стандартный ввод; вход - в UTF-8.
Результат - CoNLL-U - пишется в стандартный вывод или в файл параметра -o.

Параметры:
  -i, --input ВХОД   вход:
                       text - текст: пустая строка заканчивает абзац, токены и предложения
                       находит сегментатор anySeg, леммы, части речи и признаки - ruMorph
                       (по умолчанию)
                       conllu - CoNLL-U с леммами, частями речи и признаками; предложение без
                       частей речи сначала разбирает ruMorph
  -m, --model ФАЙЛ   файл модели ruSyntax (по умолчанию - модель пакета)
  -o, --output ФАЙЛ  записать результат в файл
      --probs        добавить в MISC слов вероятности вершины и типа связи по модели:
                       HeadProb и DeprelProb
  -h, --help         показать эту справку и выйти
  -V, --version      показать версии ruSyntax, anySeg и ruMorph и выйти
"""

# Вход читается кусками: столько байт за чтение, и не длиннее незаконченная строка в памяти
CHUNK = 1 << 16
UPOS = frozenset((
    "ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM",
    "PART", "PRON", "PROPN", "PUNCT", "SCONJ", "SYM", "VERB", "X",
))  # fmt: skip
SENT_ID = re.compile(r"^# sent_id = (\d+)$", re.MULTILINE)
# Концы строк, как у команд anyseg и rumorph: LF, CR и CRLF
LINE_END = re.compile(r"\r\n|\r|\n")
CONLLU_ERROR = re.compile(r"line (\d+): (.*)", re.DOTALL)
# Ошибки чтения CoNLL-U anySeg по-русски; незнакомая остается как есть
CONLLU_MESSAGES = [
    (
        re.compile(r"expected 10 tab-separated columns, got (\d+)"),
        r"нужно 10 столбцов через табуляцию, а не \1",
    ),
    (re.compile(r"cannot read the ID (.*)"), r"неверный номер слова \1"),
    (re.compile(r"expected word (\d+), got (.*)"), r"ожидается слово \1, а не \2"),
    (
        re.compile(r"multiword token (\S+) does not start at word (\d+)"),
        r"многословный токен \1 не начинается со слова \2",
    ),
    (
        re.compile(r"a multiword token without all its words"),
        "у многословного токена нет всех его слов",
    ),
    (re.compile(r"a sentence without words"), "в предложении нет слов"),
    (re.compile(r"a comment after token lines"), "комментарий после строк токенов"),
    (
        re.compile(r"the form (.*) does not match the text of the sentence"),
        r"форма \1 не совпадает с текстом предложения",
    ),
    (
        re.compile(r"the text of the sentence holds characters that no token has"),
        "в тексте предложения есть символы, которых нет ни в одном токене",
    ),
    (re.compile(r"the values of a document exceed 2 GiB"), "значения документа больше 2 ГиБ"),
]


class _Raw(Protocol):
    def read(self, size: int, /) -> bytes | None: ...


class UsageError(Exception):
    """Неверные параметры команды"""


class EncodingError(Exception):
    """Файл не в UTF-8: номер строки, по которой это видно"""

    def __init__(self, line: int) -> None:
        super().__init__(line)
        self.line = line


class InputError(Exception):
    """Неверная строка CoNLL-U: номер строки и сообщение"""

    def __init__(self, line: int, message: str) -> None:
        super().__init__(line, message)
        self.line = line
        self.message = message


class WriteError(Exception):
    """Ошибка записи результата"""

    def __init__(self, error: OSError) -> None:
        super().__init__(error)
        self.error = error


@dataclass
class Options:
    """Параметры запуска команды"""

    conllu: bool
    model: str | None
    output: str | None
    files: list[str]
    probs: bool = False


def parse_args(args: Sequence[str]) -> Options | str:
    """
    Разбор аргументов командной строки

    Аргументы:
        args (Sequence[str]): Аргументы без имени программы

    Вывод:
        Options | str: Параметры запуска или "help" и "version" для справки и версии

    Исключения:
        UsageError: Если параметр неизвестен, у него нет значения или значение неверно
    """
    conllu, model, output, files, probs = False, None, None, [], False
    options = True
    rest = iter(args)
    for arg in rest:
        if not (options and arg.startswith("-") and arg != "-"):
            files.append(arg)
            continue
        if arg.startswith("--"):
            name, equals, attached = arg.partition("=")
            inline = attached if equals else None
        elif len(arg) > 2:
            name, inline = arg[:2], arg[2:]
        else:
            name, inline = arg, None
        if name in {"--", "-h", "--help", "-V", "--version", "--probs"}:
            if inline is not None:
                raise UsageError(f"неизвестный параметр {arg}")
            if name == "--":
                options = False
                continue
            if name == "--probs":
                probs = True
                continue
            return "help" if name in {"-h", "--help"} else "version"
        if name not in {"-i", "--input", "-m", "--model", "-o", "--output"}:
            raise UsageError(f"неизвестный параметр {arg}")
        value = inline if inline is not None else next(rest, None)
        if value is None:
            raise UsageError(f"параметру {name} нужно значение")
        if name in {"-i", "--input"}:
            if value not in {"text", "conllu"}:
                raise UsageError(
                    f"неизвестное значение параметра {name}: {value} (допустимые: text, conllu)"
                )
            conllu = value == "conllu"
        elif name in {"-m", "--model"}:
            model = value
        else:
            output = None if value == "-" else value
    return Options(conllu, model, output, files, probs)


class Input:
    """
    Вход команды в UTF-8, как у команд anyseg и rumorph

    Описание:
        Байты читаются кусками и отдаются целыми строками, а строка длиннее куска - частями
        по границам символов; чтение файла дает столько байт, сколько просят, как сам файл,
        а чтение канала или терминала - то, что пришло. Неверные байты UTF-8 и NUL до первой
        строки UTF-8 с не-ASCII символами значат другую кодировку файла (cp1251, UTF-16),
        после - испорченную строку: ее неверные байты заменяются на U+FFFD. Перед каждым
        чтением, которое может ждать ввода, вызывается waiting: результат уже разобранного
        успевает уйти к читателю

    Аргументы:
        raw (_Raw): Файл, открытый на чтение в двоичном режиме без буфера
        waiting (Callable[[], None]): Что сделать перед чтением
    """

    def __init__(self, raw: _Raw, waiting: Callable[[], None]) -> None:
        self._raw = raw
        self._waiting = waiting
        self._rest = b""
        self._ready = b""
        self._line = 1
        self._utf8 = False
        self._start = True
        self._end = False
        # Последний кусок короче запрошенного: следующее чтение может ждать ввода
        self._short = False
        self._file = _regular(raw)
        # Ошибка кодировки, до которой прочитанные байты еще не отданы
        self._failed: EncodingError | None = None
        # Первая строка, в которой неверные байты заменены на U+FFFD
        self.invalid: int | None = None

    def read(self, size: int = CHUNK, /) -> bytes:
        """
        Следующие байты входа

        Аргументы:
            size (int): Сколько байт отдать самое большее

        Вывод:
            bytes: Байты UTF-8, пустые - в конце входа

        Исключения:
            EncodingError: Если вход не в UTF-8
            OSError: Если файл не читается
        """
        while len(self._ready) < size and not self._end:
            # Канал и терминал могут ждать остаток строки
            if self._ready and (self._short or not self._file):
                break
            if self._failed is not None:
                break
            try:
                self._fill()
            except EncodingError as error:
                if not self._ready:
                    raise
                self._failed = error
        if not self._ready and self._failed is not None:
            raise self._failed
        ready, self._ready = self._ready[:size], self._ready[size:]
        return ready

    def _fill(self) -> None:
        self._waiting()
        data = self._raw.read(CHUNK)
        # Неблокирующий дескриптор без данных - ошибка чтения, как у команд anyseg и rumorph
        if data is None:
            raise BlockingIOError(errno.EAGAIN, os.strerror(errno.EAGAIN))
        if self._start and data.startswith((b"\xff\xfe", b"\xfe\xff")):
            raise EncodingError(1)
        self._start = self._start and not data
        self._short = len(data) < CHUNK
        if not data:
            self._end = True
            chunk, self._rest = self._rest, b""
        else:
            data = self._rest + data
            # CR в конце куска может оказаться началом CRLF
            cut = max(data.rfind(b"\n"), data.rfind(b"\r", 0, len(data) - 1)) + 1
            if not cut:
                if len(data) < CHUNK:
                    self._rest = data
                    return
                cut = _boundary(data)
            chunk, self._rest = data[:cut], data[cut:]
        self._ready += self._check(chunk)

    def _check(self, chunk: bytes) -> bytes:
        if self._utf8 or b"\0" not in chunk:
            try:
                chunk.decode()
            except UnicodeDecodeError:
                pass
            else:
                self._utf8 = self._utf8 or not chunk.isascii()
                self._line += chunk.count(b"\n") + chunk.count(b"\r") - chunk.count(b"\r\n")
                return chunk
        lines = []
        for line in chunk.splitlines(keepends=True):
            if not self._utf8 and b"\0" in line:
                raise EncodingError(self._line)
            try:
                line.decode()
            except UnicodeDecodeError:
                if not self._utf8:
                    raise EncodingError(self._line) from None
                self.invalid = self.invalid or self._line
                line = line.decode(errors="replace").encode()
            else:
                self._utf8 = self._utf8 or not line.isascii()
            lines.append(line)
            self._line += line.endswith((b"\n", b"\r"))
        return b"".join(lines)

    def lines(self) -> Iterator[tuple[int, str] | None]:
        """
        Строки входа с номерами, без концов строк

        Описание:
            None приходит перед чтением, которое может ждать ввода: накопленное пора разобрать

        Вывод:
            Iterator[tuple[int, str] | None]: Номер и строка или None
        """
        # Начало незаконченной строки - кусками: длинная строка склеивается один раз
        pending: list[str] = []
        number, start = 0, True
        # Кусок может кончиться посреди символа
        decoder = codecs.getincrementaldecoder("utf-8")()
        while True:
            yield None
            chunk = self.read()
            if not chunk:
                break
            data = decoder.decode(chunk)
            if start and data:
                data, start = data.removeprefix("\ufeff"), False
            pending.append(data)
            if not LINE_END.search(data):
                continue
            text, held = "".join(pending), ""
            # CR в конце куска может оказаться началом CRLF: ждет следующего куска
            if text.endswith("\r"):
                text, held = text[:-1], "\r"
            *complete, rest = LINE_END.split(text)
            pending = [rest + held] if rest or held else []
            for line in complete:
                number += 1
                yield number, line
        # В остатке может быть удержанный CR, за которым пришла последняя строка без конца
        *complete, rest = LINE_END.split("".join(pending))
        for line in complete:
            number += 1
            yield number, line
        if rest:
            yield number + 1, rest


def _regular(raw: _Raw) -> bool:
    """Вход - обычный файл или объект без дескриптора: его чтение не ждет"""
    try:
        mode = os.fstat(raw.fileno()).st_mode  # type: ignore[attr-defined]
    except (AttributeError, OSError, ValueError):
        return True
    return stat.S_ISREG(mode)


def _boundary(data: bytes) -> int:
    """Длина начала data без незаконченного символа UTF-8 в конце"""
    for back in range(1, min(4, len(data)) + 1):
        byte = data[-back]
        if byte & 0xC0 != 0x80:
            need = 1 if byte < 0xC0 else 2 if byte < 0xE0 else 3 if byte < 0xF0 else 4
            return len(data) - back if need > back else len(data)
    return len(data)


class Output:
    """
    Вывод результата: ошибки записи - WriteError, в терминал - сразу

    Аргументы:
        file (BinaryIO): Файл, открытый на запись в двоичном режиме
        interactive (bool): Сбрасывать буфер после каждой записи
    """

    def __init__(self, file: BinaryIO, interactive: bool) -> None:
        self.file = file
        self._interactive = interactive

    def write(self, text: str) -> None:
        """
        Запись текста в UTF-8

        Аргументы:
            text (str): Текст

        Исключения:
            WriteError: Если запись не удалась
        """
        try:
            self.file.write(text.encode(errors="replace"))
            if self._interactive:
                self.file.flush()
        except OSError as error:
            raise WriteError(error) from None

    def flush(self) -> None:
        """
        Сброс буфера

        Исключения:
            WriteError: Если запись не удалась
        """
        try:
            self.file.flush()
        except OSError as error:
            raise WriteError(error) from None


@dataclass
class Block:
    """Предложение CoNLL-U: номер первой строки и строки"""

    start: int
    lines: list[str]
    tagged: bool = True

    def check(self) -> InputError | None:
        """
        Части речи слов предложения

        Описание:
            Предложение без частей речи помечается для ruMorph; часть речи не у всех слов
            и незнакомая часть речи - ошибки

        Вывод:
            InputError | None: Ошибка с номером строки или None
        """
        words = []
        for number, line in enumerate(self.lines, self.start):
            fields = line.split("\t")
            if len(fields) == 10 and fields[0].isdigit():
                words.append((number, fields[3]))
        self.tagged = any(upos != "_" for _, upos in words)
        for number, upos in words:
            if upos == "_" and self.tagged:
                return InputError(
                    number, "у слова нет части речи, а у других слов предложения она есть"
                )
            if upos != "_" and upos not in UPOS:
                return InputError(
                    number,
                    f"неизвестная часть речи '{upos}': ожидается одна из 17 частей речи UD "
                    "заглавными буквами",
                )
        return None


class Command:
    """
    Разбор входа команды и запись результата

    Аргументы:
        parser (Parser): Синтаксический анализатор
        output (Output): Вывод результата
        probs (bool): Добавлять в MISC слов вероятности вершины и типа связи
    """

    def __init__(self, parser: Parser, output: Output, probs: bool = False) -> None:
        self.parser = parser
        self.output = output
        self.probs = probs
        self.segmenter = anyseg.Segmenter("ru")
        self._analyzer: rumorph.Analyzer | None = None
        self._sentences = 0
        # Неверные предложения всех файлов: код 1 и тогда, когда вывод закрыт раньше конца
        self.errors = 0

    @property
    def analyzer(self) -> rumorph.Analyzer:
        """Морфологический анализатор ruMorph, загруженный при первом обращении"""
        if self._analyzer is None:
            self._analyzer = rumorph.Analyzer()
        return self._analyzer

    def text(self, source: Input) -> None:
        """
        Разбор текста по абзацам

        Описание:
            Файл начинает комментарий newdoc, абзац - newpar; номера предложений идут подряд
            по всем файлам, как у команд anyseg и rumorph. Абзац без пустых строк длиннее
            256 КиБ приходит кусками, а выводится как в целом тексте

        Аргументы:
            source (Input): Вход
        """
        stream = self.segmenter.stream(source)
        newdoc = True
        for document in stream:
            if not document.sentences:
                continue
            self.analyzer.annotate(document)
            probs = self.parser.annotate(document, probs=self.probs)
            conllu = document.to_conllu(continued=stream.continued, cut=stream.cut)
            conllu = SENT_ID.sub(self._sent_id, conllu.removeprefix("# newdoc\n"))
            self._sentences += len(document.sentences)
            if newdoc:
                conllu, newdoc = "# newdoc\n" + conllu, False
            self.output.write(_with_probs(conllu, probs))

    def _sent_id(self, match: re.Match[str]) -> str:
        return f"# sent_id = {int(match[1]) + self._sentences}"

    def conllu(self, source: Input, failed: Callable[[InputError], None]) -> None:
        """
        Разбор CoNLL-U по предложениям

        Описание:
            Предложения разбираются пачками: все, что прочитано до чтения, которое может
            ждать ввода; результат - как вход, с заполненными HEAD и DEPREL. Предложение,
            которое не прочитать, выводится как есть

        Аргументы:
            source (Input): Вход
            failed (Callable[[InputError], None]): Получает ошибку каждого такого предложения
        """
        pending: list[Block] = []
        lines: list[str] = []
        start = 0
        for item in source.lines():
            if item is None:
                self._blocks(pending, failed)
                pending.clear()
                continue
            number, line = item
            if line.strip():
                start = start if lines else number
                lines.append(line)
            elif lines:
                pending.append(Block(start, lines))
                lines = []
        if lines:
            pending.append(Block(start, lines))
        self._blocks(pending, failed)

    def _blocks(self, blocks: list[Block], failed: Callable[[InputError], None]) -> None:
        run: list[Block] = []
        for block in blocks:
            error = block.check()
            if error is not None:
                self._run(run, failed)
                run = []
                # Ошибка строк того же предложения выше по файлу - первая
                try:
                    anyseg.read_conllu(_join([block]))
                except ValueError as found:
                    earlier = _located(block, found)
                    error = earlier if earlier.line < error.line else error
                self._skip(block, error, failed)
                continue
            if run and run[0].tagged != block.tagged:
                self._run(run, failed)
                run = []
            run.append(block)
        self._run(run, failed)

    def _run(self, blocks: list[Block], failed: Callable[[InputError], None]) -> None:
        if not blocks:
            return
        try:
            documents = anyseg.read_conllu(_join(blocks))
        except ValueError:
            # Предложения - по одному: перечитывать остаток после каждого неверного квадратично
            good: list[Block] = []
            for block in blocks:
                try:
                    anyseg.read_conllu(_join([block]))
                except ValueError as error:
                    self._run(good, failed)
                    good = []
                    self._skip(block, _located(block, error), failed)
                else:
                    good.append(block)
            self._run(good, failed)
            return
        for document in documents:
            if not blocks[0].tagged:
                self.analyzer.annotate(document)
            probs = self.parser.annotate(document, probs=self.probs)
            self.output.write(_with_probs(document.to_conllu(), probs))

    def _skip(self, block: Block, error: InputError, failed: Callable[[InputError], None]) -> None:
        """Предложение, которое не прочитать: ошибка - в failed, предложение - в вывод как есть"""
        failed(error)
        self.output.write("\n".join(block.lines) + "\n\n")


def _with_probs(conllu: str, probs: list[tuple[float, float]] | None) -> str:
    """CoNLL-U документа с вероятностями вершины и типа связи в MISC его слов по порядку"""
    if probs is None:
        return conllu
    found = iter(probs)
    lines = conllu.split("\n")
    for index, line in enumerate(lines):
        fields = line.split("\t")
        if len(fields) == 10 and fields[0].isdigit():
            head, deprel = next(found)
            values = f"HeadProb={head:.4f}|DeprelProb={deprel:.4f}"
            fields[9] = values if fields[9] == "_" else f"{fields[9]}|{values}"
            lines[index] = "\t".join(fields)
    return "\n".join(lines)


def _join(blocks: list[Block]) -> str:
    """Текст CoNLL-U предложений: каждое и пустая строка после него, без HEAD и DEPREL"""
    # anySeg снимает одну метку BOM: метка внутри предложения - ошибка и в пачке, и в одном
    return "\ufeff" + "".join("\n".join(map(_unparsed, block.lines)) + "\n\n" for block in blocks)


def _unparsed(line: str) -> str:
    """Строка слова без HEAD, DEPREL и вероятностей команды в MISC; другие строки - как есть"""
    fields = line.split("\t")
    if len(fields) != 10 or not fields[0].isdigit():
        return line
    fields[6] = fields[7] = "_"
    misc = fields[9].split("|")
    own = ("HeadProb=", "DeprelProb=")
    fields[9] = "|".join(value for value in misc if not value.startswith(own)) or "_"
    return "\t".join(fields)


def _located(block: Block, error: ValueError) -> InputError:
    """Ошибка чтения CoNLL-U предложения anySeg с номером строки в файле, по-русски"""
    match = CONLLU_ERROR.fullmatch(str(error))
    message = match[2] if match else str(error)
    for pattern, russian in CONLLU_MESSAGES:
        message = pattern.sub(russian, message)
    # Ошибку предложения целиком anySeg ставит на пустую строку после него: номер - его первая строка
    offset = int(match[1]) - 1 if match else 0
    return InputError(block.start + (offset if offset < len(block.lines) else 0), message)


def run(args: Sequence[str], stdin: _Raw | None, stdout: BinaryIO | None, stderr: TextIO) -> int:
    """
    Выполнение команды rusyntax

    Аргументы:
        args (Sequence[str]): Аргументы без имени программы
        stdin (_Raw | None): Стандартный ввод в двоичном режиме
        stdout (BinaryIO | None): Стандартный вывод в двоичном режиме; None - он закрыт
        stderr (TextIO): Поток сообщений об ошибках

    Вывод:
        int: Код выхода: 0 - успех, 1 - ошибка входа, модели или записи, 2 - неверные параметры
    """

    def report(message: str) -> None:
        # Если закрыт и поток ошибок, сказать уже некому
        with contextlib.suppress(OSError, ValueError):
            stderr.write(f"rusyntax: {message}\n")
            stderr.flush()

    try:
        options = parse_args(args)
    except UsageError as error:
        report(f"{error}\nСправка: rusyntax --help")
        return 2
    if stdout is None:
        if isinstance(options, str) or options.output is None:
            report("стандартный вывод закрыт")
            return 1
        # С -o в стандартный вывод ничего не идет
        stdout = io.BytesIO()
    if isinstance(options, str):
        versions = f"anyseg {anyseg.__version__}, rumorph {rumorph.__version__}"
        text = HELP if options == "help" else f"rusyntax {__version__} ({versions})\n"
        output = Output(stdout, interactive=False)
        try:
            output.write(text)
            output.flush()
        except WriteError as error:
            return _write_error(error, stdout, report)
        return 0
    try:
        parser = Parser(options.model)
    except OSError as error:
        model = options.model
        report(f"{model}: {_describe(error, model)}" if model is not None else str(error))
        return 1
    except ValueError as error:
        # Модуль пишет абсолютный путь, команда - путь как задан, как у входных файлов
        _, marker, detail = str(error).partition(": неверный формат модели: ")
        if options.model is not None and marker:
            report(f"{options.model}{marker}{detail}")
        else:
            report(str(error))
        return 1
    files = options.files or ["-"]
    opened = _open_output(options, files, stdin, stdout, report)
    if opened is None:
        return 1
    output = Output(opened, interactive=options.output is None and _isatty(opened))
    command = Command(parser, output, options.probs)
    code = 0
    try:
        for file in files:
            code = max(code, _process(command, file, stdin, options.conllu, report))
        output.flush()
    except WriteError as error:
        code = max(code, int(command.errors > 0))
        code = max(code, _write_error(error, stdout if options.output is None else None, report))
    finally:
        if options.output is not None:
            with contextlib.suppress(OSError):
                output.file.close()
    return code


def _process(
    command: Command, file: str, stdin: _Raw | None, conllu: bool, report: Callable[[str], None]
) -> int:
    """Разбор одного файла; код выхода: 0 или 1"""
    before = command.errors

    def failed(error: InputError) -> None:
        command.errors += 1
        report(f"{file}: строка {error.line}: {error.message}")

    try:
        with contextlib.ExitStack() as stack:
            if file == "-":
                raw: _Raw = stdin if stdin is not None else _Empty()
            else:
                raw = stack.enter_context(open(file, "rb", buffering=0))
            source = Input(raw, command.output.flush)
            if conllu:
                command.conllu(source, failed)
            else:
                command.text(source)
    except WriteError:
        if source.invalid is not None:
            failed(InputError(source.invalid, "не UTF-8, неверные байты заменены на U+FFFD"))
        raise
    except EncodingError as error:
        report(f"{file}: файл не в UTF-8 (строка {error.line})")
        return 1
    except OSError as error:
        report(f"{file}: {_describe(error, file)}")
        return 1
    if source.invalid is not None:
        report(f"{file}: строка {source.invalid}: не UTF-8, неверные байты заменены на U+FFFD")
        return 1
    return 1 if command.errors > before else 0


class _Empty:
    """Пустой вход: стандартного ввода нет (pythonw)"""

    def read(self, size: int, /) -> bytes:
        return b""


def _open_output(
    options: Options,
    files: list[str],
    stdin: _Raw | None,
    stdout: BinaryIO,
    report: Callable[[str], None],
) -> BinaryIO | None:
    """Файл -o, создаваемый заново, или стандартный вывод; None - файл не создается или вывод затер
    бы или дописал вход или модель"""
    path = options.output
    with contextlib.suppress(OSError, AttributeError, ValueError):
        target = os.fstat(stdout.fileno()) if path is None else os.stat(path)
        if stat.S_ISREG(target.st_mode):
            sources: list[os.stat_result] = []
            for file in files:
                with contextlib.suppress(OSError, AttributeError, ValueError):
                    if file == "-":
                        sources.append(os.fstat(stdin.fileno()))  # type: ignore[union-attr]
                    else:
                        sources.append(_opened_stat(file))
            if options.model is not None:
                with contextlib.suppress(OSError):
                    sources.append(os.stat(options.model))
            if any(os.path.samestat(target, source) for source in sources):
                report(
                    "стандартный вывод совпадает с входным файлом или файлом модели"
                    if path is None
                    else f"{path}: файл вывода совпадает с входным файлом или файлом модели"
                )
                return None
    if path is None:
        return stdout
    try:
        return open(path, "wb")
    except OSError as error:
        report(f"{path}: {_describe(error, path)}")
        return None


def _opened_stat(path: str) -> os.stat_result:
    """Метаданные входного файла по открытому дескриптору: канал и сокет не открываются"""
    # На macOS stat("/dev/stdin") - файл devfs, а не перенаправленный в него файл
    info = os.stat(path)
    if stat.S_ISFIFO(info.st_mode) or stat.S_ISSOCK(info.st_mode):
        return info
    try:
        with open(path, "rb", buffering=0) as file:
            return os.fstat(file.fileno())
    except OSError:
        return info


def _describe(error: OSError, path: str) -> str:
    """Ошибка ввода-вывода по-русски для частых случаев"""
    if isinstance(error, IsADirectoryError) or (
        isinstance(error, PermissionError) and os.path.isdir(path)
    ):
        return "это каталог"
    if isinstance(error, FileNotFoundError):
        return "файл не найден"
    if isinstance(error, PermissionError):
        return "нет доступа"
    return error.strerror or str(error)


def _isatty(file: BinaryIO) -> bool:
    try:
        return file.isatty()
    except (OSError, ValueError):
        return False


def _write_error(error: WriteError, stdout: BinaryIO | None, report: Callable[[str], None]) -> int:
    """Код выхода после ошибки записи: закрытый канал (rusyntax ... | head) - не ошибка"""
    closed = isinstance(error.error, BrokenPipeError) or (
        sys.platform == "win32" and error.error.errno == errno.EINVAL
    )
    if not closed:
        report(f"ошибка записи: {error.error}")
    # Остаток буфера уходит в никуда, а не в ту же ошибку при выходе из Python
    if stdout is not None:
        with contextlib.suppress(OSError, ValueError, AttributeError):
            null = os.open(os.devnull, os.O_WRONLY)
            os.dup2(null, stdout.fileno())
            os.close(null)
    return 0 if closed else 1


def main() -> NoReturn:
    """
    Точка входа команды rusyntax

    Описание:
        Ctrl+C завершает команду сразу, как обычную программу, а игнорируемый SIGINT (фоновая
        команда сценария) остается игнорируемым; обработчик Python возвращается после команды

    Исключения:
        SystemExit: Всегда, с кодом выхода команды
    """
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError, OSError):
            stream.flush()
    handler = None
    main_thread = threading.current_thread() is threading.main_thread()
    if main_thread and signal.getsignal(signal.SIGINT) is signal.default_int_handler:
        handler = signal.signal(signal.SIGINT, signal.SIG_DFL)
    # Без консоли (pythonw) или с закрытым дескриптором стандартных потоков нет
    stdin = getattr(sys.stdin, "buffer", None)
    stdout = getattr(sys.stdout, "buffer", None)
    stderr: TextIO = sys.stderr or io.StringIO()
    # Сообщения в файл или канал - в UTF-8, как результат и как у команд anyseg и rumorph (в Windows
    # Python до 3.15 пишет их в кодировке ANSI); консоль Python и так пишет в Юникоде
    utf8 = None
    error_buffer = getattr(sys.stderr, "buffer", None)
    if (
        error_buffer is not None
        and not getattr(error_buffer, "closed", True)
        and not _isatty(error_buffer)
    ):
        # Концы строк - LF, как у команд на Rust, и в Windows
        stderr = utf8 = io.TextIOWrapper(
            error_buffer,
            encoding="utf-8",
            errors="backslashreplace",
            newline="\n",
            write_through=True,
        )
    try:
        code = run(sys.argv[1:], getattr(stdin, "raw", stdin), stdout, stderr)
    finally:
        if utf8 is not None:
            # Обертка не закрывает поток ошибок Python
            with contextlib.suppress(ValueError):
                utf8.detach()
        if handler is not None:
            signal.signal(signal.SIGINT, handler)
    sys.exit(code)


if __name__ == "__main__":
    main()
