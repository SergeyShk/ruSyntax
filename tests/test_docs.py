"""
У каждой русской страницы документации есть английская с теми же заголовками, якорями и ссылками;
сигнатуры, свойства и параметры команды на страницах совпадают с кодом, а примеры страниц и README дают показанные результаты
"""

import ast
import contextlib
import inspect
import io
import re
import shlex
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from rusyntax import Parser

ROOT = Path(__file__).parents[1]
DOCS = ROOT / "docs"
READMES = [ROOT / "README.md", ROOT / "README.en.md"]
ALL_PAGES = sorted(DOCS.rglob("*.md"))
PAGES = [path for path in ALL_PAGES if not path.name.endswith(".en.md")]
# Блок сигнатуры: ``` {.python .signature} с одним вызовом в одной строке
SIGNATURE = re.compile(r"^``` \{\.python \.signature\}\n(\w+)\((.*)\)\n```$", re.MULTILINE)
# Вкладки «Код» и «Результат»; пример, который не подошел под выражение, находит начало вкладки
CODE_TAB = re.compile(r'=== "(?:Код|Code)"')
EXAMPLES = re.compile(
    CODE_TAB.pattern + r"\n\n    ``` python\n(.*?)    ```\n\n"
    r'=== "(?:Результат|Result)"\n\n    ```\n(.*?)    ```',
    re.DOTALL,
)
# Команда с текстом из echo или printf и блок ее вывода
COMMAND = re.compile(r"^((?:echo|printf) [^\n]*\| rusyntax[^\n]*)$", re.MULTILINE)
COMMANDS = re.compile(COMMAND.pattern + r"\n```\n\n```\n(.*?)\n```", re.MULTILINE | re.DOTALL)
# Строки таблиц: свойство; параметр с умолчанием, «-» у обязательного; ключ команды.
# Черта внутри ячейки экранирована
CELL = r" (?:[^|\\]|\\.)+ "
PROPERTY_ROW = re.compile(rf"^\| `(\w+)` \|{CELL}\|{CELL}\|$", re.MULTILINE)
PARAMETER_ROW = re.compile(rf"^\| `(\w+)` \|{CELL}\| (?:-|`([^`|]+)`) \|{CELL}\|$", re.MULTILINE)
OPTION_ROW = re.compile(r"^\| (?:`(-\w)`, )?`(--[\w-]+)` \|", re.MULTILINE)
USAGE_OPTION = re.compile(r"^  (?:(-\w), |    )(--[\w-]+)", re.MULTILINE)
# Класс и его методы
TARGETS = {"Parser": Parser} | {
    name: value
    for name, value in vars(Parser).items()
    if callable(value) and not name.startswith("_")
}


def anchors(text: str) -> set[str]:
    return set(re.findall(r"\{ #([\w-]+) \}", text))


def links(text: str) -> set[str]:
    return set(re.findall(r"\]\(([^)#\s]+\.md)", text))


@pytest.mark.parametrize("page", PAGES, ids=[str(page.relative_to(DOCS)) for page in PAGES])
def test_english_page(page):
    english = page.with_name(page.name[:-3] + ".en.md")
    assert english.is_file(), f"нет английской версии {english.relative_to(DOCS)}"
    russian_text = page.read_text(encoding="utf-8")
    english_text = english.read_text(encoding="utf-8")
    assert anchors(english_text) == anchors(russian_text)
    assert links(english_text) == links(russian_text)
    assert russian_text.count("\n## ") == english_text.count("\n## ")
    assert SIGNATURE.findall(english_text) == SIGNATURE.findall(russian_text)


def test_no_orphan_english_pages():
    english = {path.relative_to(DOCS) for path in DOCS.rglob("*.en.md")}
    assert english == {page.relative_to(DOCS).with_suffix(".en.md") for page in PAGES}


def signature_text(target: object) -> str:
    """Параметры так, как их пишет блок сигнатуры: без self и разделителя позиционных"""
    parts = []
    keyword_only = False
    for param in inspect.signature(target).parameters.values():
        if param.name == "self":
            continue
        if param.kind is param.KEYWORD_ONLY and not keyword_only:
            parts.append("*")
            keyword_only = True
        if param.default is param.empty:
            parts.append(param.name)
        else:
            parts.append(f"{param.name}={param.default!r}")
    return ", ".join(parts)


def test_signatures_match_the_code():
    written = SIGNATURE.findall((DOCS / "parser.md").read_text(encoding="utf-8"))
    assert dict(written) == {name: signature_text(target) for name, target in TARGETS.items()}


def parameter_rows(target: object) -> list[tuple[str, str]]:
    return [
        (name, "" if param.default is param.empty else repr(param.default))
        for name, param in inspect.signature(target).parameters.items()
        if name != "self"
    ]


@pytest.mark.parametrize("suffix", [".md", ".en.md"])
def test_tables_match_the_code(suffix):
    text = (DOCS / ("parser" + suffix)).read_text(encoding="utf-8")
    head, *sections = re.split(r"^### ", text, flags=re.MULTILINE)
    properties = {name for name, value in vars(Parser).items() if inspect.isdatadescriptor(value)}
    assert set(PROPERTY_ROW.findall(head)) == properties
    assert PARAMETER_ROW.findall(head) == parameter_rows(Parser)
    # Параметры этих методов описаны в тексте
    without_table = {"annotate", "parse_many"}
    for section in sections:
        ((name, _),) = SIGNATURE.findall(section)
        expected = [] if name in without_table else parameter_rows(TARGETS[name])
        assert PARAMETER_ROW.findall(section) == expected, name


@pytest.mark.parametrize("suffix", [".md", ".en.md"])
def test_options_match_the_command(suffix):
    command = [sys.executable, "-X", "utf8", "-m", "rusyntax", "--help"]
    usage = subprocess.run(command, capture_output=True, encoding="utf-8", check=True).stdout
    page = (DOCS / ("cli" + suffix)).read_text(encoding="utf-8")
    assert set(OPTION_ROW.findall(page)) == set(USAGE_OPTION.findall(usage))


def pages_with(pattern: re.Pattern[str]):
    pages = [page for page in ALL_PAGES if pattern.search(page.read_text(encoding="utf-8"))]
    assert pages, pattern.pattern
    ids = [str(page.relative_to(DOCS)) for page in pages]
    return pytest.mark.parametrize("page", pages, ids=ids)


def run(code: str, namespace: dict) -> str:
    """Вывод примера: значение выражения - как в интерактивном интерпретаторе"""
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        for node in ast.parse(code).body:
            exec(compile(ast.Interactive([node]), "<example>", "single"), namespace)
    return output.getvalue()


@pages_with(CODE_TAB)
def test_examples(page):
    text = page.read_text(encoding="utf-8")
    examples = EXAMPLES.findall(text)
    assert len(examples) == len(CODE_TAB.findall(text))
    namespace: dict = {}
    for code, result in examples:
        found = run(textwrap.dedent(code), namespace)
        # Длинные результаты на странице перенесены
        assert "".join(found.split()) == "".join(result.split()), (code, found)


@pages_with(COMMAND)
def test_commands(page):
    text = page.read_text(encoding="utf-8")
    commands = COMMANDS.findall(text)
    assert len(commands) == len(COMMAND.findall(text))
    for command, shown in commands:
        source, sentence, pipe, program, *args = shlex.split(command)
        assert (pipe, program) == ("|", "rusyntax"), command
        if source == "printf":
            sentence = sentence.replace("\\t", "\t").replace("\\n", "\n")
        found = subprocess.run(
            [sys.executable, "-m", "rusyntax", *args],
            input=sentence.encode(),
            capture_output=True,
            check=True,
        ).stdout.decode()
        assert found.strip() == shown, command


@pytest.mark.parametrize("readme", READMES, ids=lambda path: path.name)
def test_readme_example(readme):
    # Вывод примера - в его последних комментариях
    (example,) = re.findall(r"```python\n(.*?)```", readme.read_text(encoding="utf-8"), re.DOTALL)
    code, _, result = example.partition("\n# ")
    assert run(code, {}) == "".join(f"{line}\n" for line in result.rstrip().split("\n# "))
