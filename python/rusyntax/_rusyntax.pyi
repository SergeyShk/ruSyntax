import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Literal, Protocol, SupportsIndex, final, overload

from anyseg import Document

__all__ = ["Parser", "__version__"]

__version__: str

# Признаки слова: запись CoNLL-U, словарь «признак - значение» (как feats у ruMorph) или None
_Feats = str | Mapping[str, str] | None
# Предложение parse_many: формы, части речи, признаки и, если есть, леммы
_Parts = (
    tuple[Iterable[str], Iterable[str], Iterable[_Feats]]
    | tuple[Iterable[str], Iterable[str], Iterable[_Feats], Iterable[str | None] | None]
)

class _Word(Protocol):
    @property
    def index(self) -> SupportsIndex: ...

class _Sentence(Protocol):
    @property
    def words(self) -> Iterable[_Word]: ...

class _Document(Protocol):
    # Документ anyseg.Document или объект с тем же интерфейсом
    def column(self, name: str, /) -> Iterable[object]: ...
    @property
    def sentences(self) -> Iterable[_Sentence]: ...
    def set_columns(self, *, head: list[int], deprel: list[str]) -> object: ...

class _Segmenter(Protocol):
    # Сегментатор anyseg.Segmenter или объект с тем же segment
    def segment(self, text: str, /) -> Document: ...

class _Analyzer(Protocol):
    # Анализатор rumorph.Analyzer или объект с тем же annotate; None - заполнен данный документ
    def annotate(self, document: Document, /) -> Document | None: ...

@final
class Parser:
    def __new__(cls, path: str | os.PathLike[str] | None = None) -> Parser: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __hash__(self) -> int: ...
    def __copy__(self) -> Parser: ...
    def __deepcopy__(self, memo: Any, /) -> Parser: ...
    def __reduce__(self) -> tuple[type[Parser], tuple[str | None]]: ...
    @property
    def path(self) -> Path | None: ...
    @property
    def relations(self) -> list[str]: ...
    @property
    def sources(self) -> dict[str, Any]: ...
    @overload
    def parse(
        self,
        words: Iterable[str],
        upos: Iterable[str],
        feats: Iterable[_Feats],
        lemmas: Iterable[str | None] | None = None,
        *,
        probs: Literal[False] = False,
    ) -> list[tuple[int, str]]: ...
    @overload
    def parse(
        self,
        words: Iterable[str],
        upos: Iterable[str],
        feats: Iterable[_Feats],
        lemmas: Iterable[str | None] | None = None,
        *,
        probs: Literal[True],
    ) -> list[tuple[int, str, float, float]]: ...
    @overload
    def parse(
        self,
        words: Iterable[str],
        upos: Iterable[str],
        feats: Iterable[_Feats],
        lemmas: Iterable[str | None] | None = None,
        *,
        probs: bool,
    ) -> list[tuple[int, str]] | list[tuple[int, str, float, float]]: ...
    @overload
    def parse_many(
        self,
        sentences: Iterable[_Parts],
        *,
        probs: Literal[False] = False,
    ) -> list[list[tuple[int, str]]]: ...
    @overload
    def parse_many(
        self,
        sentences: Iterable[_Parts],
        *,
        probs: Literal[True],
    ) -> list[list[tuple[int, str, float, float]]]: ...
    @overload
    def parse_many(
        self,
        sentences: Iterable[_Parts],
        *,
        probs: bool,
    ) -> list[list[tuple[int, str]]] | list[list[tuple[int, str, float, float]]]: ...
    @overload
    def annotate(self, document: _Document, *, probs: Literal[False] = False) -> None: ...
    @overload
    def annotate(
        self, document: _Document, *, probs: Literal[True]
    ) -> list[tuple[float, float]]: ...
    @overload
    def annotate(
        self, document: _Document, *, probs: bool
    ) -> list[tuple[float, float]] | None: ...
    @overload
    def parse_text(
        self,
        text: str,
        *,
        segmenter: _Segmenter | None = None,
        analyzer: _Analyzer | None = None,
        probs: Literal[False] = False,
    ) -> Document: ...
    @overload
    def parse_text(
        self,
        text: str,
        *,
        segmenter: _Segmenter | None = None,
        analyzer: _Analyzer | None = None,
        probs: Literal[True],
    ) -> tuple[Document, list[tuple[float, float]]]: ...
    @overload
    def parse_text(
        self,
        text: str,
        *,
        segmenter: _Segmenter | None = None,
        analyzer: _Analyzer | None = None,
        probs: bool,
    ) -> Document | tuple[Document, list[tuple[float, float]]]: ...
