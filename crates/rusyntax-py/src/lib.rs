//! Модуль Python `rusyntax._rusyntax`

use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::SystemTime;

use pyo3::IntoPyObjectExt;
use pyo3::exceptions::{PyOSError, PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList, PyMapping, PyString, PyTuple};

/// Модель пакета: веса `data/ru-syntax.bin` (CC BY-SA 4.0, LICENSE-MODEL.txt) вшиты в модуль
static MODEL: &[u8] = include_bytes!("../../../data/ru-syntax.bin");
/// Предложений, которые разбираются без GIL между проверками Ctrl+C
const CHUNK: usize = 256;
/// Части речи UD: другие модель не знает и разбирает плохо
const UPOS: [&str; 17] = [
    "ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM", "PART", "PRON", "PROPN",
    "PUNCT", "SCONJ", "SYM", "VERB", "X",
];

/// Версия крейта в записи PEP 440: `0.1.0-dev.12` - это `0.1.0.dev12`
fn package_version() -> String {
    env!("CARGO_PKG_VERSION").replace("-dev.", ".dev")
}

/// Модель пакета загружается один раз на процесс и делится всеми анализаторами
fn bundled() -> PyResult<Arc<rusyntax::Parser>> {
    static PARSER: OnceLock<Arc<rusyntax::Parser>> = OnceLock::new();
    if let Some(parser) = PARSER.get() {
        return Ok(parser.clone());
    }
    let parser = rusyntax::Parser::from_bytes(MODEL)
        .map_err(|err| PyValueError::new_err(format!("модель пакета: {err}")))?;
    let parser = Arc::new(parser);
    Ok(PARSER.get_or_init(|| parser).clone())
}

/// Файл модели: устройство и номер на Unix - жесткая ссылка, символьная ссылка и другой путь к тому же
/// файлу его не меняют; в других системах - канонический путь
#[cfg(unix)]
type FileId = (u64, u64);
#[cfg(not(unix))]
type FileId = PathBuf;

#[cfg(unix)]
fn file_id(_path: &Path, meta: &std::fs::Metadata) -> Option<FileId> {
    use std::os::unix::fs::MetadataExt;
    Some((meta.dev(), meta.ino()))
}

#[cfg(not(unix))]
fn file_id(path: &Path, _meta: &std::fs::Metadata) -> Option<FileId> {
    std::fs::canonicalize(path).ok()
}

/// Файл модели и его состояние: `FileId`, размер и время изменения
type FileKey = (FileId, u64, Option<SystemTime>);

/// Ключ файла `path`; `None` - не обычный файл или нет метаданных
fn file_key(path: &Path) -> Option<FileKey> {
    let meta = std::fs::metadata(path)
        .ok()
        .filter(std::fs::Metadata::is_file)?;
    Some((file_id(path, &meta)?, meta.len(), meta.modified().ok()))
}

/// Модель из файла в списке загруженных
struct Loaded {
    key: FileKey,
    parser: Weak<rusyntax::Parser>,
}

/// Модели, загруженные в процессе: анализаторы одного файла и копии из pickle делят модель, а последняя
/// загруженная держится и без анализаторов (анализатор в цикле или в задачах пула не читает файл
/// заново). Список берется только `try_lock` и только на поиск и запись: если его держит поток,
/// которого после fork нет, модель просто загружается заново
struct Cache {
    loaded: Vec<Loaded>,
    last: Option<Arc<rusyntax::Parser>>,
}

static LOADED: Mutex<Cache> = Mutex::new(Cache {
    loaded: Vec::new(),
    last: None,
});

/// Модель файла `path`: загруженная в процессе, если файл тот же и не изменился, иначе новая
fn load(path: &Path, key: Option<&FileKey>) -> Result<Arc<rusyntax::Parser>, rusyntax::Error> {
    if let Some(key) = key
        && let Ok(cache) = LOADED.try_lock()
        && let Some(parser) = (cache.loaded.iter())
            .filter(|entry| entry.key == *key)
            .find_map(|entry| entry.parser.upgrade())
    {
        return Ok(parser);
    }
    let parser = Arc::new(rusyntax::Parser::from_path(path)?);
    if let Some(key) = key
        && let Ok(mut cache) = LOADED.try_lock()
    {
        (cache.loaded).retain(|entry| entry.parser.strong_count() > 0 && entry.key.0 != key.0);
        cache.loaded.push(Loaded {
            key: key.to_owned(),
            parser: Arc::downgrade(&parser),
        });
        cache.last = Some(parser.clone());
    }
    Ok(parser)
}

/// Путь к модели: строка или os.PathLike со строкой; абсолютный, чтобы pickle работал в другом
/// рабочем каталоге
fn model_path(path: &Bound<'_, PyAny>) -> PyResult<PathBuf> {
    let py = path.py();
    let wrong = |value: &Bound<'_, PyAny>| {
        type_error("Путь к модели должен быть строкой или os.PathLike", value)
    };
    let text = match (py.import(PyString::intern(py, "os"))?)
        .call_method1(PyString::intern(py, "fspath"), (path,))
    {
        Ok(text) => text,
        Err(err) if err.is_instance_of::<PyTypeError>(py) => return Err(wrong(path)),
        Err(err) => return Err(err),
    };
    if !text.is_instance_of::<PyString>() {
        return Err(wrong(&text));
    }
    if text.contains("\0")? {
        return Err(PyValueError::new_err(
            "Путь к модели содержит нулевой символ",
        ));
    }
    let path: PathBuf = text.extract()?;
    Ok(std::path::absolute(&path).unwrap_or(path))
}

/// Ошибка загрузки модели с путем к файлу: OSError с errno и именем файла, как у open
fn load_error(path: &Path, err: rusyntax::Error) -> PyErr {
    let rusyntax::Error::Io(err) = err else {
        return PyValueError::new_err(format!("{}: {err}", path.display()));
    };
    let message = match err.kind() {
        ErrorKind::NotFound => "Нет файла модели".to_owned(),
        ErrorKind::PermissionDenied => "Нет доступа к файлу модели".to_owned(),
        ErrorKind::IsADirectory => "Путь к модели указывает на каталог".to_owned(),
        _ => err.to_string(),
    };
    let filename = path.display().to_string();
    match err.raw_os_error() {
        #[cfg(windows)]
        Some(code) => PyOSError::new_err((0, message, filename, code)),
        #[cfg(not(windows))]
        Some(errno) => PyOSError::new_err((errno, message, filename)),
        None => PyOSError::new_err(format!("{message}: {filename}")),
    }
}

/// Строка Rust из строки Python; непарные суррогаты заменяются на U+FFFD
fn lossy(text: &Bound<'_, PyString>) -> PyResult<String> {
    if let Ok(text) = text.to_str() {
        return Ok(text.to_owned());
    }
    let encoded = text.call_method1("encode", ("utf-16-le", "surrogatepass"))?;
    let bytes = encoded.extract::<Vec<u8>>()?;
    let units: Vec<u16> = (bytes.as_chunks::<2>().0.iter())
        .map(|&pair| u16::from_le_bytes(pair))
        .collect();
    Ok(String::from_utf16_lossy(&units))
}

/// TypeError с типом полученного значения: «Слова должны быть набором, а не int»
fn type_error(message: &str, value: &Bound<'_, PyAny>) -> PyErr {
    let name = value
        .get_type()
        .name()
        .map_or_else(|_| "?".into(), |name| name.to_string());
    PyTypeError::new_err(format!("{message}, а не {name}"))
}

/// Значения элементов набора строк: `item(номер, элемент)`; `sentence` - номер предложения
/// в `parse_many`
fn collect<T>(
    value: &Bound<'_, PyAny>,
    what: &str,
    sentence: Option<usize>,
    mut item: impl FnMut(usize, Bound<'_, PyAny>) -> PyResult<T>,
) -> PyResult<Vec<T>> {
    if value.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err(format!(
            "{what}{}: ожидается набор строк, а не строка - передайте список",
            of_sentence(sentence)
        )));
    }
    let items = value.try_iter().map_err(|_| {
        let of = of_sentence(sentence);
        type_error(&format!("{what}{of}: ожидается набор строк"), value)
    })?;
    (items.enumerate())
        .map(|(number, element)| item(number, element?))
        .collect()
}

fn string(
    item: &Bound<'_, PyAny>,
    what: &str,
    number: usize,
    sentence: Option<usize>,
) -> PyResult<String> {
    let text = item.cast::<PyString>().map_err(|_| {
        let of = of_sentence(sentence);
        type_error(
            &format!("{what}: элемент {number}{of} должен быть строкой"),
            item,
        )
    })?;
    lossy(text)
}

/// Строки набора; `none` - чем заменить `None` (если `None` допустим)
fn strings(
    value: &Bound<'_, PyAny>,
    what: &str,
    none: Option<&str>,
    sentence: Option<usize>,
) -> PyResult<Vec<String>> {
    collect(value, what, sentence, |number, item| match none {
        Some(none) if item.is_none() => Ok(none.to_owned()),
        _ => string(&item, what, number, sentence),
    })
}

/// Леммы слов: строки или `None` - лемма неизвестна
fn lemmas(
    value: &Bound<'_, PyAny>,
    what: &str,
    sentence: Option<usize>,
) -> PyResult<Vec<Option<String>>> {
    collect(value, what, sentence, |number, item| {
        if item.is_none() {
            return Ok(None);
        }
        let text = item.cast::<PyString>().map_err(|_| {
            let of = of_sentence(sentence);
            type_error(
                &format!("{what}: элемент {number}{of} должен быть строкой или None"),
                &item,
            )
        })?;
        lossy(text).map(Some)
    })
}

/// Признаки слов в записи CoNLL-U: из строки, словаря «признак - значение» (как `feats` у ruMorph)
/// или `None`
fn feats(value: &Bound<'_, PyAny>, sentence: Option<usize>) -> PyResult<Vec<String>> {
    collect(value, "feats", sentence, |number, item| {
        if item.is_none() {
            return Ok("_".to_owned());
        }
        if item.is_instance_of::<PyString>() {
            return string(&item, "feats", number, sentence);
        }
        let Ok(mapping) = item.cast::<PyMapping>() else {
            let of = of_sentence(sentence);
            return Err(type_error(
                &format!("feats: элемент {number}{of} должен быть строкой, словарем или None"),
                &item,
            ));
        };
        let mut pairs = Vec::new();
        for pair in mapping.items()?.iter() {
            let (name, value): (Bound<'_, PyAny>, Bound<'_, PyAny>) = pair.extract()?;
            match (name.cast::<PyString>(), value.cast::<PyString>()) {
                (Ok(name), Ok(value)) => pairs.push((lossy(name)?, lossy(value)?)),
                _ => {
                    return Err(PyTypeError::new_err(format!(
                        "feats: у слова {number}{} признаки и их значения должны быть строками",
                        of_sentence(sentence)
                    )));
                }
            }
        }
        if pairs.is_empty() {
            return Ok("_".to_owned());
        }
        // Как в CoNLL-U: по имени признака без учета регистра
        pairs.sort_by_cached_key(|(name, _)| name.to_lowercase());
        let pairs: Vec<String> = (pairs.iter())
            .map(|(name, value)| format!("{name}={value}"))
            .collect();
        Ok(pairs.join("|"))
    })
}

/// Флаг-параметр: bool (и numpy.bool_), иначе TypeError по-русски
fn flag(value: Option<&Bound<'_, PyAny>>, name: &str) -> PyResult<bool> {
    value.map_or(Ok(false), |value| {
        (value.extract::<bool>())
            .map_err(|_| type_error(&format!("Параметр {name} должен быть bool"), value))
    })
}

/// « предложения 3» - номер предложения в сообщении об ошибке `parse_many`
fn of_sentence(sentence: Option<usize>) -> String {
    sentence.map_or_else(String::new, |number| format!(" предложения {number}"))
}

/// Части речи - из 17 частей речи UD заглавными буквами; `sentence` - номер предложения в `parse_many`
fn check_upos(upos: &[String], sentence: Option<usize>) -> PyResult<()> {
    match upos.iter().position(|tag| !UPOS.contains(&tag.as_str())) {
        None => Ok(()),
        Some(at) => Err(PyValueError::new_err(format!(
            "upos: неизвестная часть речи '{}' у слова {at}{}: ожидается одна из 17 частей речи UD \
             заглавными буквами ({})",
            upos[at],
            of_sentence(sentence),
            UPOS.join(", ")
        ))),
    }
}

/// Слова одного предложения: формы, части речи, признаки и леммы одной длины
type Sentence = (Vec<String>, Vec<String>, Vec<String>, Vec<Option<String>>);

/// Слова предложения; `number` - номер предложения в `parse_many` для сообщений об ошибках
fn sentence(
    words: &Bound<'_, PyAny>,
    upos: &Bound<'_, PyAny>,
    feats: &Bound<'_, PyAny>,
    lemmas: Option<&Bound<'_, PyAny>>,
    number: Option<usize>,
) -> PyResult<Sentence> {
    let words = strings(words, "words", None, number)?;
    let upos = strings(upos, "upos", None, number)?;
    let feats = self::feats(feats, number)?;
    if upos.len() != words.len() || feats.len() != words.len() {
        return Err(PyValueError::new_err(format!(
            "У каждого слова{} должны быть часть речи и признаки: слов {}, частей речи {}, признаков {}",
            of_sentence(number),
            words.len(),
            upos.len(),
            feats.len()
        )));
    }
    let lemmas = match lemmas.filter(|lemmas| !lemmas.is_none()) {
        None => vec![None; words.len()],
        Some(lemmas) => self::lemmas(lemmas, "lemmas", number)?,
    };
    if lemmas.len() != words.len() {
        return Err(PyValueError::new_err(format!(
            "У каждого слова{} должна быть лемма или None: слов {}, лемм {}",
            of_sentence(number),
            words.len(),
            lemmas.len()
        )));
    }
    check_upos(&upos, number)?;
    Ok((words, upos, feats, lemmas))
}

/// Разбор предложений без GIL кусками по `CHUNK`: между ними срабатывает Ctrl+C. Вывод - вершина
/// и номер связи каждого слова
fn parse_all<'p>(
    py: Python<'_>,
    parser: &'p rusyntax::Parser,
    sentences: &[Sentence],
) -> PyResult<Vec<Vec<rusyntax::Relation<'p>>>> {
    let mut out = Vec::with_capacity(sentences.len());
    for chunk in sentences.chunks(CHUNK) {
        let parsed = py.detach(|| {
            let words: Vec<Vec<rusyntax::Word<'_>>> = chunk
                .iter()
                .map(|(forms, upos, feats, lemmas)| {
                    (forms.iter().zip(upos).zip(feats).zip(lemmas))
                        .map(|(((form, upos), feats), lemma)| {
                            let word = rusyntax::Word::new(form, upos, feats);
                            lemma
                                .as_deref()
                                .map_or(word, |lemma| word.with_lemma(lemma))
                        })
                        .collect()
                })
                .collect();
            parser.parse_many(&words)
        });
        out.extend(parsed);
        py.check_signals()?;
    }
    Ok(out)
}

/// Объект - документ по протоколу anySeg
fn is_document(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    let py = value.py();
    for name in [
        &PyString::intern(py, "column"),
        &PyString::intern(py, "sentences"),
        &PyString::intern(py, "set_columns"),
    ] {
        if !value.hasattr(name)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Синтаксический анализатор русского языка
///
/// Описание:
///     Для каждого слова предложения находит вершину (номер слова с 1, 0 - корень) и тип связи
///     Universal Dependencies. На входе - слова с частью речи, признаками UD и леммой (как их
///     ставит ruMorph); путь от текста - parse_text (anySeg и ruMorph). Без path - модель пакета,
///     обученная на трибанках UD Taiga, GSD и Poetry (CC BY-SA 4.0). Анализатор не меняется
///     при разборе: его можно разделять между потоками
///
/// Аргументы:
///     path (str | os.PathLike | None): Файл модели ruSyntax; None - модель пакета. Анализаторы
///         одного файла делят загруженную модель
///
/// Исключения:
///     OSError: Если файл модели не прочитать
///     ValueError: Если файл - не модель ruSyntax, другой версии формата или поврежден
///     TypeError: Если путь не строка и не os.PathLike
///
/// Пример использования:
///     >>> from rusyntax import Parser
///     >>> parser = Parser()
///     >>> parser.parse(
///     ...     ["Мама", "мыла", "раму"],
///     ...     ["NOUN", "VERB", "NOUN"],
///     ...     [
///     ...         "Animacy=Anim|Case=Nom|Gender=Fem|Number=Sing",
///     ...         "Aspect=Imp|Gender=Fem|Mood=Ind|Number=Sing|Tense=Past|VerbForm=Fin|Voice=Act",
///     ...         "Animacy=Inan|Case=Acc|Gender=Fem|Number=Sing",
///     ...     ],
///     ... )
///     [(2, 'nsubj'), (0, 'root'), (2, 'obj')]
#[pyclass(frozen, weakref, module = "rusyntax")]
struct Parser {
    parser: Arc<rusyntax::Parser>,
    path: Option<PathBuf>,
    /// Файл модели при загрузке - для равенства: другой путь и ссылки к тому же файлу дают тот же ключ,
    /// измененный файл - другой; `None` - модель пакета или файл без метаданных (тогда - путь)
    key: Option<FileKey>,
    /// Типы связей модели строками Python: связь слова не создается заново
    relations: Vec<Py<PyString>>,
}

/// Сегментатор anySeg для parse_text без своего, один на процесс
static SEGMENTER: OnceLock<Py<PyAny>> = OnceLock::new();
/// Анализатор ruMorph для parse_text без своего, один на процесс
static ANALYZER: OnceLock<Py<PyAny>> = OnceLock::new();

/// Объект из `cell`, а в первый раз - созданный `make`; создается он до занятия ячейки: при этом
/// выполняется код Python
fn kept<'py>(
    py: Python<'py>,
    cell: &OnceLock<Py<PyAny>>,
    make: impl FnOnce() -> PyResult<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    if let Some(value) = cell.get() {
        return Ok(value.bind(py).clone());
    }
    let value = make()?;
    Ok(cell.get_or_init(|| value.unbind()).bind(py).clone())
}

/// Сегментатор parse_text по умолчанию
fn default_segmenter(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    kept(py, &SEGMENTER, || {
        py.import("anyseg")?.getattr("Segmenter")?.call1(("ru",))
    })
}

/// Морфологический анализатор parse_text по умолчанию
fn default_analyzer(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    kept(py, &ANALYZER, || {
        py.import("rumorph")?.getattr("Analyzer")?.call0()
    })
}

impl Parser {
    /// Связи предложения для Python: вершина и тип связи, с `probs` - и их вероятности
    fn named<'py>(
        &self,
        py: Python<'py>,
        relations: &[rusyntax::Relation<'_>],
        probs: bool,
    ) -> PyResult<Bound<'py, PyList>> {
        let items = relations.iter().map(|relation| {
            let deprel = self.relations[relation.label].clone_ref(py);
            if probs {
                let (head_prob, deprel_prob) = (relation.head_prob, relation.deprel_prob);
                (
                    relation.head,
                    deprel,
                    f64::from(head_prob),
                    f64::from(deprel_prob),
                )
                    .into_bound_py_any(py)
            } else {
                (relation.head, deprel).into_bound_py_any(py)
            }
        });
        PyList::new(py, items.collect::<PyResult<Vec<_>>>()?)
    }

    /// Разбор документа (`annotate`): с `probs` - и вероятности вершины и типа связи слов
    fn annotate_document<'py>(
        &self,
        py: Python<'py>,
        document: &Bound<'py, PyAny>,
        probs: bool,
    ) -> PyResult<Option<Bound<'py, PyList>>> {
        if document.is_instance_of::<PyString>() {
            return Err(PyTypeError::new_err(
                "Ожидается документ anySeg, а не строка: текст разбирает parse_text",
            ));
        }
        if !document.hasattr(PyString::intern(py, "column"))?
            || !document.hasattr(PyString::intern(py, "set_columns"))?
        {
            return Err(type_error(
                "Ожидается документ anySeg или объект с column, sentences и set_columns",
                document,
            ));
        }
        let column = |name: &str| document.call_method1(PyString::intern(py, "column"), (name,));
        let forms = strings(&column("form")?, "form", None, None)?;
        // Столбец читается один раз: column может вернуть генератор
        let upos = strings(&column("upos")?, "upos", Some(""), None)?;
        let missing = |tag: &String| tag.is_empty() || tag == "_";
        if let Some(at) = upos.iter().position(missing) {
            return Err(PyValueError::new_err(if upos.iter().all(missing) {
                "У слов документа нет частей речи: сначала разберите его морфологически, \
                 например rumorph.Analyzer().annotate(document)"
                    .to_owned()
            } else {
                format!("upos: у слова {at} нет части речи, а у других слов документа она есть")
            }));
        }
        check_upos(&upos, None)?;
        let feats = feats(&column("feats")?, None)?;
        let mut lemmas = lemmas(&column("lemma")?, "lemma", None)?;
        // CoNLL-U пишет лемму слова `_` как отсутствие леммы
        for (form, lemma) in forms.iter().zip(&mut lemmas) {
            if form == "_" && lemma.is_none() {
                *lemma = Some("_".to_owned());
            }
        }
        if upos.len() != forms.len() || feats.len() != forms.len() || lemmas.len() != forms.len() {
            return Err(PyValueError::new_err(format!(
                "Столбцы документа разной длины: form {}, lemma {}, upos {}, feats {}",
                forms.len(),
                lemmas.len(),
                upos.len(),
                feats.len()
            )));
        }
        // Предложения идут подряд и покрывают все слова
        let unordered =
            || PyValueError::new_err("предложения документа не идут подряд по всем его словам");
        let mut sentences = Vec::new();
        let mut next = 0;
        let all = document.getattr(PyString::intern(py, "sentences"))?;
        let all = (all.try_iter())
            .map_err(|_| type_error("Предложения документа должны быть набором", &all))?;
        for sentence in all {
            let words = sentence?.getattr(PyString::intern(py, "words"))?;
            let words = words
                .try_iter()
                .map_err(|_| type_error("Слова предложения должны быть набором", &words))?;
            let (mut start, mut count) = (next, 0);
            for word in words {
                if count == 0 {
                    let index = word?.getattr(PyString::intern(py, "index"))?;
                    // Целое вне диапазона - номер за пределами документа, а не ошибка типа
                    start = match index.extract::<isize>() {
                        Ok(index) => usize::try_from(index).map_err(|_| unordered())?,
                        Err(err) if err.is_instance_of::<PyOverflowError>(py) => {
                            return Err(unordered());
                        }
                        Err(_) => {
                            return Err(type_error("Номер слова должен быть целым числом", &index));
                        }
                    };
                }
                count += 1;
            }
            if start != next || start + count > forms.len() {
                return Err(unordered());
            }
            let range = start..start + count;
            sentences.push((
                forms[range.clone()].to_vec(),
                upos[range.clone()].to_vec(),
                feats[range.clone()].to_vec(),
                lemmas[range].to_vec(),
            ));
            next = start + count;
        }
        if next != forms.len() {
            return Err(unordered());
        }
        let (mut heads, mut deprels, mut found) = (Vec::new(), Vec::new(), Vec::new());
        for relations in parse_all(py, &self.parser, &sentences)? {
            for relation in relations {
                heads.push(relation.head);
                deprels.push(self.relations[relation.label].clone_ref(py));
                if probs {
                    found.push((
                        f64::from(relation.head_prob),
                        f64::from(relation.deprel_prob),
                    ));
                }
            }
        }
        let columns = PyDict::new(py);
        columns.set_item("head", heads)?;
        columns.set_item("deprel", deprels)?;
        document.call_method(PyString::intern(py, "set_columns"), (), Some(&columns))?;
        probs.then(|| PyList::new(py, found)).transpose()
    }
}

#[pymethods]
impl Parser {
    #[new]
    #[pyo3(signature = (path = None))]
    fn new(py: Python<'_>, path: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let path = path.map(model_path).transpose()?;
        let key = path.as_deref().and_then(file_key);
        let parser = match &path {
            None => bundled()?,
            Some(path) => py
                .detach(|| load(path, key.as_ref()))
                .map_err(|err| load_error(path, err))?,
        };
        let relations = (parser.relations().iter())
            .map(|relation| PyString::new(py, relation).unbind())
            .collect();
        Ok(Parser {
            parser,
            path,
            key,
            relations,
        })
    }

    /// Анализаторы равны, если модель из одного файла (или обе - модель пакета). Тип проверяется здесь:
    /// PyO3 создает на него ошибку, и первая из них занимает ячейку (см. `_rusyntax`)
    fn __eq__(&self, other: &Bound<'_, PyAny>) -> Py<PyAny> {
        let py = other.py();
        let Ok(other) = other.cast::<Self>() else {
            return py.NotImplemented();
        };
        let other = other.get();
        let equal = match (&self.key, &other.key) {
            (Some(key), Some(other)) => key == other,
            _ => self.path == other.path,
        };
        PyBool::new(py, equal).to_owned().into_any().unbind()
    }

    fn __hash__(&self) -> u64 {
        let mut hasher = DefaultHasher::new();
        match &self.key {
            Some(key) => key.hash(&mut hasher),
            None => self.path.hash(&mut hasher),
        }
        hasher.finish()
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        match &self.path {
            None => Ok("Parser()".to_owned()),
            Some(path) => Ok(format!(
                "Parser({})",
                PyString::new(py, &path.to_string_lossy()).repr()?
            )),
        }
    }

    fn __copy__(slf: Bound<'_, Self>) -> Bound<'_, Self> {
        slf
    }

    fn __deepcopy__<'py>(slf: Bound<'py, Self>, _memo: &Bound<'py, PyAny>) -> Bound<'py, Self> {
        slf
    }

    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyTuple>)> {
        let py = slf.py();
        // Строка: Path из Python 3.13 другие версии не читают
        let path = slf.get().path.as_deref().map(Path::as_os_str);
        let args = PyTuple::new(py, [path.into_bound_py_any(py)?])?;
        Ok((slf.get_type().into_any(), args))
    }

    /// Абсолютный путь к файлу модели; None - модель пакета
    #[getter]
    fn path<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let to_python = |path: &PathBuf| {
            py.import("pathlib")?
                .call_method1("Path", (path.as_os_str(),))
        };
        self.path.as_ref().map(to_python).transpose()
    }

    /// Типы связей, которые выдает модель
    #[getter]
    fn relations(&self) -> Vec<String> {
        self.parser.relations().to_vec()
    }

    /// Описание модели: контрольная сумма crc32 (отличает одну модель от другой) и описание
    /// обучения из файла - релиз UD, трибанки, LAS на dev и т. д.
    #[getter]
    fn sources<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let sources = match self.parser.sources() {
            Some(text) => py
                .import("json")?
                .call_method1("loads", (text,))?
                .cast_into::<PyDict>()
                .map_err(|_| PyValueError::new_err("описание обучения модели - не объект JSON"))?,
            None => PyDict::new(py),
        };
        sources.set_item("crc32", format!("{:08x}", self.parser.checksum()))?;
        Ok(sources)
    }

    /// Разбор предложения
    ///
    /// Описание:
    ///     Вершина и связь каждого слова в том же порядке; у пустого предложения - пустой
    ///     список. Части речи, признаки и леммы - разметки UD, как у ruMorph; незнакомые модели
    ///     признаки пропускаются. Без леммы модель разбирает слово как с незнакомой леммой.
    ///     Разбор идет без GIL
    ///
    /// Аргументы:
    ///     words (Iterable[str]): Формы слов
    ///     upos (Iterable[str]): Части речи UD - одна из 17, заглавными буквами
    ///     feats (Iterable[str | Mapping[str, str] | None]): Признаки в записи CoNLL-U
    ///         (Case=Nom|Number=Sing) или словарем, как feats у ruMorph; `_`, пустая строка,
    ///         пустой словарь и None - без признаков
    ///     lemmas (Iterable[str | None] | None): Леммы слов, как lemma у ruMorph; None - без
    ///         леммы
    ///     probs (bool): Добавить вероятности вершины и типа связи по модели
    ///
    /// Вывод:
    ///     list[tuple[int, str]]: Номер вершины (0 - корень) и тип связи каждого слова; с probs -
    ///         четверки: еще вероятность вершины среди всех слов предложения и корня (у предложений
    ///         длиннее 1024 слов - среди 64 слов с каждой стороны, корня и вершины, которую
    ///         назначила сборка дерева) и вероятность типа связи при этой вершине среди связей,
    ///         кроме root (у связей по правилу - root корня и vocative упоминания @имя в начале
    ///         предложения - 1)
    ///
    /// Исключения:
    ///     ValueError: Если длины words, upos, feats и lemmas не совпадают или часть речи не
    ///         из 17 частей речи UD
    ///     TypeError: Если вход - не набор строк или probs не bool
    ///
    /// Пример использования:
    ///     >>> parser = Parser()
    ///     >>> parser.parse(["Спасибо", "!"], ["INTJ", "PUNCT"], [None, None], ["спасибо", "!"])
    ///     [(0, 'root'), (1, 'punct')]
    ///     >>> [(head, deprel, round(p, 3), round(q, 3)) for head, deprel, p, q in
    ///     ...  parser.parse(["Спасибо", "!"], ["INTJ", "PUNCT"], [None, None], probs=True)]
    ///     [(0, 'root', 1.0, 1.0), (1, 'punct', 1.0, 1.0)]
    #[pyo3(
        signature = (words, upos, feats, lemmas = None, *, probs = None),
        text_signature = "($self, words, upos, feats, lemmas=None, *, probs=False)"
    )]
    fn parse<'py>(
        &self,
        py: Python<'py>,
        words: &Bound<'py, PyAny>,
        upos: &Bound<'py, PyAny>,
        feats: &Bound<'py, PyAny>,
        lemmas: Option<&Bound<'py, PyAny>>,
        probs: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyList>> {
        let probs = flag(probs, "probs")?;
        let sentence = sentence(words, upos, feats, lemmas, None)?;
        let relations = parse_all(py, &self.parser, &[sentence])?;
        self.named(py, relations.first().map_or(&[], Vec::as_slice), probs)
    }

    /// Разбор нескольких предложений
    ///
    /// Описание:
    ///     То же, что parse для каждого предложения, но быстрее: предложения близкой длины
    ///     разбираются по четыре сразу. Разбор идет без GIL
    ///
    /// Аргументы:
    ///     sentences (Iterable[tuple]): Предложения - тройки (формы, части речи, признаки)
    ///         или четверки (формы, части речи, признаки, леммы), как у parse
    ///     probs (bool): Добавить вероятности вершины и типа связи, как у parse
    ///
    /// Вывод:
    ///     list[list[tuple[int, str]]]: Вершины и связи каждого предложения; с probs - четверки,
    ///         как у parse
    ///
    /// Исключения:
    ///     ValueError: Если у предложения не три или четыре набора, их длины не совпадают или
    ///         часть речи не из 17 частей речи UD
    ///     TypeError: Если вход - не набор строк или probs не bool
    ///
    /// Пример использования:
    ///     >>> Parser().parse_many([(["Спасибо", "!"], ["INTJ", "PUNCT"], ["_", "_"])])
    ///     [[(0, 'root'), (1, 'punct')]]
    #[pyo3(
        signature = (sentences, *, probs = None),
        text_signature = "($self, sentences, *, probs=False)"
    )]
    fn parse_many<'py>(
        &self,
        py: Python<'py>,
        sentences: &Bound<'py, PyAny>,
        probs: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Vec<Bound<'py, PyList>>> {
        let probs = flag(probs, "probs")?;
        let items = sentences
            .try_iter()
            .map_err(|_| type_error("Ожидается набор предложений", sentences))?;
        let mut parsed = Vec::new();
        for (number, item) in items.enumerate() {
            let item = item?;
            let parts: Vec<Bound<'_, PyAny>> = match item.try_iter() {
                Ok(parts) if !item.is_instance_of::<PyString>() => {
                    parts.collect::<PyResult<_>>()?
                }
                _ => {
                    return Err(type_error(
                        &format!("Предложение {number} должно быть тройкой или четверкой"),
                        &item,
                    ));
                }
            };
            let (words, upos, feats, lemmas) = match parts.as_slice() {
                [words, upos, feats] => (words, upos, feats, None),
                [words, upos, feats, lemmas] => (words, upos, feats, Some(lemmas)),
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "Предложение {number}: ожидается тройка (формы, части речи, признаки) или \
                         четверка с леммами, получено элементов: {}",
                        parts.len()
                    )));
                }
            };
            parsed.push(sentence(words, upos, feats, lemmas, Some(number))?);
        }
        (parse_all(py, &self.parser, &parsed)?.iter())
            .map(|relations| self.named(py, relations, probs))
            .collect()
    }

    /// Разбор документа сегментатора anySeg
    ///
    /// Описание:
    ///     Заполняет столбцы head и deprel слов документа; прежние значения заменяются. Части
    ///     речи, признаки и леммы берутся из столбцов upos, feats и lemma: документ должен быть
    ///     разобран морфологически, например rumorph.Analyzer().annotate(document); слово без
    ///     леммы разбирается, как у parse. Документ -
    ///     anyseg.Document или объект с теми же column, sentences (у предложения - words,
    ///     у слова - index) и set_columns. Расширенный граф (столбец deps) и пустые узлы
    ///     не меняются. Разбор идет без GIL
    ///
    /// Аргументы:
    ///     document (anyseg.Document): Документ
    ///     probs (bool): Вернуть вероятности вершины и типа связи по модели, как у parse
    ///
    /// Вывод:
    ///     list[tuple[float, float]] | None: С probs - вероятности вершины и типа связи каждого
    ///         слова документа по порядку, иначе None
    ///
    /// Исключения:
    ///     ValueError: Если у слова нет части речи, часть речи не из 17 частей речи UD или
    ///         предложения документа не идут подряд по всем его словам
    ///     TypeError: Если это не документ, столбцы документа не строки, номер слова
    ///         не целое число или probs не bool
    ///
    /// Пример использования:
    ///     >>> from anyseg import Segmenter
    ///     >>> from rumorph import Analyzer
    ///     >>> document = Segmenter("ru").segment("Мама мыла раму.")
    ///     >>> _ = Analyzer().annotate(document)
    ///     >>> Parser().annotate(document)
    ///     >>> [(word.form, word.head, word.deprel) for word in document.words]
    ///     [('Мама', 2, 'nsubj'), ('мыла', 0, 'root'), ('раму', 2, 'obj'), ('.', 2, 'punct')]
    ///     >>> [round(head, 2) for head, _ in Parser().annotate(document, probs=True)]
    ///     [1.0, 1.0, 1.0, 1.0]
    #[pyo3(
        signature = (document, *, probs = None),
        text_signature = "($self, document, *, probs=False)"
    )]
    fn annotate<'py>(
        &self,
        py: Python<'py>,
        document: &Bound<'py, PyAny>,
        probs: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Option<Bound<'py, PyList>>> {
        let probs = flag(probs, "probs")?;
        self.annotate_document(py, document, probs)
    }

    /// Разбор текста
    ///
    /// Описание:
    ///     Текст делится на предложения и слова сегментатором anySeg, слова получают лемму, часть
    ///     речи и признаки от ruMorph с контекстом, затем - вершину и тип связи (annotate).
    ///     Сегментатор и анализатор по умолчанию создаются один раз на процесс, при первом вызове
    ///     без своих, и общие для всех анализаторов; свои - например, со своими сокращениями или
    ///     словами - передаются параметрами
    ///
    /// Аргументы:
    ///     text (str): Текст
    ///     segmenter (anyseg.Segmenter | None): Сегментатор anySeg или объект с методом segment;
    ///         None - Segmenter("ru")
    ///     analyzer (rumorph.Analyzer | None): Морфологический анализатор ruMorph или объект
    ///         с методом annotate, который возвращает разобранный документ или None, если
    ///         заполнил данный; None - Analyzer()
    ///     probs (bool): Вернуть и вероятности вершины и типа связи слов, как у annotate
    ///
    /// Вывод:
    ///     anyseg.Document | tuple[anyseg.Document, list[tuple[float, float]]]: Документ
    ///         со столбцами lemma, upos, feats, head и deprel; с probs - и вероятности
    ///
    /// Исключения:
    ///     TypeError: Если текст не строка, у сегментатора нет segment, segment вернул не
    ///         документ, у анализатора нет annotate, annotate вернул не документ и не None или
    ///         probs не bool
    ///     ValueError: Если анализатор не поставил словам части речи
    ///
    /// Пример использования:
    ///     >>> document = Parser().parse_text("Мама мыла раму.")
    ///     >>> [(word.form, word.upos, word.head, word.deprel) for word in document.words]
    ///     [('Мама', 'NOUN', 2, 'nsubj'), ('мыла', 'VERB', 0, 'root'), ('раму', 'NOUN', 2, 'obj'), ('.', 'PUNCT', 2, 'punct')]
    ///     >>> document, probs = Parser().parse_text("Мама мыла раму.", probs=True)
    ///     >>> len(probs) == len(document.words)
    ///     True
    #[pyo3(
        signature = (text, *, segmenter = None, analyzer = None, probs = None),
        text_signature = "($self, text, *, segmenter=None, analyzer=None, probs=False)"
    )]
    fn parse_text<'py>(
        &self,
        py: Python<'py>,
        text: &Bound<'py, PyAny>,
        segmenter: Option<Bound<'py, PyAny>>,
        analyzer: Option<Bound<'py, PyAny>>,
        probs: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let probs = flag(probs, "probs")?;
        if !text.is_instance_of::<PyString>() {
            return Err(type_error("Текст должен быть строкой", text));
        }
        for (tool, method, what) in [
            (
                &segmenter,
                "segment",
                "segmenter: ожидается сегментатор anySeg (с методом segment)",
            ),
            (
                &analyzer,
                "annotate",
                "analyzer: ожидается анализатор ruMorph (с методом annotate)",
            ),
        ] {
            if let Some(tool) = tool
                && !tool.hasattr(method)?
            {
                return Err(type_error(what, tool));
            }
        }
        let segmenter = match segmenter {
            Some(segmenter) => segmenter,
            None => default_segmenter(py)?,
        };
        let analyzer = match analyzer {
            Some(analyzer) => analyzer,
            None => default_analyzer(py)?,
        };
        let document = segmenter.call_method1(PyString::intern(py, "segment"), (text,))?;
        if !is_document(&document)? {
            return Err(type_error(
                "segmenter: segment должен вернуть документ anySeg",
                &document,
            ));
        }
        let annotated = analyzer.call_method1(PyString::intern(py, "annotate"), (&document,))?;
        let document = if annotated.is_none() {
            document
        } else if is_document(&annotated)? {
            annotated
        } else {
            return Err(type_error(
                "analyzer: annotate должен вернуть документ anySeg или None",
                &annotated,
            ));
        };
        match self.annotate_document(py, &document, probs)? {
            Some(found) => (document, found).into_bound_py_any(py),
            None => Ok(document),
        }
    }
}

#[pymodule(gil_used = false)]
fn _rusyntax(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Функцию длины итератора PyO3 хранит в ячейке, которую при первом обращении занимает без GIL:
    // процесс, созданный fork в этот миг, ждал бы ее вечно. Она берется при импорте, а `intern!` и
    // `PathBuf` в ответе методов, у которых такие же ячейки, здесь не используются
    PyTuple::empty(m.py()).try_iter()?.size_hint();
    m.add("__version__", package_version())?;
    m.add_class::<Parser>()?;
    Ok(())
}
