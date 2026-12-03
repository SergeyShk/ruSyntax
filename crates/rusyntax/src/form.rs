//! Форма слова для словаря модели: та же обычная запись слова, что у ruMorph (`normalized_input`
//! в `dictionary.rs` ruMorph), - парсер видит слово, которое разбирал ruMorph

use std::borrow::Cow;

/// Форма для словаря модели: обычная запись слова (`normalized_input`), строчные буквы, «ё» как «е»
pub(crate) fn normalize(form: &str) -> String {
    let normal = normalized_input(form).map_or(Cow::Borrowed(form), Cow::Owned);
    let lower = normal.to_lowercase();
    if lower.contains('ё') {
        lower.replace('ё', "е")
    } else {
        lower
    }
}

/// Слово в обычной записи: без невидимых символов (`visible`), знаки и буквы-двойники
/// (`normalized_marks`, `unified_script`) приведены к обычным. `None`, если менять нечего
fn normalized_input(input: &str) -> Option<String> {
    // Слово из видимых символов ASCII или из кириллицы с цифрами и знаками ASCII: менять нечего
    if input.bytes().all(|byte| matches!(byte, b' '..=b'~'))
        || input
            .chars()
            .all(|c| cyrillic(c) || matches!(c, ' '..='@' | '['..='`' | '{'..='~'))
    {
        return None;
    }
    let visible = visible(input);
    let word = visible.as_deref().unwrap_or(input);
    let decomposed = decomposed_diacritics(word);
    let split = decomposed.is_some();
    let word = decomposed.as_deref().unwrap_or(word);
    let unified = unified_script(word);
    let normal = normalized_marks(unified.as_deref().unwrap_or(word))
        .or(unified)
        .or(decomposed)
        .or(visible)?;
    // Гласная, разложенная в слове, которое не стало кириллическим («Тhérèse»), собирается обратно
    let normal = if split { recomposed(&normal) } else { normal };
    (normal != input).then_some(normal)
}

fn cyrillic(c: char) -> bool {
    matches!(c, 'а'..='я' | 'А'..='Я' | 'ё' | 'Ё')
}

/// Латинская гласная-двойник с ударением или «ë» в отрезке букв с кириллицей («сáд», «дóм»,
/// «ещë») - буква и знак: двойника затем меняет `unified_script`, а знак снимает или составляет
/// с буквой `normalized_marks`. Отрезок без кириллицы не меняется («café», «café-бар»); `None`,
/// если менять нечего
fn decomposed_diacritics(word: &str) -> Option<String> {
    let marked = |c: char| MARKED.iter().find(|&&(letter, _, _)| letter == c);
    if !word.chars().any(|c| marked(c).is_some()) {
        return None;
    }
    let mut normal = String::with_capacity(word.len() + 4);
    for run in word.split_inclusive(|c: char| !c.is_alphabetic()) {
        if !run.chars().any(cyrillic) {
            normal.push_str(run);
            continue;
        }
        for c in run.chars() {
            match marked(c) {
                Some(&(_, base, mark)) => normal.extend([base, mark]),
                None => normal.push(c),
            }
        }
    }
    (normal != word).then_some(normal)
}

/// Слово с латинскими гласными `MARKED`, снова собранными из буквы и знака
fn recomposed(word: &str) -> String {
    let mut normal = String::with_capacity(word.len());
    let mut chars = word.chars().peekable();
    while let Some(c) = chars.next() {
        let next = chars.peek().copied();
        match MARKED
            .iter()
            .find(|&&(_, base, mark)| base == c && Some(mark) == next)
        {
            Some(&(letter, _, _)) => {
                normal.push(letter);
                chars.next();
            }
            None => normal.push(c),
        }
    }
    normal
}

/// Латинские гласные-двойники с ударением и «ë»: буква, ее основа и знак
const MARKED: [(char, char, char); 18] = [
    ('á', 'a', '\u{301}'),
    ('à', 'a', '\u{300}'),
    ('é', 'e', '\u{301}'),
    ('è', 'e', '\u{300}'),
    ('ó', 'o', '\u{301}'),
    ('ò', 'o', '\u{300}'),
    ('ý', 'y', '\u{301}'),
    ('ỳ', 'y', '\u{300}'),
    ('ë', 'e', '\u{308}'),
    ('Á', 'A', '\u{301}'),
    ('À', 'A', '\u{300}'),
    ('É', 'E', '\u{301}'),
    ('È', 'E', '\u{300}'),
    ('Ó', 'O', '\u{301}'),
    ('Ò', 'O', '\u{300}'),
    ('Ý', 'Y', '\u{301}'),
    ('Ỳ', 'Y', '\u{300}'),
    ('Ë', 'E', '\u{308}'),
];

/// Слово без невидимых символов: управляющих, кроме пробельных, и символов форматирования
/// Unicode (Cf - мягкий перенос, нулевой пробел, BOM, метки направления текста); соединитель
/// и теги эмодзи убираются только из слова с буквой или цифрой. `None`, если убирать нечего
/// или видимых символов не останется
fn visible(word: &str) -> Option<String> {
    let alphanumeric = word.chars().any(char::is_alphanumeric);
    if !word.chars().any(|c| hidden(c, alphanumeric)) {
        return None;
    }
    let visible: String = word.chars().filter(|&c| !hidden(c, alphanumeric)).collect();
    visible
        .chars()
        .any(|c| !c.is_whitespace())
        .then_some(visible)
}

/// Символ, который `visible` убирает из слова; `alphanumeric` - в слове есть буква или цифра
fn hidden(c: char, alphanumeric: bool) -> bool {
    (c.is_control() && !c.is_whitespace()) || invisible(c) || (alphanumeric && emoji_format(c))
}

/// Символ форматирования (категория Unicode Cf): мягкий перенос, нулевые пробелы и соединители,
/// метки направления текста, BOM; кроме ZWJ и тегов, которые бывают внутри эмодзи
fn invisible(c: char) -> bool {
    matches!(
        c,
        '\u{00AD}'
            | '\u{0600}'..='\u{0605}'
            | '\u{061C}'
            | '\u{06DD}'
            | '\u{070F}'
            | '\u{0890}'..='\u{0891}'
            | '\u{08E2}'
            | '\u{180E}'
            | '\u{200B}'..='\u{200C}'
            | '\u{200E}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'..='\u{2064}'
            | '\u{2066}'..='\u{206F}'
            | '\u{FEFF}'
            | '\u{FFF9}'..='\u{FFFB}'
            | '\u{110BD}'
            | '\u{110CD}'
            | '\u{13430}'..='\u{1343F}'
            | '\u{1BCA0}'..='\u{1BCA3}'
            | '\u{1D173}'..='\u{1D17A}'
            | '\u{E0001}'
    )
}

/// Символы форматирования (Cf) составного эмодзи: соединитель ZWJ и теги флагов регионов
fn emoji_format(c: char) -> bool {
    matches!(c, '\u{200D}' | '\u{E0020}'..='\u{E007F}')
}

/// Буквы-двойники другой письменности в отрезке букв - письменностью отрезка: ее задают буквы
/// без двойника («eгo» с латинскими «e», «o» - «его», «ХХI» с кириллическими «Х» - «XXI»), а если
/// двойники все буквы - большинство, при равенстве кириллица («cтали» - «стали», «сedar» -
/// «cedar»). Отрезок с буквами без двойника обеих письменностей и отрезки через дефис или точку
/// («ТНК-BP», «Газета.ru») не меняются. `None`, если менять нечего
fn unified_script(word: &str) -> Option<String> {
    // Смешение возможно только в слове с латинской буквой и не-ASCII символом
    if word.is_ascii() || !word.bytes().any(|byte| byte.is_ascii_alphabetic()) {
        return None;
    }
    let chars: Vec<char> = word.chars().collect();
    let mut normal = String::with_capacity(word.len());
    let mut changed = false;
    let mut at = 0;
    while at < chars.len() {
        let start = at;
        // Комбинирующие знаки - внутри отрезка: их убирают после приведения
        while at < chars.len()
            && (chars[at].is_alphabetic() || matches!(chars[at], '\u{300}'..='\u{36F}'))
        {
            at += 1;
        }
        let run = &chars[start..at];
        let latin = |c: char| c.is_ascii_alphabetic();
        // «ѐ» и «ѝ» - кириллица: знак ударения в них снимается уже после приведения
        let cyrillic_run = |c: char| cyrillic(c) || matches!(c, 'ѐ' | 'ѝ' | 'Ѐ' | 'Ѝ');
        let count = |script: &dyn Fn(char) -> bool, own: bool| {
            run.iter()
                .filter(|&&c| script(c) && own != has_twin(c))
                .count()
        };
        let (latin_own, cyrillic_own) = (count(&latin, true), count(&cyrillic_run, true));
        let latin_all = latin_own + count(&latin, false);
        let cyrillic_all = cyrillic_own + count(&cyrillic_run, false);
        let to_cyrillic = match (latin_own > 0, cyrillic_own > 0) {
            (true, true) => None,
            (true, false) => Some(false),
            (false, true) => Some(true),
            (false, false) => Some(cyrillic_all >= latin_all),
        };
        let unified: Option<String> = to_cyrillic
            .filter(|_| latin_all > 0 && cyrillic_all > 0)
            .and_then(|to_cyrillic| {
                run.iter()
                    .map(|&c| match (to_cyrillic, latin(c), cyrillic(c)) {
                        (true, true, _) => twin(c, LATIN_TWINS, CYRILLIC_TWINS),
                        (false, _, true) => twin(c, CYRILLIC_TWINS, LATIN_TWINS),
                        _ => Some(c),
                    })
                    .collect()
            });
        match unified {
            Some(unified) => {
                normal.push_str(&unified);
                changed = true;
            }
            None => normal.extend(run),
        }
        if at < chars.len() {
            normal.push(chars[at]);
            at += 1;
        }
    }
    changed.then_some(normal)
}

/// Есть ли у буквы двойник другой письменности
fn has_twin(c: char) -> bool {
    LATIN_TWINS.contains(c) || CYRILLIC_TWINS.contains(c)
}

/// Латинские буквы, которые пишутся как кириллические, и их кириллические двойники
const LATIN_TWINS: &str = "aceopxyABCEHKMOPTXY";
const CYRILLIC_TWINS: &str = "асеорхуАВСЕНКМОРТХУ";

/// Двойник буквы `c` из `from` в `to`
fn twin(c: char, from: &str, to: &str) -> Option<char> {
    let index = from.chars().position(|known| known == c)?;
    to.chars().nth(index)
}

/// Слово в составленной записи, с обычным дефисом и без знаков ударения: «и» со знаком краткой
/// и «е» с диерезисом (разложенный Unicode, NFD) - «й» и «ё», неразрывный дефис и дефис U+2010 -
/// «-», «ѐ» и «ѝ» (знак ударения в составленной букве) - «е» и «и»; знак ударения после
/// кириллической буквы убирается. `None`, если менять нечего
fn normalized_marks(word: &str) -> Option<String> {
    const MARKS: [char; 10] = [
        '\u{306}', '\u{308}', '\u{2010}', '\u{2011}', '\u{300}', '\u{301}', 'ѐ', 'ѝ', 'Ѐ', 'Ѝ',
    ];
    if !word.contains(MARKS) {
        return None;
    }
    let mut normal = String::with_capacity(word.len());
    for c in word.chars() {
        let last = normal.chars().last();
        let composed = match (last, c) {
            (Some('и'), '\u{306}') => Some('й'),
            (Some('И'), '\u{306}') => Some('Й'),
            (Some('е'), '\u{308}') => Some('ё'),
            (Some('Е'), '\u{308}') => Some('Ё'),
            _ => None,
        };
        let stress = matches!(c, '\u{300}' | '\u{301}') && last.is_some_and(cyrillic);
        match (composed, c) {
            (Some(letter), _) => {
                normal.pop();
                normal.push(letter);
            }
            (None, '\u{2010}' | '\u{2011}') => normal.push('-'),
            (None, 'ѐ') => normal.push('е'),
            (None, 'ѝ') => normal.push('и'),
            (None, 'Ѐ') => normal.push('Е'),
            (None, 'Ѝ') => normal.push('И'),
            (None, _) if stress => {}
            (None, c) => normal.push(c),
        }
    }
    (normal != word).then_some(normal)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_lowercases_and_drops_yo() {
        assert_eq!(normalize("ЁЛКА"), "елка");
        assert_eq!(normalize("Её"), "ее");
    }

    #[test]
    fn normalize_is_the_plain_word() {
        // Знаки ударения, разложенные «й» и «ё» (NFD), невидимые символы и буквы-двойники
        assert_eq!(normalize("Дя\u{301}дя"), "дядя");
        assert_eq!(normalize("И\u{301}горь"), "игорь");
        assert_eq!(normalize("и\u{306}од"), "йод");
        assert_eq!(normalize("Е\u{308}лка"), "елка");
        assert_eq!(normalize("при\u{ad}вет"), "привет");
        assert_eq!(normalize("cтали"), "стали");
        assert_eq!(normalize("ещë"), "еще");
        assert_eq!(normalize("сáд"), "сад");
        assert_eq!(normalize("café"), "café");
    }

    #[test]
    fn normalizes_marks_and_invisible_characters() {
        assert_eq!(normalized_input("Москва\u{301}"), Some("Москва".into()));
        assert_eq!(normalized_input("за\u{300}мок"), Some("замок".into()));
        assert_eq!(normalized_input("при\u{ad}вет"), Some("привет".into()));
        assert_eq!(normalized_input("при\u{2060}вет"), Some("привет".into()));
        assert_eq!(normalized_input("\u{feff}привет"), Some("привет".into()));
        // Знак ударения в составленной букве (NFC): «ѐ» и «ѝ»
        assert_eq!(normalized_input("вс\u{450}"), Some("все".into()));
        assert_eq!(normalized_input("\u{40d}ван"), Some("Иван".into()));
        assert_eq!(normalized_input("\u{400}\u{45d}"), Some("Еи".into()));
        // Буквы-двойники - письменностью большинства букв отрезка
        assert_eq!(normalized_input("cтали"), Some("стали".into()));
        assert_eq!(normalized_input("Рoccия"), Some("Россия".into()));
        assert_eq!(normalized_input("сedar"), Some("cedar".into()));
        assert_eq!(normalized_input("ХIX-го"), Some("XIX-го".into()));
        assert_eq!(normalized_input("cтa\u{301}ли"), Some("стали".into()));
        // Латинская гласная с ударением в составленной букве (NFC) - кириллической без него,
        // латинская «ë» - «ё»; отрезок без кириллицы не меняется
        assert_eq!(normalized_input("сáд"), Some("сад".into()));
        assert_eq!(normalized_input("ДÓМ"), Some("ДОМ".into()));
        assert_eq!(normalized_input("Москвà"), Some("Москва".into()));
        assert_eq!(normalized_input("сáд-огород"), Some("сад-огород".into()));
        assert_eq!(normalized_input("ещë"), Some("ещё".into()));
        assert_eq!(normalized_input("Ëлка"), Some("Ёлка".into()));
        assert_eq!(normalized_input("café"), None);
        assert_eq!(normalized_input("café-бар"), None);
        // Письменность задают буквы без двойника, а не большинство
        assert_eq!(normalized_input("eгo"), Some("его".into()));
        assert_eq!(normalized_input("Hoвocти"), Some("Новости".into()));
        assert_eq!(normalized_input("ХХI"), Some("XXI".into()));
        assert_eq!(normalized_input("СаМgВ6O8"), Some("CaMgB6O8".into()));
        // Мягкий перенос и соединитель слов не делят отрезок
        assert_eq!(normalized_input("в\u{2060}ceх"), Some("всех".into()));
        assert_eq!(normalized_input("дoм\u{ad}a"), Some("дома".into()));
        // Управляющие символы, кроме пробельных, и символы форматирования убираются; соединитель
        // эмодзи - только в слове с буквой или цифрой
        assert_eq!(normalized_input("это\u{7f}"), Some("это".into()));
        assert_eq!(normalized_input("ab\u{0}c"), Some("abc".into()));
        assert_eq!(normalized_input("\u{9f}2026"), Some("2026".into()));
        assert_eq!(normalized_input("это\u{200D}"), Some("это".into()));
        assert_eq!(normalized_input("!\u{200B}"), Some("!".into()));
        assert_eq!(
            normalized_input("\u{202B}مرحبا\u{202C}"),
            Some("مرحبا".into())
        );
        for word in [
            "\u{1F468}\u{200D}\u{1F4BB}",
            "при\nвет",
            "\u{200B}",
            "\u{ad} ",
            "",
        ] {
            assert_eq!(normalized_input(word), None, "{word:?}");
        }
        assert_eq!(normalized_input("p\u{450}"), Some("ре".into()));
        for word in ["ТНК-BP", "T-клетки", "Газета.ru", "Юрiю", "iPhone", "стали"]
        {
            assert_eq!(normalized_input(word), None, "{word}");
        }
        // Знак ударения после латинской буквы - не ударение русского слова
        assert_eq!(normalized_input("cafe\u{301}"), None);
        assert_eq!(normalized_input("Москва"), None);
    }
}
