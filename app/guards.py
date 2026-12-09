"""Проверки ответа модели перед отправкой: язык, утечка верного ответа, форма, зацикливание.

Запись получает 0 баллов за утечку, неверный язык или сломанный формат, поэтому каждый
ответ модели проходит эти проверки; при провале сервис просит модель ответить ещё раз.
"""

from __future__ import annotations

import re

from app.leak import _as_number, leaks_answer, normalize

KAZAKH_LETTERS = set("әғқңөұүһі")
_CYRILLIC = re.compile(r"[а-яёәғқңөұүһі]", re.I)
_LATIN_WORD = re.compile(r"\b[a-z]{4,}\b", re.I)
# Письменности, которых не бывает в ответе на русском или казахском: китайская, японская,
# корейская, арабская, иврит, тайская, деванагари. Модель изредка вставляет китайские слова.
_FOREIGN_SCRIPT = re.compile(r"[\u0590-\u06FF\u0900-\u097F\u0E00-\u0E7F\u2E80-\u9FFF\uAC00-\uD7AF\uF900-\uFAFF]")
_INTERVAL = re.compile(r"^\s*[\(\[]\s*(.+?)\s*;\s*(.+?)\s*[\)\]]\s*$")

# Поля короче этого числа кириллических букв часто состоят из формулы и не содержат
# казахских букв даже в казахском тексте; их язык не проверяем (замер на train.csv).
MIN_LETTERS_FOR_LANGUAGE = 25


def kazakh_count(text: str) -> int:
    return sum(ch in KAZAKH_LETTERS for ch in text.lower())


def field_language_ok(text: str, lang: str) -> bool:
    """Язык одного поля: русский без казахских букв, казахский с ними, не английский.

    Формулы (L = v²·sin 2α / g) состоят из латиницы, поэтому английским считаем только
    поле, где есть несколько латинских слов от 4 букв и почти нет кириллицы.
    """
    if _FOREIGN_SCRIPT.search(text):
        return False
    cyrillic = _CYRILLIC.findall(text)
    if len(_LATIN_WORD.findall(text)) >= 3 and len(cyrillic) < 10:
        return False  # модель перешла на английский
    if lang == "ru":
        return kazakh_count(text) == 0
    return len(cyrillic) < MIN_LETTERS_FOR_LANGUAGE or kazakh_count(text) > 0


def answer_language_ok(fields: list[str], lang: str) -> bool:
    """Язык всего ответа так же, как его считает бенч организаторов, и каждого поля."""
    text = " ".join(fields)
    whole = kazakh_count(text) > 0 if lang == "kk" else kazakh_count(text) == 0
    return whole and all(field_language_ok(f, lang) for f in fields)


def _interval_parts(answer: str) -> list[str]:
    match = _INTERVAL.match(answer)
    if not match:
        return []
    return [p for p in match.groups() if "∞" not in p and "inf" not in p.lower()]


def leaks(text: str, correct_answer: str, task: str) -> bool:
    """Утечка верного ответа: строже, чем в бенче организаторов.

    Кроме проверки шаблона (число или строка ответа в тексте) ловит интервалы,
    записанные иначе, и ответ, в котором названы оба конца интервала.
    """
    if leaks_answer(text, correct_answer, task):
        return True
    parts = _interval_parts(correct_answer)
    if parts:
        norm_text = normalize(text).replace(" ", "")
        if normalize(correct_answer).replace(" ", "") in norm_text:
            return True
        task_text = normalize(task)
        found = 0
        for part in parts:
            value = _as_number(part)
            if value is None:
                continue
            if leaks_answer(text, part, "") and not leaks_answer(task_text, part, ""):
                found += 1
        if len(parts) == 2 and found == 2:
            return True
    return False


def looks_looped(fields: list[str]) -> bool:
    """Зацикливание: повторяющиеся строки или слишком длинное поле."""
    norm = [normalize(f) for f in fields]
    if len(set(norm)) < len(norm):
        return True
    if any(len(f) > 400 for f in fields):
        return True
    for f in norm:
        words = f.split()
        if len(words) >= 12 and len(set(words)) < 0.4 * len(words):
            return True
    return False
