"""Промпт модели, эталонный текст для дообучения и разбор ответа модели.

Один и тот же код строит текст и для дообучения (Kaggle-ноутбук импортирует этот модуль),
и для работы сервиса. Любое расхождение между ними, даже в переводе строки, ухудшает модель.

Формат ответа модели — простые строки, без JSON (JSON собирает сервис):
    строка 1           — диагноз
    строки 2 … n−1     — шаги-подсказки (2–4)
    последняя строка   — проверочный вопрос
Так модель пишет меньше токенов, а JSON не может оказаться сломанным.
"""

from __future__ import annotations

import re
from pathlib import Path

from app.leak import is_same_answer

# Неизменная часть промпта: стоит первой и кэшируется llama-server между запросами.
# Текст лежит в prompts/system.txt (одна строка); его же читает ноутбук дообучения.
SYSTEM = (Path(__file__).resolve().parent.parent / "prompts" / "system.txt").read_text(
    encoding="utf-8").strip()

SUBJECT_NAMES = {"math": "математика", "physics": "физика", "chemistry": "химия",
                 "informatics": "информатика"}

LABELS = {
    "ru": {"subject": "Предмет", "task": "Задача", "correct": "Верный ответ",
           "student": "Ответ ученика", "right": "верно", "wrong": "неверно",
           "answer_language": "Язык ответа: русский"},
    "kk": {"subject": "Пән", "task": "Есеп", "correct": "Дұрыс жауап",
           "student": "Оқушының жауабы", "right": "дұрыс", "wrong": "қате",
           "answer_language": "Жауап тілі: қазақша"},
}

HINT_SEPARATOR = " | "  # так подсказки разделены в data/*.csv; делить по голой «|» нельзя
_MARKER = re.compile(r"^\s*(?:[-•*]|\d{1,2}[.)]|(?:шаг|қадам)\s*\d{1,2}\s*[:.)-])\s+", re.I)


def clean(text) -> str:
    """Одна строка без лишних пробелов: переводы строк внутри поля ломают формат ответа."""
    return re.sub(r"\s+", " ", str(text if text is not None else "")).strip()


def language_of(row: dict) -> str:
    value = clean(row.get("language", "")).lower()
    return "kk" if value.startswith(("kk", "kz", "қаз", "каз")) else "ru"


def student_is_right(row: dict) -> bool:
    """Верен ли ответ ученика. Считается кодом, а не моделью."""
    return is_same_answer(clean(row.get("student_answer", "")), clean(row.get("correct_answer", "")))


def user_message(row: dict) -> str:
    lang = language_of(row)
    labels = LABELS[lang]
    subject = clean(row.get("subject", "")).lower()
    verdict = labels["right"] if student_is_right(row) else labels["wrong"]
    lines = []
    if subject:
        lines.append(f"{labels['subject']}: {SUBJECT_NAMES.get(subject, subject)}")
    lines += [
        f"{labels['task']}: {clean(row.get('task', ''))}",
        f"{labels['correct']}: {clean(row.get('correct_answer', ''))}",
        f"{labels['student']}: {clean(row.get('student_answer', ''))} ({verdict})",
        # указание языка — последней строкой и на языке ответа: так модель реже сбивается
        labels["answer_language"],
    ]
    return "\n".join(lines)


def build_messages(row: dict) -> list[dict]:
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_message(row)}]


def split_hints(text: str) -> list[str]:
    return [clean(h) for h in str(text).split(HINT_SEPARATOR) if clean(h)]


def target_text(row: dict) -> str:
    """Эталонный ответ записи в формате, который учится писать модель."""
    lines = [clean(row["ref_diagnosis"]), *split_hints(row["ref_hints"]), clean(row["ref_check"])]
    return "\n".join(lines)


def parse_output(text: str) -> tuple[str, list[str], str] | None:
    """Разбирает ответ модели: (диагноз, подсказки, проверочный вопрос) или None."""
    lines = [clean(_MARKER.sub("", line)) for line in str(text).splitlines()]
    lines = [line for line in lines if line]
    if len(lines) < 4:
        return None
    diagnosis, hints, check = lines[0], lines[1:-1], lines[-1]
    return diagnosis, hints, check
