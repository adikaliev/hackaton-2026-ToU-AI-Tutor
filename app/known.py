"""Знакома ли модели задача: сходство с задачами и эталонами, на которых она училась.

Модель дообучена на шаблонных задачах. На знакомых темах она отвечает близко к эталону,
а на незнакомых пишет уверенный, но неверный разбор (слепая оценка по рубрике ТЗ на
отложенных темах: около 14 баллов из 100 против 27 у осторожного общего ответа). Поэтому
сервис сверяет задачу и ответ модели с данными дообучения (data/train.csv, data/synth.csv);
если ни задача, ни ответ не похожи на знакомые, он отдаёт общий ответ по предмету
(app/safe.py). Пороги и логика — в app/tutor.py.

Сходство — доля общих троек символов (мера Жаккара) в тексте, где числа заменены на «0»:
задачи одного шаблона с разными числами дают сходство около 1.
"""

from __future__ import annotations

import csv
import os
import re
from pathlib import Path

from app.prompting import language_of, target_text

DATA_DIR = Path(os.getenv("TUTOR_DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
SOURCES = ("train.csv", "synth.csv")  # data/check.csv сюда не входит: он только для проверки

_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_SPACES = re.compile(r"\s+")


def trigrams(text: str) -> frozenset[str]:
    """Тройки символов текста без регистра и с числами, заменёнными на «0»."""
    text = _NUMBER.sub("0", str(text).lower().replace("−", "-"))
    text = _SPACES.sub(" ", text).strip()
    return frozenset(text[i:i + 3] for i in range(max(1, len(text) - 2)))


def best_similarity(grams: frozenset[str], pool: list[frozenset[str]]) -> float:
    """Наибольшее сходство с одним из текстов набора (0…1)."""
    best, size = 0.0, len(grams)
    for other in pool:
        # сходство не больше отношения размеров множеств: заведомо худшие не считаем
        if min(size, len(other)) <= best * max(size, len(other)):
            continue
        common = len(grams & other)
        score = common / (size + len(other) - common) if common else 0.0
        if score > best:
            best = score
    return best


class Known:
    """Задачи и эталонные ответы из данных дообучения, по языкам."""

    def __init__(self, data_dir: Path = DATA_DIR):
        tasks: dict[str, set] = {"ru": set(), "kk": set()}
        answers: dict[str, set] = {"ru": set(), "kk": set()}
        for name in SOURCES:
            path = Path(data_dir) / name
            if not path.exists():
                continue
            with path.open(encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    lang = language_of(row)
                    tasks[lang].add(trigrams(row["task"]))
                    answers[lang].add(trigrams(target_text(row)))
        self.tasks = {lang: sorted(pool, key=len) for lang, pool in tasks.items()}
        self.answers = {lang: sorted(pool, key=len) for lang, pool in answers.items()}
        # без данных проверка выключена: считаем любую задачу знакомой
        self.loaded = any(self.tasks.values())

    def task_similarity(self, task: str, lang: str) -> float:
        if not self.loaded:
            return 1.0
        return best_similarity(trigrams(task), self.tasks[lang])

    def answer_similarity(self, answer: str, lang: str) -> float:
        if not self.loaded:
            return 1.0
        return best_similarity(trigrams(answer), self.answers[lang])
