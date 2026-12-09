"""Общие функции для генераторов синтетических записей по новым темам.

Каждый модуль synth/<предмет>.py экспортирует список GENERATORS. Генератор — функция
gen(rng, lang, correct) -> Item: одна тема, один тип ошибки, числа случайные, верный ответ
вычислен кодом, неверный ответ получен из типичной ошибки по теме. Тексты эталонного
ответа репетитора пишутся на языке записи (ru или kk) в стиле data/train.csv.

Сборка и проверка всех генераторов: python -m synth.build
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction

MINUS = "−"  # в данных организаторов отрицательные числа пишутся с этим знаком


@dataclass
class Item:
    subject: str          # math, physics, chemistry, informatics
    level: str            # "старшая школа" или "вуз"
    topic: str            # название темы по-русски (как в train.csv, для обоих языков)
    language: str         # ru или kk
    task: str             # условие задачи на языке записи
    correct_answer: str   # верный ответ, вычисленный кодом
    student_answer: str   # ответ ученика: равен верному или получен из типичной ошибки
    error_type: str       # латинский идентификатор ошибки; "" если ответ верный
    diagnosis: str        # 1 предложение; для верного ответа начинается с "Верно:" / "Дұрыс:"
    hints: list[str] = field(default_factory=list)  # 3 подсказки при ошибке, 2 при верном ответе
    check: str = ""       # проверочный вопрос, заканчивается на "?"


def fmt(x: float | int | Fraction, digits: int = 2) -> str:
    """Число в формате данных: округление до digits знаков, запятая, без лишних нулей.

    Округление школьное: половина — вверх по модулю (31,25 -> 31,3), а не к чётному, как round().
    """
    exact = Decimal(str(float(x)))
    value = float(exact.quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))
    if abs(value - round(value)) < 10 ** (-digits - 2):
        text = str(int(round(value)))
    else:
        text = f"{value:.{digits}f}".rstrip("0").rstrip(".")
    text = text.replace(".", ",")
    return text.replace("-", MINUS) if text.startswith("-") else text


def pick(rng: random.Random, options: list):
    return options[rng.randrange(len(options))]


def lang_text(lang: str, ru: str, kk: str) -> str:
    return kk if lang == "kk" else ru
