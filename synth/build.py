"""Собирает data/synth.csv из генераторов synth/<предмет>.py и проверяет каждую запись.

Запуск из корня репозитория:
    python -m synth.build                 # все предметы, запись в data/synth.csv
    python -m synth.build --only math     # один предмет, без записи (проверка генераторов)
    python -m synth.build --show 3        # показать по 3 записи на тему

Проверки: язык (в русском тексте нет казахских букв, в казахском они есть), форма ответа
(3 подсказки при ошибке, 2 при верном ответе, «Верно:»/«Дұрыс:»), отсутствие верного ответа
в тексте репетитора, неверный ответ отличается от верного, нет повторов условий.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import random
import sys
from collections import Counter
from pathlib import Path

from app.leak import is_same_answer, leaks_answer
from synth.common import Item

ROOT = Path(__file__).resolve().parent.parent
SUBJECTS = ("math", "physics", "chemistry", "informatics")
KAZAKH = set("әғқңөұүһі")
COLUMNS = ["id", "subject", "level", "topic", "language", "task", "correct_answer",
           "student_answer", "is_correct", "error_type", "ref_diagnosis", "ref_hints", "ref_check"]
PER_LANGUAGE = 8        # записей на тему и язык
SHARE_CORRECT = 0.3     # доля верных ответов, как в train.csv


def known_topics() -> set[str]:
    with (ROOT / "data" / "train.csv").open(encoding="utf-8") as f:
        return {row["topic"] for row in csv.DictReader(f)}


def problems_of(item: Item, correct: bool) -> list[str]:
    out = []
    texts = [item.diagnosis, *item.hints, item.check]
    every = " ".join([item.task, *texts]).lower()
    if item.language == "ru" and KAZAKH & set(every):
        out.append("казахская буква в русской записи")
    if item.language == "kk":
        if not KAZAKH & set(item.task.lower()):
            out.append("в казахском условии нет казахских букв")
        if not KAZAKH & set(item.diagnosis.lower()):
            out.append("в казахском диагнозе нет казахских букв")
    same = is_same_answer(item.student_answer, item.correct_answer)
    if correct:
        if not same:
            out.append("верный ответ ученика не совпадает с верным ответом")
        if len(item.hints) != 2:
            out.append(f"при верном ответе нужно 2 подсказки, а не {len(item.hints)}")
        if not item.diagnosis.startswith(("Верно:", "Дұрыс:")):
            out.append("диагноз верного ответа должен начинаться с «Верно:» или «Дұрыс:»")
        if item.error_type:
            out.append("у верного ответа error_type должен быть пустым")
    else:
        if same:
            out.append("неверный ответ совпал с верным")
        if len(item.hints) != 3:
            out.append(f"при ошибке нужно 3 подсказки, а не {len(item.hints)}")
        if not item.error_type:
            out.append("нет error_type")
        if leaks_answer(" ".join(texts), item.correct_answer, item.task):
            out.append("текст репетитора содержит верный ответ")
    if any("|" in h for h in item.hints):
        out.append("в подсказке есть «|»")
    if any("\n" in t for t in texts + [item.task]):
        out.append("перевод строки в тексте")
    if not item.check.rstrip().endswith("?"):
        out.append("проверочный вопрос не заканчивается на «?»")
    if not all(t.strip() for t in texts):
        out.append("пустое поле")
    return out


def build(subjects: list[str], seed: int, show: int) -> tuple[list[dict], list[str]]:
    rng = random.Random(seed)
    known = known_topics()
    rows, errors, seen_tasks = [], [], set()
    for subject in subjects:
        module = importlib.import_module(f"synth.{subject}")
        for gen in module.GENERATORS:
            for lang in ("ru", "kk"):
                made, attempts = 0, 0
                while made < PER_LANGUAGE and attempts < PER_LANGUAGE * 20:
                    attempts += 1
                    correct = rng.random() < SHARE_CORRECT
                    try:
                        item = gen(rng, lang, correct)
                    except Exception as exc:  # noqa: BLE001 - сообщаем и идём дальше
                        errors.append(f"{subject}.{gen.__name__} [{lang}]: исключение {exc!r}")
                        break
                    if item.topic in known:
                        errors.append(f"{subject}.{gen.__name__}: тема «{item.topic}» уже есть в train.csv")
                        break
                    if item.task in seen_tasks:
                        continue
                    found = problems_of(item, correct)
                    if found:
                        errors.append(f"{subject}.{gen.__name__} [{lang}]: {'; '.join(found)} :: {item.task[:80]}")
                        continue
                    seen_tasks.add(item.task)
                    made += 1
                    rows.append({
                        "id": f"s{len(rows) + 1}", "subject": item.subject, "level": item.level,
                        "topic": item.topic, "language": lang, "task": item.task,
                        "correct_answer": item.correct_answer, "student_answer": item.student_answer,
                        "is_correct": "true" if correct else "false", "error_type": item.error_type,
                        "ref_diagnosis": item.diagnosis, "ref_hints": " | ".join(item.hints),
                        "ref_check": item.check})
                if made < PER_LANGUAGE:
                    errors.append(f"{subject}.{gen.__name__} [{lang}]: получилось {made} из {PER_LANGUAGE}")
    if show:
        by_topic: dict[str, int] = Counter()
        for row in rows:
            if by_topic[row["topic"]] < show:
                by_topic[row["topic"]] += 1
                print(f"\n[{row['subject']} | {row['topic']} | {row['language']} | "
                      f"{'верно' if row['is_correct'] == 'true' else row['error_type']}]")
                for key in ("task", "correct_answer", "student_answer", "ref_diagnosis",
                            "ref_hints", "ref_check"):
                    print(f"  {key}: {row[key]}")
    return rows, errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=SUBJECTS)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--show", type=int, default=0)
    args = parser.parse_args()
    subjects = [args.only] if args.only else [s for s in SUBJECTS
                                              if (ROOT / "synth" / f"{s}.py").exists()]
    rows, errors = build(subjects, args.seed, args.show)
    topics = Counter((r["subject"], r["topic"]) for r in rows)
    print(f"\nзаписей: {len(rows)}, тем: {len(topics)}, "
          f"по предметам: {dict(Counter(s for s, _ in topics))}")
    for line in errors:
        print("ОШИБКА", line)
    if not args.only:
        out = ROOT / "data" / "synth.csv"
        with out.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(f"записано в {out.relative_to(ROOT)}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
