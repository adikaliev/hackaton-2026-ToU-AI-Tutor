"""Проверки формата и защит на открытых данных. Запуск: python -m unittest discover tests"""

from __future__ import annotations

import csv
import re
import unittest
from pathlib import Path

from app.guards import answer_language_ok, field_language_ok, leaks
from app.known import Known
from app.prompting import build_messages, parse_output, split_hints, student_is_right, target_text
from app.safe import FALLBACK, SAFE, safe_texts
from app.tutor import UNKNOWN_TASK_SIM, Tutor, check_output

ROOT = Path(__file__).resolve().parent.parent


def rows(name: str) -> list[dict]:
    with (ROOT / "data" / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


class FormatTest(unittest.TestCase):
    def test_reference_round_trip(self):
        for row in rows("train.csv"):
            diagnosis, hints, check = parse_output(target_text(row))
            self.assertEqual(hints, split_hints(row["ref_hints"]), row["id"])
            self.assertEqual(len(hints), 3 if row["is_correct"] == "false" else 2, row["id"])

    def test_hint_separator_keeps_modulus_bars(self):
        hints = split_hints("|a + bi| = √(a² + b²) | Раскрывать скобки в степени не нужно")
        self.assertEqual(hints, ["|a + bi| = √(a² + b²)", "Раскрывать скобки в степени не нужно"])

    def test_verdict_is_computed_like_the_data(self):
        for row in rows("train.csv") + rows("check.csv"):
            self.assertEqual(student_is_right(row), row["is_correct"] == "true", row["id"])

    def test_prompt_has_only_request_fields(self):
        row = rows("train.csv")[0]
        request = {k: row[k] for k in ("id", "subject", "language", "task", "correct_answer",
                                       "student_answer")}
        self.assertEqual(build_messages(row), build_messages(request))


class GuardTest(unittest.TestCase):
    def test_every_reference_passes_the_guards(self):
        for row in rows("train.csv") + rows("check.csv"):
            checked = check_output(target_text(row), row)
            self.assertEqual(checked.problems, [], f"{row['id']}: {checked.problems}")

    def test_synthetic_rows_pass_the_guards(self):
        # data/synth.csv строит synth/build.py; верность ответа и проверки — как у эталонов
        if not (ROOT / "data" / "synth.csv").exists():
            self.skipTest("нет data/synth.csv")
        known = {row["topic"] for row in rows("train.csv") + rows("check.csv")}
        for row in rows("synth.csv"):
            self.assertNotIn(row["topic"], known, row["id"])
            self.assertEqual(student_is_right(row), row["is_correct"] == "true", row["id"])
            checked = check_output(target_text(row), row)
            self.assertEqual(checked.problems, [], f"{row['id']}: {checked.problems}")

    def test_fallback_passes_the_guards(self):
        for (lang, right), (diagnosis, hints, check) in FALLBACK.items():
            self.assertTrue(answer_language_ok([diagnosis, *hints, check], lang), (lang, right))

    def test_safe_answers_pass_the_guards(self):
        self.assertEqual(len(SAFE), 16)  # 4 предмета × 2 языка × верно/неверно
        for (subject, lang, right), (diagnosis, hints, check) in SAFE.items():
            key = (subject, lang, right)
            self.assertTrue(answer_language_ok([diagnosis, *hints, check], lang), key)
            self.assertEqual(len(hints), 2 if right else 3, key)
            self.assertFalse(re.search(r"\d", " ".join([diagnosis, *hints, check])), key)
            # тот же текст в формате модели проходит все проверки сервиса
            row = {"language": lang, "subject": subject, "task": "x", "correct_answer": "5",
                   "student_answer": "5" if right else "4"}
            self.assertEqual(check_output("\n".join([diagnosis, *hints, check]), row).problems, [], key)

    def test_safe_answer_never_leaks(self):
        # на всех открытых записях, включая ответы-слова, общий ответ не содержит верного
        for row in rows("train.csv") + rows("check.csv"):
            diagnosis, hints, check = safe_texts(row)
            if not student_is_right(row):
                text = " ".join([diagnosis, *hints, check])
                self.assertFalse(leaks(text, row["correct_answer"], row["task"]), row["id"])
        row = {"language": "ru", "subject": "physics", "task": "Что связывает эти величины?",
               "correct_answer": "закон", "student_answer": "формула"}
        diagnosis, hints, check = safe_texts(row)
        self.assertFalse(leaks(" ".join([diagnosis, *hints, check]), "закон", row["task"]))

    def test_interval_leaks(self):
        task = "Решите неравенство: log₀,₅(x + 4) > −5."
        self.assertTrue(leaks("Ответ: (−4; 28)", "(−4; 28)", task))
        self.assertTrue(leaks("x лежит между -4 и 28", "(−4; 28)", "Решите неравенство."))
        self.assertFalse(leaks("Не забудь про ОДЗ: аргумент больше нуля", "(−4; 28)", task))

    def test_foreign_script_rejected(self):
        # так выглядел ответ модели на незнакомую тему: китайское слово внутри казахского
        self.assertFalse(field_language_ok("Инверсиялық压强 p = nRT/V", "kk"))
        self.assertTrue(field_language_ok("Қысым p = nRT/V, ал Δp = p₂ − p₁", "kk"))

    def test_number_leaks(self):
        self.assertTrue(leaks("Получится 2.13 м/с", "2,13", "Найдите скорость."))
        self.assertFalse(leaks("Запиши импульс до удара", "2,13", "Найдите скорость."))

    def test_wrong_language_is_rejected(self):
        row = {"language": "ru", "task": "x", "correct_answer": "5", "student_answer": "4"}
        kk = "Сен формуланы қате қолдандың.\nШартты оқы\nФормуланы жаз\nТексердің бе?"
        self.assertIn("diagnosis", check_output(kk, row).problems)

    def test_rule_backend_answers(self):
        tutor = Tutor(backend="rule")
        for row in rows("check.csv")[:10]:
            answer, _ = tutor.answer(row)
            self.assertTrue(answer.diagnosis and len(answer.hint_steps) >= 2 and answer.check_question)


class FakeBackend:
    """Вместо модели: отдаёт заданный текст и считает обращения."""

    def __init__(self, text: str):
        self.text, self.calls = text, 0

    def generate(self, row: dict, options: dict, timeout: float) -> tuple[str, str]:
        self.calls += 1
        return self.text, "stop"


class UnknownTaskTest(unittest.TestCase):
    UNSEEN = {"id": "u1", "subject": "physics", "language": "ru",
              "task": "Линза даёт действительное изображение предмета на экране. Во сколько раз "
                      "изображение больше предмета, если предмет стоит в 30 см от линзы, а экран — "
                      "в 90 см от неё?",
              "correct_answer": "3", "student_answer": "60"}

    @classmethod
    def setUpClass(cls):
        cls.known = Known()

    def tutor(self, text: str) -> Tutor:
        tutor = Tutor(backend="rule")
        tutor.backend = FakeBackend(text)
        return tutor

    def test_open_tasks_are_known(self):
        # проверочные записи в данные сходства не входят, но их темы знакомы
        for row in rows("check.csv"):
            sim = self.known.task_similarity(row["task"], row["language"])
            self.assertGreaterEqual(sim, UNKNOWN_TASK_SIM, row["id"])
        for row in rows("train.csv")[::40]:
            self.assertEqual(self.known.task_similarity(row["task"], row["language"]), 1.0)
            self.assertEqual(self.known.answer_similarity(target_text(row), row["language"]), 1.0)

    def test_numbers_do_not_matter(self):
        row = rows("train.csv")[0]
        other = re.sub(r"\d+", "7", row["task"])
        self.assertEqual(self.known.task_similarity(other, row["language"]), 1.0)

    def test_model_answer_is_kept_for_a_known_task(self):
        row = rows("check.csv")[0]
        twin = next(r for r in rows("train.csv") if r["topic"] == row["topic"]
                    and r["language"] == row["language"] and r["is_correct"] == row["is_correct"])
        tutor = self.tutor(target_text(twin))
        answer, _ = tutor.answer(row)
        if not leaks(answer.text(), row["correct_answer"], row["task"]):
            self.assertEqual(tutor.backend.calls, 1)
            self.assertNotEqual(answer.diagnosis, safe_texts(row)[0])

    def test_unseen_task_with_a_strange_answer_gets_the_safe_answer(self):
        self.assertLess(self.known.task_similarity(self.UNSEEN["task"], "ru"), UNKNOWN_TASK_SIM)
        tutor = self.tutor("Ты перепутал фокус и расстояние.\nЗапиши формулу линзы\n"
                           "Подставь данные\nЧему равно увеличение?")
        answer, _ = tutor.answer(self.UNSEEN)
        self.assertEqual(tutor.backend.calls, 1)  # модель спросили один раз, повтора нет
        self.assertEqual((answer.diagnosis, answer.hint_steps, answer.check_question),
                         safe_texts(self.UNSEEN))

    def test_unseen_task_with_a_broken_answer_is_not_retried(self):
        tutor = self.tutor("одна строка")
        answer, _ = tutor.answer(self.UNSEEN)
        self.assertEqual(tutor.backend.calls, 1)
        self.assertEqual(answer.diagnosis, safe_texts(self.UNSEEN)[0])

    def test_reworded_task_keeps_an_answer_close_to_a_reference(self):
        # та же тема другими словами: условие не похоже, но ответ модели — как эталон
        row = {"id": "u2", "subject": "physics", "language": "ru",
               "task": "Мальчик тянет санки. Что получится, если посчитать по формуле?",
               "correct_answer": "777", "student_answer": "778"}
        self.assertLess(self.known.task_similarity(row["task"], "ru"), UNKNOWN_TASK_SIM)
        reference = next(r for r in rows("train.csv") if r["language"] == "ru"
                         and r["subject"] == "physics" and r["is_correct"] == "false")
        tutor = self.tutor(target_text(reference))
        answer, _ = tutor.answer(row)
        self.assertEqual(tutor.backend.calls, 1)
        self.assertEqual(answer.diagnosis, reference["ref_diagnosis"])

    def test_no_data_means_no_guard(self):
        empty = Known(ROOT / "prompts")
        self.assertFalse(empty.loaded)
        self.assertEqual(empty.task_similarity(self.UNSEEN["task"], "ru"), 1.0)


if __name__ == "__main__":
    unittest.main()
