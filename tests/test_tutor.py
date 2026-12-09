"""Проверки формата и защит на открытых данных. Запуск: python -m unittest discover tests"""

from __future__ import annotations

import csv
import unittest
from pathlib import Path

from app.guards import answer_language_ok, field_language_ok, leaks
from app.prompting import build_messages, parse_output, split_hints, student_is_right, target_text
from app.tutor import FALLBACK, Tutor, check_output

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


if __name__ == "__main__":
    unittest.main()
