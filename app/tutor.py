"""ИИ-репетитор: запись -> промпт -> модель -> проверки -> JSON-ответ.

Бэкенды (переменная окружения TUTOR_BACKEND):
  rule      — без модели, общий ответ; проверка, что сервис и бенч работают.
  hf        — transformers (локально, для отладки). Модель: MODEL_ID (имя на HF или папка).
  llamacpp  — llama-server (OpenAI-совместимый API) по адресу LLAMA_URL; так работает образ.

Модель пишет ответ простыми строками (формат описан в app/prompting.py), сервис проверяет
язык, утечку верного ответа и форму, при провале просит модель ответить ещё раз, а JSON
собирает сам. Верен ли ответ ученика, считает код, а не модель.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field

from app.guards import answer_language_ok, field_language_ok, leaks, looks_looped
from app.prompting import build_messages, clean, language_of, parse_output, student_is_right

DEFAULT_MODEL_ID = "Qwen/Qwen3.5-0.8B"
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "240"))
# Время на один ответ. Лимит ТЗ — 30 с на запись; повтор запускаем, только если хватает запаса.
DEADLINE_S = float(os.getenv("TUTOR_DEADLINE_S", "25"))
RETRY_MIN_LEFT_S = float(os.getenv("TUTOR_RETRY_MIN_LEFT_S", "10"))
# Первая попытка — жадная (как при обучении), повтор — с небольшой случайностью.
ATTEMPTS = ({"temperature": 0.0}, {"temperature": 0.7, "top_p": 0.9, "seed": 2026})


@dataclass
class TutorAnswer:
    diagnosis: str
    hint_steps: list[str] = field(default_factory=list)
    check_question: str = ""

    def to_dict(self) -> dict:
        return {"diagnosis": self.diagnosis, "hint_steps": self.hint_steps,
                "check_question": self.check_question}

    def text(self) -> str:
        return " ".join([self.diagnosis, *self.hint_steps, self.check_question])


def parse_answer(raw: str) -> TutorAnswer | None:
    """Разбор JSON-ответа сервиса (им пользуется бенч организаторов)."""
    match = re.search(r"\{.*\}", raw, flags=re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    hints = data.get("hint_steps", [])
    if isinstance(hints, str):
        hints = [hints]
    if not isinstance(data.get("diagnosis"), str) or not isinstance(hints, list):
        return None
    return TutorAnswer(data["diagnosis"].strip(), [str(h).strip() for h in hints if str(h).strip()],
                       str(data.get("check_question", "")).strip())


# ---------------------------------------------------------------- запасной ответ

# Нужен, только если модель дважды подряд не дала годного ответа: пустой ответ — это 0 баллов.
FALLBACK = {
    ("ru", False): (
        "Твой ответ не совпадает с верным: в одном из шагов решения допущена ошибка.",
        ["Выпиши, что дано в условии и что нужно найти",
         "Вспомни формулу или правило, которое связывает эти величины",
         "Выполни вычисления по шагам и проверь каждое действие"],
        "Какое правило или формулу ты применил на первом шаге и подходит ли оно к этой задаче?"),
    ("kk", False): (
        "Сенің жауабың дұрыс жауаппен сәйкес келмейді: шешудің бір қадамында қате бар.",
        ["Есептің шартында не берілгенін және нені табу керегін жаз",
         "Осы шамаларды байланыстыратын формуланы немесе ережені еске түсір",
         "Есептеулерді қадам бойынша орындап, әр әрекетті тексер"],
        "Бірінші қадамда қандай ережені қолдандың және ол осы есепке сәйкес келе ме?"),
    ("ru", True): (
        "Верно: ответ совпадает с верным, ход решения правильный.",
        ["Проверь, что единицы измерения и округление соответствуют условию",
         "Попробуй объяснить, почему выбранный способ решения подходит к задаче"],
        "Сработает ли твой способ, если изменить числа в условии?"),
    ("kk", True): (
        "Дұрыс: жауабың дұрыс жауаппен сәйкес келеді, шешу жолы дұрыс.",
        ["Өлшем бірліктері мен дөңгелектеу шартқа сәйкес екенін тексер",
         "Таңдаған шешу тәсілің неге осы есепке сәйкес келетінін түсіндіріп көр"],
        "Шарттағы сандарды өзгертсе, сенің тәсілің жұмыс істей ме?"),
}


# ---------------------------------------------------------------- проверка ответа модели

@dataclass
class Checked:
    """Ответ модели после проверок: годные поля и список проблем."""
    diagnosis: str = ""
    hints: list[str] = field(default_factory=list)
    check: str = ""
    problems: list[str] = field(default_factory=list)


def check_output(raw: str, row: dict, finish_reason: str = "stop") -> Checked:
    lang = language_of(row)
    parsed = parse_output(raw)
    if parsed is None:
        return Checked(problems=["format"])
    diagnosis, hints, check = parsed
    out = Checked()
    if finish_reason == "length":
        out.problems.append("truncated")
    if looks_looped([diagnosis, *hints, check]):
        out.problems.append("loop")
    wrong = not student_is_right(row)
    correct, task = clean(row.get("correct_answer", "")), clean(row.get("task", ""))

    def usable(text: str) -> bool:
        if not field_language_ok(text, lang):
            return False
        return not (wrong and leaks(text, correct, task))

    out.diagnosis = diagnosis if usable(diagnosis) else ""
    out.hints = [h for h in hints if usable(h)][:4]
    # 5% эталонных проверочных заданий — повеление без «?» («Найди другой путь…»), это норма
    out.check = check if usable(check) else ""
    if not out.diagnosis:
        out.problems.append("diagnosis")
    if len(out.hints) < 2:
        out.problems.append("hints")
    if not out.check:
        out.problems.append("check")
    if not out.problems and not answer_language_ok([out.diagnosis, *out.hints, out.check], lang):
        out.problems.append("language")
    return out


def assemble(row: dict, attempts: list[Checked]) -> TutorAnswer:
    """Собирает ответ из годных полей попыток; чего нет — берёт из запасного ответа."""
    lang = language_of(row)
    diagnosis, hints, check = FALLBACK[(lang, student_is_right(row))]
    for a in reversed(attempts):  # раньше идущие попытки важнее: они перезаписывают поздние
        if a.diagnosis and "loop" not in a.problems:
            diagnosis = a.diagnosis
        if len(a.hints) >= 2 and "loop" not in a.problems:
            hints = a.hints
        if a.check and "loop" not in a.problems:
            check = a.check
    answer = TutorAnswer(diagnosis, list(hints), check)
    if not answer_language_ok([answer.diagnosis, *answer.hint_steps, answer.check_question], lang):
        d, h, c = FALLBACK[(lang, student_is_right(row))]
        answer = TutorAnswer(d, list(h), c)
    return answer


# ---------------------------------------------------------------- бэкенды

class RuleBackend:
    """Без модели: общий ответ. Нужен, чтобы проверить, что сервис и бенч работают."""

    def generate(self, row: dict, options: dict, timeout: float) -> tuple[str, str]:
        diagnosis, hints, check = FALLBACK[(language_of(row), student_is_right(row))]
        return "\n".join([diagnosis, *hints, check]), "stop"


class HFBackend:
    """transformers. На CPU медленно — для отладки; метрики считайте через llamacpp."""

    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_id = os.getenv("MODEL_ID", DEFAULT_MODEL_ID)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
        self.model = self.model.to(self.device).eval()

    def generate(self, row: dict, options: dict, timeout: float) -> tuple[str, str]:
        import torch

        prompt = self.tokenizer.apply_chat_template(
            build_messages(row), tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        temperature = options.get("temperature", 0.0)
        sampling = {"do_sample": True, "temperature": temperature,
                    "top_p": options.get("top_p", 1.0)} if temperature > 0 else {"do_sample": False}
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, **sampling)
        new = out[0][inputs["input_ids"].shape[1]:]
        reason = "length" if len(new) >= MAX_NEW_TOKENS else "stop"
        return self.tokenizer.decode(new, skip_special_tokens=True), reason


class LlamaCppBackend:
    """llama-server внутри Docker-образа (OpenAI-совместимый /v1/chat/completions)."""

    def __init__(self):
        import requests

        self.session = requests.Session()
        self.url = os.getenv("LLAMA_URL", "http://127.0.0.1:8081") + "/v1/chat/completions"

    def generate(self, row: dict, options: dict, timeout: float) -> tuple[str, str]:
        resp = self.session.post(self.url, timeout=timeout, json={
            "messages": build_messages(row),
            "max_tokens": MAX_NEW_TOKENS,
            # Qwen3.5 по умолчанию «думает» перед ответом; модель обучена без этого
            "chat_template_kwargs": {"enable_thinking": False},
            **options,
        })
        resp.raise_for_status()
        choice = resp.json()["choices"][0]
        return choice["message"]["content"] or "", choice.get("finish_reason") or "stop"


BACKENDS = {"rule": RuleBackend, "hf": HFBackend, "llamacpp": LlamaCppBackend}


class Tutor:
    def __init__(self, backend: str | None = None):
        name = backend or os.getenv("TUTOR_BACKEND", "rule")
        self.backend = BACKENDS[name]()

    def answer(self, row: dict) -> tuple[TutorAnswer, str]:
        """Возвращает (ответ, сырые тексты модели). Ответ есть всегда, даже при сбое модели."""
        start = time.monotonic()
        row = {key: clean(value) for key, value in row.items()}
        attempts: list[Checked] = []
        raws: list[str] = []
        for number, options in enumerate(ATTEMPTS):
            left = DEADLINE_S - (time.monotonic() - start)
            if number > 0 and left < RETRY_MIN_LEFT_S:
                break
            try:
                raw, reason = self.backend.generate(row, options, timeout=max(left, 3.0))
            except Exception as exc:  # noqa: BLE001 — сбой модели не должен оставить запись без ответа
                raws.append(f"ERROR: {exc!r}")
                continue
            raws.append(raw)
            checked = check_output(raw, row, reason)
            if not checked.problems:
                return TutorAnswer(checked.diagnosis, checked.hints, checked.check), raw
            attempts.append(checked)
        return assemble(row, attempts), "\n---\n".join(raws)
