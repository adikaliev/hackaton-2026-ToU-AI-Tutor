"""ИИ-репетитор: запись -> промпт -> модель -> проверки -> JSON-ответ.

Бэкенды (переменная окружения TUTOR_BACKEND):
  rule      — без модели, общий ответ; проверка, что сервис и бенч работают.
  hf        — transformers (локально, для отладки). Модель: MODEL_ID (имя на HF или папка).
  llamacpp  — llama-server (OpenAI-совместимый API) по адресу LLAMA_URL; так работает образ.

Модель пишет ответ простыми строками (формат описан в app/prompting.py), сервис проверяет
язык, утечку верного ответа и форму, при провале просит модель ответить ещё раз, а JSON
собирает сам. Верен ли ответ ученика, считает код, а не модель.

Если задача не похожа на те, на которых модель училась (app/known.py), её разбору доверять
нельзя: сервис отдаёт осторожный общий ответ по предмету (app/safe.py).
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field

from app.guards import answer_language_ok, field_language_ok, leaks, looks_looped
from app.known import Known
from app.prompting import build_messages, clean, language_of, parse_output, student_is_right
from app.safe import safe_texts

DEFAULT_MODEL_ID = "Qwen/Qwen3.5-0.8B"
# Самый длинный эталон в данных дообучения — 248 токенов; запас нужен, чтобы ответ не оборвался.
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "280"))
# Время на один ответ. Лимит ТЗ — 30 с на запись; повтор запускаем, только если хватает запаса.
DEADLINE_S = float(os.getenv("TUTOR_DEADLINE_S", "25"))
RETRY_MIN_LEFT_S = float(os.getenv("TUTOR_RETRY_MIN_LEFT_S", "10"))
# Первая попытка — жадная (как при обучении), повтор — с небольшой случайностью.
ATTEMPTS = ({"temperature": 0.0}, {"temperature": 0.7, "top_p": 0.9, "seed": 2026})
# Незнакомая задача (сходство — app/known.py): условие не похоже на задачи дообучения
# И ответ модели не похож на эталоны дообучения. Одного условия мало: ту же тему в другой
# формулировке модель чаще всего разбирает верно, и её ответ тогда близок к эталону (≥ 0,85),
# а на незнакомой теме — далёк от любого (≤ 0,45). Пороги подобраны на открытых данных:
# у 99,9% задач знакомых тем сходство с ближайшей другой задачей выше 0,8.
UNKNOWN_TASK_SIM = float(os.getenv("UNKNOWN_TASK_SIM", "0.8"))
UNKNOWN_ANSWER_SIM = float(os.getenv("UNKNOWN_ANSWER_SIM", "0.8"))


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


def safe_answer(row: dict) -> TutorAnswer:
    """Осторожный общий ответ по предмету (app/safe.py)."""
    diagnosis, hints, check = safe_texts(row)
    return TutorAnswer(diagnosis, hints, check)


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
    """Собирает ответ из годных полей попыток; чего нет — берёт из общего ответа."""
    lang = language_of(row)
    diagnosis, hints, check = safe_texts(row)
    for a in reversed(attempts):  # раньше идущие попытки важнее: они перезаписывают поздние
        if a.diagnosis and "loop" not in a.problems:
            diagnosis = a.diagnosis
        if len(a.hints) >= 2 and "loop" not in a.problems:
            hints = a.hints
        if a.check and "loop" not in a.problems:
            check = a.check
    answer = TutorAnswer(diagnosis, list(hints), check)
    if not answer_language_ok([answer.diagnosis, *answer.hint_steps, answer.check_question], lang):
        answer = safe_answer(row)
    return answer


# ---------------------------------------------------------------- бэкенды

class RuleBackend:
    """Без модели: общий ответ. Нужен, чтобы проверить, что сервис и бенч работают."""

    def generate(self, row: dict, options: dict, timeout: float) -> tuple[str, str]:
        diagnosis, hints, check = safe_texts(row)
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
        self.known = Known()

    def answer(self, row: dict) -> tuple[TutorAnswer, str]:
        """Возвращает (ответ, сырые тексты модели). Ответ есть всегда, даже при сбое модели."""
        start = time.monotonic()
        row = {key: clean(value) for key, value in row.items()}
        lang = language_of(row)
        unknown = self.known.task_similarity(row.get("task", ""), lang) < UNKNOWN_TASK_SIM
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
            if unknown:
                text = " ".join([checked.diagnosis, *checked.hints, checked.check])
                if self.known.answer_similarity(text, lang) < UNKNOWN_ANSWER_SIM:
                    # и условие, и ответ незнакомы; повтор не поможет, а время уйдёт
                    return safe_answer(row), raw
                unknown = False  # ответ как у знакомой темы: дальше — обычный путь
            if not checked.problems:
                return TutorAnswer(checked.diagnosis, checked.hints, checked.check), raw
            attempts.append(checked)
        return assemble(row, attempts), "\n---\n".join(raws)
