"""Прогрев llama-server перед приёмом запросов.

Один короткий запрос с системным промптом: llama-server кладёт его в кэш, и первый
настоящий запрос не платит за его обработку и за первую подкачку весов в память.
Запуск: python3 -m app.warmup (его вызывает docker/entrypoint.sh).
"""

import os
import sys

import requests

from app.prompting import build_messages

SAMPLE = {"subject": "math", "language": "ru", "task": "Найди 2 + 3.",
          "correct_answer": "5", "student_answer": "6"}


def main() -> int:
    url = os.getenv("LLAMA_URL", "http://127.0.0.1:8081") + "/v1/chat/completions"
    try:
        resp = requests.post(url, timeout=30, json={
            "messages": build_messages(SAMPLE), "max_tokens": 4, "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False}})
        resp.raise_for_status()
    except requests.RequestException as exc:
        print(f"прогрев не удался: {exc!r}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
