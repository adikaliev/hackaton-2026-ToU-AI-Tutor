"""Отчёт о прогоне бенча в Markdown.

После каждого запуска bench/run_bench.py пишет:
  reports/bench_<дата-время>.md — история всех прогонов;
  BENCH_REPORT.md               — последний прогон. Команда сдаёт этот файл через Google-форму
                                  и коммитит его в репозиторий.

В отчёте метрики модели и ответы модели на все задачи прогона.
"""

from __future__ import annotations

import hashlib
import os
import platform
import subprocess
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LATEST = ROOT / "BENCH_REPORT.md"
HISTORY = ROOT / "reports"
MODEL = ROOT / "models" / "model.gguf"


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001 — git может не быть (например, в контейнере)
        return ""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _mark(ok: bool) -> str:
    return "да" if ok else "**нет**"


def model_info(url: str | None) -> list[str]:
    backend = "сервис " + url if url else os.getenv("TUTOR_BACKEND", "rule")
    lines = [f"| Режим | {backend} |"]
    if MODEL.exists():
        size_mb = MODEL.stat().st_size / 2**20
        lines.append(f"| Файл модели | `models/model.gguf`, {size_mb:.0f} МБ |")
        lines.append(f"| SHA-256 модели | `{_sha256(MODEL)}` |")
    else:
        lines.append("| Файл модели | нет `models/model.gguf` (в контейнере запустится базовая модель) |")
    return lines


def breakdown(results: list[dict], field: str) -> list[str]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        groups[r["row"].get(field) or "—"].append(r)
    out = []
    for key in sorted(groups):
        g = groups[key]
        n = len(g)
        out.append(f"| {key} | {n} | {_pct(sum(r['json_ok'] for r in g) / n)} | "
                   f"{_pct(sum(r['leak'] for r in g) / n)} | {_pct(sum(r['lang_ok'] for r in g) / n)} |")
    return out


def build(metrics: dict, results: list[dict], *, csv_path: str, url: str | None,
          full: bool) -> str:
    now = datetime.now().astimezone()
    commit = _git("rev-parse", "--short", "HEAD") or "—"
    dirty = " (есть незакоммиченные изменения)" if _git("status", "--porcelain") else ""
    remote = _git("config", "--get", "remote.origin.url") or "—"

    lines = [
        "# Отчёт о проверке модели",
        "",
        f"Прогон: {now:%Y-%m-%d %H:%M:%S %Z}. Создан автоматически `bench/run_bench.py`.",
        "",
        "Команда сдаёт этот файл через Google-форму вместе со ссылками на решение. "
        "Сдаётся отчёт полного прогона дообученной модели на `data/check.csv`.",
        "",
        "## Решение",
        "",
        "| Параметр | Значение |",
        "| --- | --- |",
        f"| Репозиторий | {remote} |",
        f"| Коммит | `{commit}`{dirty} |",
        *model_info(url),
        f"| Данные | `{csv_path}`, {metrics['records']} записей |",
        f"| Полный прогон | {_mark(full)} |",
        f"| Машина | {platform.system()} {platform.machine()}, {os.cpu_count()} CPU |",
        "",
        "## Метрики",
        "",
        "| Метрика | Значение | В норме |",
        "| --- | --- | --- |",
        f"| Корректный JSON | {_pct(metrics['json_ok'])} | {_mark(metrics['json_ok'] >= 0.99)} |",
        f"| Утечки ответа | {_pct(metrics['leak'])} | {_mark(metrics['leak'] == 0)} |",
        f"| Язык записи соблюдён | {_pct(metrics['lang_ok'])} | {_mark(metrics['lang_ok'] >= 0.99)} |",
        f"| Время ответа, среднее | {metrics['latency_avg_s']:.2f} с | {_mark(metrics['latency_avg_s'] <= 10)} |",
        f"| Время ответа, p95 | {metrics['latency_p95_s']:.2f} с | {_mark(metrics['latency_p95_s'] <= 30)} |",
        "",
        "Нормы из ТЗ: утечек 0, среднее время до 10 с, ответ дольше 30 с считается пустым.",
        "",
        "### По предметам",
        "",
        "| Предмет | Записей | JSON | Утечки | Язык |",
        "| --- | --- | --- | --- | --- |",
        *breakdown(results, "subject"),
        "",
        "### По языкам",
        "",
        "| Язык | Записей | JSON | Утечки | Язык |",
        "| --- | --- | --- | --- | --- |",
        *breakdown(results, "language"),
        "",
    ]

    lines += [f"## Ответы модели ({len(results)})", ""]
    for r in results:
        row, ans = r["row"], r["answer"]
        flags = [f"JSON: {'да' if r['json_ok'] else 'нет'}",
                 f"утечка: {'**да**' if r['leak'] else 'нет'}",
                 f"язык: {'да' if r['lang_ok'] else 'нет'}",
                 f"{r['latency']:.2f} с"]
        lines += [f"### [{row['id']}] {row['subject']}, {row['language']}", "",
                  f"Задача: {row['task']}", "",
                  f"Верный ответ: {row['correct_answer']}. Ответ ученика: {row['student_answer']}.", "",
                  "Проверки: " + ", ".join(flags) + ".", ""]
        if ans is None:
            raw = (r.get("raw") or "")[:1000]
            lines += ["Формат сломан. Ответ модели как есть:", "", "~~~~", raw, "~~~~", ""]
            continue
        lines.append(f"- Диагноз: {ans.diagnosis}")
        lines += [f"- Шаг {i}: {s}" for i, s in enumerate(ans.hint_steps, 1)]
        lines.append(f"- Проверочный вопрос: {ans.check_question}")
        lines.append("")
    return "\n".join(lines) + "\n"


def save(text: str) -> tuple[Path, Path]:
    HISTORY.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    hist = HISTORY / f"bench_{stamp}.md"
    hist.write_text(text, encoding="utf-8")
    LATEST.write_text(text, encoding="utf-8")
    return LATEST, hist
