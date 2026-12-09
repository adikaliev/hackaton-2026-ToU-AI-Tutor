"""HTTP-сервис репетитора: POST /tutor.

Запуск: uvicorn app.server:app --host 0.0.0.0 --port 8000
"""

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, field_validator

from app.prompting import language_of, student_is_right
from app.tutor import FALLBACK, Tutor

app = FastAPI(title="AI Tutor")
tutor = Tutor()


class TutorRequest(BaseModel):
    # поля строки CSV; лишние поля (topic, level и т. п.) принимаем и не используем
    model_config = ConfigDict(extra="ignore")

    id: str | int | None = None
    subject: str = ""
    language: str = "ru"
    task: str = ""
    correct_answer: str = ""
    student_answer: str = ""

    @field_validator("subject", "language", "task", "correct_answer", "student_answer",
                     mode="before")
    @classmethod
    def as_text(cls, value):
        # ответы могут прийти числами: 2.13 вместо "2,13"
        return "" if value is None else str(value)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/tutor")
def answer(req: TutorRequest):
    row = req.model_dump()
    try:
        parsed, _ = tutor.answer(row)
        return parsed.to_dict()
    except Exception:  # noqa: BLE001 — пустой или сломанный ответ стоит 0 баллов
        diagnosis, hints, check = FALLBACK[(language_of(row), student_is_right(row))]
        return {"diagnosis": diagnosis, "hint_steps": hints, "check_question": check}
