
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


# --------------------------------------------------
# RAW INPUT DATA
# --------------------------------------------------

class RawMessage(BaseModel):
    """Сообщение в исходном формате датасета."""

    model_config = ConfigDict(populate_by_name=True)

    session_id: str = Field(alias="ID чат-сессии")

    text: str = Field(alias="Текст сообщения")

    source: str = Field(alias="Источник сообщения")

    request_id: str | None = Field(
        default=None,
        alias="ID запроса",
    )

    target_key: str | None = Field(
        default=None,
        alias="Ключ для разметки",
    )

    timestamp: str | None = Field(
        default=None,
        alias="Дата сообщения",
    )


class InputData(BaseModel):
    """Исходный диалог."""

    answer: list[RawMessage]


# --------------------------------------------------
# DECOMPOSED DIALOG
# --------------------------------------------------

class DialogMessage(BaseModel):
    """Отдельная реплика структурированного диалога."""

    index: int
    role: Literal["CLIENT", "EMPLOYEE"]
    text: str


class DecomposedDialog(BaseModel):
    """Результат декомпозиции исходной транскрипции."""

    messages: list[DialogMessage] = Field(default_factory=list)


# --------------------------------------------------
# DECOMPOSITION RESULT
# --------------------------------------------------

class DecompositionResult(BaseModel):
    """Полный результат работы первой ноды."""

    id: str
    dialogue: str
    dialog: DecomposedDialog
