
import json
import logging
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from classifier.llm import GigaChatClient
from classifier.schemas import DecomposedDialog
from classifier.prompt import SYSTEM_PROMPT


logger = logging.getLogger(__name__)


class CriterionResult(BaseModel):
    """Результат классификации одного подкритерия."""

    model_config = ConfigDict(extra="forbid")

    name: str
    answer: Literal["0", "1"]
    comment: str
    mention: str
    reason: str


class CriteriaClassifier:
    """Классификатор подкритериев по готовому декомпозированному диалогу."""

    def __init__(self, client: GigaChatClient | None = None):
        self.client = client or GigaChatClient()

    def classify(
        self,
        dialog: DecomposedDialog,
        premarkup_classes: list[dict[str, Any]],
    ) -> list[CriterionResult]:

        if not premarkup_classes:
            return []

        expected_names = self._extract_criterion_names(
            premarkup_classes
        )

        user_prompt = self._build_user_prompt(
            dialog=dialog,
            premarkup_classes=premarkup_classes,
        )

        logger.info(
            "Запуск классификации: сообщений=%d, критериев=%d",
            len(dialog.messages),
            len(premarkup_classes),
        )

        response = self.client.invoke(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        results = self._parse_response(
            response=response,
            expected_names=expected_names,
        )

        logger.info(
            "Классификация завершена: критериев=%d, положительных=%d",
            len(results),
            sum(result.answer == "1" for result in results),
        )

        return results

    @staticmethod
    def _extract_criterion_names(
        premarkup_classes: list[dict[str, Any]],
    ) -> list[str]:
        """Проверяет названия критериев и их уникальность."""

        names = []

        for index, criterion in enumerate(premarkup_classes):
            if not isinstance(criterion, dict):
                raise ValueError(
                    f"Критерий с индексом {index} должен быть объектом."
                )

            name = criterion.get("name")

            if not isinstance(name, str) or not name.strip():
                raise ValueError(
                    f"У критерия с индексом {index} отсутствует "
                    "корректное поле 'name'."
                )

            names.append(name)

        if len(names) != len(set(names)):
            duplicates = sorted(
                name
                for name in set(names)
                if names.count(name) > 1
            )

            raise ValueError(
                "В premarkup.classes обнаружены повторяющиеся "
                f"названия критериев: {duplicates}"
            )

        return names

    @staticmethod
    def _build_user_prompt(
        dialog: DecomposedDialog,
        premarkup_classes: list[dict[str, Any]],
    ) -> str:
        """
        Формирует входные данные для модели.

        Передаёт только существующие поля декомпозированного диалога:
        index, role, text.

        Эталонная разметка result в запрос не передаётся.
        """

        payload = {
            "dialog": {
                "messages": [
                    {
                        "index": message.index,
                        "role": message.role,
                        "text": message.text,
                    }
                    for message in dialog.messages
                ]
            },
            "premarkup": {
                "classes": premarkup_classes,
            },
        }

        return json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        )

    @staticmethod
    def _parse_response(
        response: str,
        expected_names: list[str],
    ) -> list[CriterionResult]:
        """Разбирает и проверяет JSON-ответ модели."""

        if not isinstance(response, str):
            raise ValueError(
                "Ответ модели должен быть строкой, "
                f"получен тип: {type(response).__name__}."
            )

        content = response.strip()

        if not content:
            raise ValueError("Модель вернула пустой ответ.")

        # Удаляем Markdown-обрамление, если модель его добавила.
        if content.startswith("```"):
            lines = content.splitlines()

            if lines and lines[0].strip().startswith("```"):
                lines = lines[1:]

            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]

            content = "\n".join(lines).strip()

        try:
            data = json.loads(content)

        except json.JSONDecodeError as error:
            raise ValueError(
                "Не удалось разобрать JSON-ответ модели: "
                f"{error}. Ответ модели: {content[:2000]}"
            ) from error

        if not isinstance(data, list):
            raise ValueError(
                "Ответ модели должен быть JSON-массивом результатов."
            )

        if len(data) != len(expected_names):
            raise ValueError(
                "Количество результатов не совпадает "
                "с количеством критериев: "
                f"получено {len(data)}, "
                f"ожидалось {len(expected_names)}."
            )

        results = []

        for index, (item, expected_name) in enumerate(
            zip(data, expected_names)
        ):
            try:
                result = CriterionResult.model_validate(item)

            except ValidationError as error:
                raise ValueError(
                    "Некорректная структура результата "
                    f"для критерия с индексом {index}: {error}"
                ) from error

            # Проверяем соответствие названия критерия.
            if result.name != expected_name:
                raise ValueError(
                    "Нарушен порядок или название критериев. "
                    f"Индекс: {index}. "
                    f"Ожидалось: '{expected_name}', "
                    f"получено: '{result.name}'."
                )

            # Проверяем заполнение цитат в зависимости от ответа.
            if result.answer == "0":
                if result.comment.strip() or result.mention.strip():
                    raise ValueError(
                        f"Для критерия '{result.name}' answer='0', "
                        "но comment или mention не пустые."
                    )

            elif result.answer == "1":
                if not result.comment.strip():
                    raise ValueError(
                        f"Для критерия '{result.name}' answer='1', "
                        "но поле comment пустое."
                    )

                if not result.mention.strip():
                    raise ValueError(
                        f"Для критерия '{result.name}' answer='1', "
                        "но поле mention пустое."
                    )

            results.append(result)

        return results
