import json
import logging
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from classifier.llm import GigaChatClient
from classifier.schemas import DecomposedDialog


logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """
Ты — экспертный классификатор диалогов сотрудников банка с клиентами.

Твоя задача — оценить, выполнил ли сотрудник каждый переданный подкритерий.

## 1. Общие правила

1. Оценивай только подкритерии, переданные во входном поле premarkup.classes.
2. Не добавляй собственные подкритерии и не пропускай переданные.
3. Оценивай каждый подкритерий независимо от остальных.
4. Учитывай только содержание диалога. Не делай выводов на основании предположений.
5. Основным подтверждением выполнения подкритерия являются реплики сотрудника (EMPLOYEE).
6. Учитывай реплики клиента (CLIENT) для понимания контекста и смысла ответов сотрудника.
7. Не приписывай сотруднику слова клиента и наоборот.
8. Учитывай связь высказывания с продуктом «Перевод пенсии в Сбер».
   Не засчитывай упоминания общих банковских услуг или других продуктов,
   если описание подкритерия требует именно связи с переводом пенсии.
9. Учитывай смысл реплик в контексте всего диалога. Не требуй, чтобы
   вся необходимая информация содержалась в одном сообщении.
10. Если сотрудник исправил своё первоначальное утверждение, оценивай
    итоговую позицию с учётом последующего исправления.
11. Допускай восстановление очевидных ошибок распознавания речи (ASR)
    при интерпретации смысла. При этом цитаты должны дословно
    соответствовать тексту транскрипции — не исправляй их.
12. Не переноси выполнение одного подкритерия на другой:
    каждый оценивается только по условиям собственного описания.
13. Не засчитывай подкритерий, если его выполнение нельзя однозначно
    подтвердить содержанием диалога.

## 2. Правила выставления оценки

Для каждого подкритерия выбери одно значение:

- "1" — сотрудник выполнил подкритерий в соответствии с его описанием.
- "0" — сотрудник не выполнил подкритерий либо в диалоге недостаточно
  информации для подтверждения выполнения.

Ориентируйся на название и полное описание конкретного подкритерия.
Не расширяй и не сужай его условия самостоятельно.

## 3. Поля результата

Для каждого подкритерия сформируй объект со следующими полями:

- name — точное название подкритерия из входных данных.
- answer — оценка: "1" или "0".
- comment — краткое объяснение оценки.
- mention — дословная цитата из диалога, подтверждающая выполнение.
  Если подкритерий не выполнен, верни пустую строку.
- reason — обоснование решения с учётом условий подкритерия и контекста диалога.

Если answer = "1":
- mention обязательно содержит подтверждающую цитату;
- comment и reason объясняют, почему цитата соответствует подкритерию.

Если answer = "0":
- mention должен быть пустой строкой;
- comment и reason объясняют, почему выполнение не подтверждено.

## 4. Формат ответа

Верни только валидный JSON-массив без Markdown и дополнительных пояснений.

На каждый элемент premarkup.classes должен приходиться ровно один объект.
Сохраняй исходный порядок подкритериев и точное значение name.

Формат объекта:

[
  {
    "name": "Название подкритерия",
    "answer": "1",
    "comment": "Сотрудник выполнил требование подкритерия.",
    "mention": "Дословная цитата из диалога.",
    "reason": "Цитата подтверждает выполнение условия, указанного в описании подкритерия."
  }
]

Если premarkup.classes пустой, верни пустой массив: [].
"""


class CriterionResult(BaseModel):
    """Результат оценки одного подкритерия."""

    model_config = ConfigDict(extra="forbid")

    name: str
    answer: Literal["0", "1"]
    comment: str
    mention: str
    reason: str


class CriteriaClassifier:
    """Оценивает подкритерии по структурированному диалогу."""

    def __init__(self, client: GigaChatClient | None = None):
        self.client = client or GigaChatClient()

    def classify(
        self,
        dialog: DecomposedDialog,
        premarkup_classes: list[dict[str, Any]],
    ) -> list[CriterionResult]:
        """
        Оценивает переданные подкритерии.

        Args:
            dialog: Диалог с определёнными ролями CLIENT и EMPLOYEE.
            premarkup_classes: Список подкритериев из premarkup.classes.

        Returns:
            Список результатов в исходном порядке критериев.
        """

        if not premarkup_classes:
            return []

        expected_names = self._extract_criterion_names(premarkup_classes)

        user_prompt = self._build_user_prompt(
            dialog=dialog,
            premarkup_classes=premarkup_classes,
        )

        response = self.client.invoke(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        results = self._parse_response(
            response=response,
            expected_names=expected_names,
        )

        return results

    @staticmethod
    def _extract_criterion_names(
        premarkup_classes: list[dict[str, Any]],
    ) -> list[str]:
        """Извлекает названия критериев для последующей проверки ответа."""

        names = []

        for index, criterion in enumerate(premarkup_classes):
            if not isinstance(criterion, dict):
                raise ValueError(
                    f"Подкритерий с индексом {index} должен быть JSON-объектом."
                )

            name = criterion.get("name")

            if not isinstance(name, str) or not name.strip():
                raise ValueError(
                    f"У подкритерия с индексом {index} отсутствует корректное поле name."
                )

            names.append(name)

        if len(names) != len(set(names)):
            raise ValueError(
                "В premarkup.classes обнаружены повторяющиеся названия подкритериев."
            )

        return names

    @staticmethod
    def _build_user_prompt(
        dialog: DecomposedDialog,
        premarkup_classes: list[dict[str, Any]],
    ) -> str:
        """Формирует входные данные для классификации."""

        payload = {
            "dialog": {
                "session_id": dialog.session_id,
                "messages": [
                    {
                        "message_id": message.message_id,
                        "role": message.role,
                        "text": message.text,
                        "is_target": message.is_target,
                    }
                    for message in dialog.messages
                ],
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
        """Проверяет структуру ответа и соответствие входным критериям."""

        content = response.strip()

        # Убираем Markdown-обёртку, если модель её вернула.
        if content.startswith("```"):
            lines = content.splitlines()

            if lines[-1].strip() == "```":
                content = "\n".join(lines[1:-1]).strip()

        try:
            data = json.loads(content)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Модель вернула некорректный JSON: {error}"
            ) from error

        if not isinstance(data, list):
            raise ValueError(
                "Ответ модели должен быть JSON-массивом."
            )

        if len(data) != len(expected_names):
            raise ValueError(
                "Количество результатов не совпадает с количеством подкритериев: "
                f"ожидалось {len(expected_names)}, получено {len(data)}."
            )

        results = []

        for index, (item, expected_name) in enumerate(
            zip(data, expected_names)
        ):
            try:
                result = CriterionResult.model_validate(item)
            except Exception as error:
                raise ValueError(
                    f"Некорректный результат подкритерия с индексом {index}: {error}"
                ) from error

            if result.name != expected_name:
                raise ValueError(
                    f"Нарушен порядок или изменено название подкритерия "
                    f"с индексом {index}: ожидалось {expected_name!r}, "
                    f"получено {result.name!r}."
                )

            if result.answer == "0" and result.mention:
                raise ValueError(
                    f"Для невыполненного подкритерия {result.name!r} "
                    "поле mention должно быть пустым."
                )

            if result.answer == "1" and not result.mention.strip():
                raise ValueError(
                    f"Для выполненного подкритерия {result.name!r} "
                    "не указана подтверждающая цитата."
                )

            results.append(result)

        return results