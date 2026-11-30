import json
import logging
from typing import Any

from classifier.llm import GigaChatClient
from classifier.schemas import (
    DecomposedDialog,
    DecompositionResult,
    DialogMessage,
)


logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """
Ты — эксперт по декомпозиции транскрибированных банковских диалогов.

Твоя задача — разделить исходную транскрипцию на отдельные реплики
и определить автора каждой реплики.

## 1. Роли участников

Используй только две роли:

- CLIENT — клиент банка.
- EMPLOYEE — сотрудник банка.

## 2. Правила декомпозиции

1. Анализируй весь диалог целиком, а не отдельные фрагменты.
2. Разделяй исходный текст на отдельные реплики участников.
3. Для каждой реплики определяй её автора.
4. Не предполагай, что участники обязательно чередуются.
5. Несколько последовательных реплик могут принадлежать одному участнику.
6. Короткие ответы («Да», «Нет», «Угу», «Хорошо») определяй с учётом контекста.
7. Учитывай особенности транскрибации: отсутствие знаков препинания,
   ошибки распознавания речи, повторы, обрывки фраз и разговорную речь.
8. Не объединяй реплики разных участников.
9. Не разделяй одну реплику на несколько только из-за пауз или знаков препинания.
10. Не удаляй, не исправляй, не сокращай и не перефразируй исходный текст.
11. Не добавляй слова, которых нет в исходной транскрипции.
12. Сохраняй исходную последовательность всех фрагментов.

## 3. Сохранение исходного текста

Каждая реплика должна содержать точный непрерывный фрагмент исходной транскрипции.

Если последовательно соединить значения поля text всех реплик,
должна получиться исходная транскрипция без каких-либо изменений.

Не добавляй пробелы, переносы строк или знаки препинания,
которых нет в соответствующих фрагментах исходного текста.

## 4. Определение роли

Определяй роль по смыслу реплики и контексту диалога.

Учитывай:
- кто задаёт вопросы клиенту;
- кто отвечает на вопросы;
- кто предлагает банковские продукты и услуги;
- кто выполняет действия в банковских системах;
- кто сообщает информацию о себе и своих потребностях.

Не используй формальное чередование ролей как основной способ определения автора.

Если автор короткой или неоднозначной реплики неочевиден,
используй наиболее вероятную роль исходя из контекста.

## 5. Формат ответа

Верни только валидный JSON без Markdown и дополнительных пояснений.

Формат:

{
  "messages": [
    {
      "index": 0,
      "role": "EMPLOYEE",
      "text": "Здравствуйте."
    },
    {
      "index": 1,
      "role": "CLIENT",
      "text": "Здравствуйте."
    }
  ]
}

Требования:
- index начинается с 0 и увеличивается на 1;
- каждому фрагменту назначается ровно одна роль;
- text содержит точный фрагмент исходной транскрипции;
- ни один фрагмент исходного текста не должен быть потерян;
- порядок фрагментов должен соответствовать исходному диалогу.
"""


class DialogDecomposer:
    """Разделяет исходную транскрипцию на реплики и определяет роли."""

    def __init__(self, client: GigaChatClient | None = None):
        self.client = client or GigaChatClient()

    def decompose(
        self,
        example_id: str,
        dialogue: str,
    ) -> DecompositionResult:

        if not isinstance(dialogue, str) or not dialogue.strip():
            raise ValueError("Исходный dialogue пуст или имеет неверный формат.")

        response = self.client.invoke(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=json.dumps(
                {"dialogue": dialogue},
                ensure_ascii=False,
            ),
        )

        dialog = self._parse_response(
            response=response,
            original_dialogue=dialogue,
        )

        return DecompositionResult(
            id=example_id,
            dialogue=dialogue,
            dialog=dialog,
        )

    @staticmethod
    def _parse_response(
        response: str,
        original_dialogue: str,
    ) -> DecomposedDialog:

        content = response.strip()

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

        if not isinstance(data, dict):
            raise ValueError("Ответ модели должен быть JSON-объектом.")

        raw_messages = data.get("messages")

        if not isinstance(raw_messages, list) or not raw_messages:
            raise ValueError("В ответе отсутствует непустой массив messages.")

        messages = []

        for expected_index, item in enumerate(raw_messages):
            if not isinstance(item, dict):
                raise ValueError(
                    f"Сообщение {expected_index} должно быть JSON-объектом."
                )

            message = DialogMessage.model_validate(item)

            if message.index != expected_index:
                raise ValueError(
                    f"Нарушена последовательность индексов: "
                    f"ожидался {expected_index}, получен {message.index}."
                )

            if not message.text:
                raise ValueError(
                    f"Сообщение {expected_index} содержит пустой текст."
                )

            messages.append(message)

        reconstructed_dialogue = "".join(
            message.text for message in messages
        )

        if reconstructed_dialogue != original_dialogue:
            raise ValueError(
                "Текст после декомпозиции не совпадает с исходной транскрипцией. "
                "Возможно, модель изменила, потеряла или добавила часть текста."
            )

        return DecomposedDialog(messages=messages)