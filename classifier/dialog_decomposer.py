
import json
import logging
import re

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
10. Сохраняй исходную последовательность всех фрагментов.
11. Не удаляй, не исправляй, не сокращай и не перефразируй исходный текст.
12. Не добавляй слова, которых нет в исходной транскрипции.

## 3. Максимально точное сохранение исходного текста

Это одно из главных требований задачи. При декомпозиции необходимо
максимально точно сохранять исходное написание каждого слова.

Строго соблюдай следующие правила:

1. Переноси слова из исходной транскрипции дословно, не изменяя их написание.
2. Не заменяй слова синонимами и не подбирай более подходящие формулировки.
3. Не исправляй орфографические и грамматические ошибки.
4. Не изменяй окончания, падежи, число, род и другие грамматические формы слов.
5. Не удаляй и не заменяй частицы, предлоги, союзы и междометия.
6. Сохраняй повторы слов, слов-паразитов, запинки и речевые обороты.
7. Сохраняй незаконченные предложения и обрывки фраз.
8. Не восстанавливай слова, которые кажутся пропущенными или неправильно распознанными.
9. Не меняй порядок слов и отдельных фрагментов.
10. Не заменяй разговорные выражения литературными аналогами.
11. Не изменяй написание имён, названий банковских продуктов,
    организаций, сумм и других упомянутых сущностей.
12. Не добавляй и не удаляй знаки препинания по собственной инициативе.

Если в исходной транскрипции написано слово с ошибкой,
сохраняй именно исходный вариант, а не исправленное написание.

Если слово повторяется несколько раз, сохрани каждое повторение.

Если фраза звучит грамматически неправильно или не имеет законченного смысла,
не пытайся её исправить или дополнить.

Твоя задача — не редактировать и не улучшать транскрипцию,
а только определить границы реплик и авторство каждой из них.

## 4. Сохранение последовательности текста

Каждая реплика должна содержать фрагмент исходной транскрипции
в исходной последовательности.

При объединении значений поля text всех реплик должен получаться
текст, максимально близкий к исходной транскрипции.

Не переставляй фрагменты местами.
Не пропускай слова и отдельные части фраз.
Не добавляй пробелы, переносы строк или знаки препинания,
которых нет в соответствующих фрагментах исходного текста.

При определении границ реплик отдавай приоритет сохранению
исходного текста, а не стилистической или грамматической правильности.

## 5. Определение роли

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

## 6. Формат ответа

Верни только валидный JSON без Markdown и без дополнительных пояснений.

Требования:
- index начинается с 0 и увеличивается на 1;
- каждому фрагменту назначается ровно одна роль;
- text содержит исходный фрагмент транскрипции;
- сохраняй написание слов максимально дословно;
- не пропускай фрагменты исходного текста;
- порядок фрагментов должен соответствовать исходному диалогу.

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
""".strip()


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
            raise ValueError(
                f"Исходный dialogue пуст или имеет неверный формат. "
                f"ID={example_id}"
            )

        user_prompt = (
            f"Декомпозиции неструктурированный диалог:\n\n"
            f"```{dialogue}```"
        ).strip()

        response = self.client.invoke(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

        if not isinstance(response, str) or not response.strip():
            raise ValueError(
                f"Модель вернула пустой ответ. ID={example_id}"
            )

        dialog = self._parse_response(
            response=response,
            original_dialogue=dialogue,
            example_id=example_id,
        )

        return DecompositionResult(
            id=example_id,
            dialogue=dialogue,
            dialog=dialog,
        )

    @staticmethod
    def _normalize_for_comparison(text: str) -> str:
        """
        Удаляет пробельные символы исключительно для сравнения длины.

        Содержимое исходных сообщений при этом не изменяется.
        """
        return re.sub(r"\s+", "", text)

    @staticmethod
    def _extract_json(
        response: str,
        example_id: str,
    ) -> dict:
        """
        Извлекает JSON-объект из ответа модели.

        Поддерживает:
        - чистый JSON;
        - JSON внутри Markdown-обёртки;
        - дополнительный текст до или после JSON.

        Не исправляет повреждённый или неполный JSON.
        """

        content = response.strip()

        # Удаляем Markdown-обёртку, если она присутствует.
        if content.startswith("```"):
            lines = content.splitlines()

            if (
                len(lines) >= 3
                and lines[-1].strip() == "```"
            ):
                content = "\n".join(lines[1:-1]).strip()

        # Сначала пробуем разобрать ответ целиком.
        try:
            data = json.loads(content)

            if not isinstance(data, dict):
                raise ValueError(
                    "Ответ модели должен быть JSON-объектом. "
                    f"ID={example_id}"
                )

            return data

        except json.JSONDecodeError:
            pass

        # Если в ответе есть дополнительный текст,
        # ищем начало JSON-объекта.
        start_index = content.find("{")

        if start_index == -1:
            logger.error(
                "В ответе модели не найден JSON-объект. "
                "ID=%s, длина ответа=%s, начало ответа=%r",
                example_id,
                len(response),
                response[:500],
            )

            raise ValueError(
                f"В ответе модели отсутствует JSON-объект. "
                f"ID={example_id}"
            )

        # Используем raw_decode, чтобы определить конец JSON-объекта.
        try:
            decoder = json.JSONDecoder()

            data, end_index = decoder.raw_decode(
                content,
                start_index,
            )

        except json.JSONDecodeError as error:
            logger.error(
                "Не удалось извлечь JSON из ответа модели. "
                "ID=%s, длина ответа=%s, ошибка=%s, начало ответа=%r",
                example_id,
                len(response),
                error,
                response[:500],
            )

            raise ValueError(
                f"Модель вернула некорректный или неполный JSON. "
                f"ID={example_id}. Ошибка: {error}"
            ) from error

        if not isinstance(data, dict):
            raise ValueError(
                f"Извлечённый JSON должен быть объектом. "
                f"ID={example_id}"
            )

        # Проверяем наличие дополнительного текста после JSON.
        trailing_content = content[end_index:].strip()

        if trailing_content:
            logger.warning(
                "Модель вернула дополнительный текст после JSON. "
                "ID=%s, длина дополнительного текста=%s",
                example_id,
                len(trailing_content),
            )

        # Проверяем наличие текста перед JSON.
        leading_content = content[:start_index].strip()

        if leading_content:
            logger.warning(
                "Модель вернула дополнительный текст перед JSON. "
                "ID=%s, длина дополнительного текста=%s",
                example_id,
                len(leading_content),
            )

        return data

    @staticmethod
    def _parse_response(
        response: str,
        original_dialogue: str,
        example_id: str = "unknown",
    ) -> DecomposedDialog:

        if not isinstance(response, str) or not response.strip():
            raise ValueError(
                f"Ответ модели пуст или имеет неверный формат. "
                f"ID={example_id}"
            )

        # Извлекаем JSON из ответа модели.
        data = DialogDecomposer._extract_json(
            response=response,
            example_id=example_id,
        )

        raw_messages = data.get("messages")

        if not isinstance(raw_messages, list) or not raw_messages:
            raise ValueError(
                f"В ответе отсутствует непустой массив messages. "
                f"ID={example_id}"
            )

        messages = []

        for expected_index, item in enumerate(raw_messages):

            if not isinstance(item, dict):
                raise ValueError(
                    f"Сообщение {expected_index} должно быть "
                    f"JSON-объектом. ID={example_id}"
                )

            try:
                message = DialogMessage.model_validate(item)

            except Exception as error:
                raise ValueError(
                    f"Ошибка валидации сообщения {expected_index}. "
                    f"ID={example_id}. Ошибка: {error}"
                ) from error

            if message.index != expected_index:
                raise ValueError(
                    f"Нарушена последовательность индексов. "
                    f"Ожидался индекс {expected_index}, "
                    f"получен {message.index}. "
                    f"ID={example_id}"
                )

            if not message.text or not message.text.strip():
                raise ValueError(
                    f"Сообщение {expected_index} содержит пустой текст. "
                    f"ID={example_id}"
                )

            messages.append(message)

        # Восстанавливаем исходный диалог из реплик модели.
        reconstructed_dialogue = "".join(
            message.text for message in messages
        )

        # Нормализуем тексты для сравнения длины.
        normalized_original = (
            DialogDecomposer._normalize_for_comparison(
                original_dialogue
            )
        )

        normalized_reconstructed = (
            DialogDecomposer._normalize_for_comparison(
                reconstructed_dialogue
            )
        )

        # Проверяем только общую длину текста.
        # Расхождения в содержании символов не приводят к ошибке.
        if len(normalized_original) != len(normalized_reconstructed):
            logger.warning(
                "Различается длина текста после декомпозиции. "
                "Декомпозиция будет принята. "
                "ID=%s, исходная длина без пробелов=%s, "
                "восстановленная длина без пробелов=%s, "
                "разница=%s",
                example_id,
                len(normalized_original),
                len(normalized_reconstructed),
                len(normalized_reconstructed) - len(normalized_original),
            )

        return DecomposedDialog(messages=messages)
