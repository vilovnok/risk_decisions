import argparse
import json
import logging
import time

from pathlib import Path

from classifier.dialog_decomposer import DialogDecomposer
from classifier.llm import GigaChatClient


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


def extract_dialogue(example: dict) -> tuple[str, str]:
    """Извлекает ID и исходную транскрипцию."""

    example_id = example["id"]

    part_system_prompt = example["part_system_prompt"]

    if isinstance(part_system_prompt, str):
        part_system_prompt = json.loads(part_system_prompt)

    dialogue = part_system_prompt["data"]["dialogue"]

    if not isinstance(dialogue, str):
        raise ValueError(
            f"Некорректный dialogue у примера {example_id}."
        )

    return example_id, dialogue


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("predicts/pool_1_prepared.json"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("predicts/pool_1_decomposed.json"),
    )

    parser.add_argument(
        "--retries",
        type=int,
        default=2,
    )

    args = parser.parse_args()

    with args.input.open("r", encoding="utf-8") as file:
        examples = json.load(file)

    if not isinstance(examples, list):
        raise ValueError("Входной JSON должен содержать массив объектов.")

    logger.info("Загружено примеров: %d", len(examples))

    decomposer = DialogDecomposer(
        client=GigaChatClient(),
    )

    results = []
    errors = []

    for index, example in enumerate(examples, start=1):
        example_id = example.get("id", f"example_{index}")

        logger.info(
            "[%d/%d] Обработка %s",
            index,
            len(examples),
            example_id,
        )

        try:
            current_id, dialogue = extract_dialogue(example)

            for attempt in range(args.retries + 1):
                try:
                    result = decomposer.decompose(
                        example_id=current_id,
                        dialogue=dialogue,
                    )

                    results.append(
                        result.model_dump(mode="json")
                    )

                    break

                except Exception:
                    if attempt == args.retries:
                        raise

                    logger.warning(
                        "Ошибка декомпозиции %s. Повтор %d/%d.",
                        current_id,
                        attempt + 1,
                        args.retries,
                        exc_info=True,
                    )

                    time.sleep(2)

            logger.info(
                "[%d/%d] Успешно",
                index,
                len(examples),
            )

        except Exception as error:
            logger.exception(
                "Ошибка обработки примера %s",
                example_id,
            )

            errors.append({
                "id": example_id,
                "error": repr(error),
            })

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with args.output.open("w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=2,
        )

    error_path = args.output.with_name(
        f"{args.output.stem}_errors.json"
    )

    with error_path.open("w", encoding="utf-8") as file:
        json.dump(
            errors,
            file,
            ensure_ascii=False,
            indent=2,
        )

    logger.info("Обработка завершена.")
    logger.info("Успешно: %d", len(results))
    logger.info("Ошибок: %d", len(errors))
    logger.info("Результаты: %s", args.output)
    logger.info("Ошибки: %s", error_path)


if __name__ == "__main__":
    main()

# python evaluate_decomposition.py \
#     --input predicts/pool_1_prepared.json \
#     --output predicts/pool_1_decomposed.json \
#     --retries 2