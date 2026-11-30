
import argparse
import json
import logging
import time

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from classifier.dialog_decomposer import DialogDecomposer
from classifier.llm import GigaChatClient


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(threadName)s | %(message)s",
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


def process_example(
    index: int,
    total: int,
    example: dict,
    retries: int,
) -> tuple[int, dict | None, dict | None]:
    """Обрабатывает один пример с повторными попытками."""

    example_id = example.get("id", f"example_{index}")

    try:
        current_id, dialogue = extract_dialogue(example)

        # Каждый поток создаёт собственный клиент и декомпозитор.
        decomposer = DialogDecomposer(
            client=GigaChatClient(),
        )

        for attempt in range(retries + 1):
            try:
                result = decomposer.decompose(
                    example_id=current_id,
                    dialogue=dialogue,
                )

                logger.info(
                    "[%d/%d] Успешно: %s",
                    index,
                    total,
                    current_id,
                )

                return (
                    index,
                    result.model_dump(mode="json"),
                    None,
                )

            except Exception:
                if attempt == retries:
                    raise

                logger.warning(
                    "[%d/%d] Ошибка декомпозиции %s. "
                    "Повтор %d/%d.",
                    index,
                    total,
                    current_id,
                    attempt + 1,
                    retries,
                    exc_info=True,
                )

                time.sleep(2)

    except Exception as error:
        logger.exception(
            "[%d/%d] Ошибка обработки %s",
            index,
            total,
            example_id,
        )

        return (
            index,
            None,
            {
                "id": example_id,
                "error": repr(error),
            },
        )

    return index, None, None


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
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("decomp_dialog/pool_1_decomposed.json"),
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=20,
        help="Количество параллельных потоков.",
    )

    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers должен быть не меньше 1.")

    if args.retries < 0:
        parser.error("--retries не может быть отрицательным.")

    with args.input.open("r", encoding="utf-8") as file:
        examples = json.load(file)

    if not isinstance(examples, list):
        raise ValueError("Входной JSON должен содержать массив объектов.")

    total = len(examples)

    logger.info("Загружено примеров: %d", total)
    logger.info("Количество потоков: %d", args.workers)
    logger.info("Количество повторов: %d", args.retries)

    results = []
    errors = []

    with ThreadPoolExecutor(
        max_workers=args.workers,
        thread_name_prefix="decomposer",
    ) as executor:

        futures = {
            executor.submit(
                process_example,
                index,
                total,
                example,
                args.retries,
            ): index
            for index, example in enumerate(examples, start=1)
        }

        for future in as_completed(futures):
            index, result, error = future.result()

            if result is not None:
                results.append((index, result))

            if error is not None:
                errors.append((index, error))

    # Сохраняем исходный порядок примеров.
    results.sort(key=lambda item: item[0])
    errors.sort(key=lambda item: item[0])

    results = [result for _, result in results]
    errors = [error for _, error in errors]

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
    logger.info("Всего примеров: %d", total)
    logger.info("Успешно: %d", len(results))
    logger.info("Ошибок: %d", len(errors))
    logger.info("Результаты: %s", args.output)
    logger.info("Ошибки: %s", error_path)


if __name__ == "__main__":
    main()


# python evaluate_decomposition.py \
#     --input predicts/pool_1_prepared.json \
#     --workers 20 \
#     --retries 2